# Tenant request, execution, and token quotas

## Setup

Apply Alembic revision `961af5e6b784` using the existing migration workflow, then create a policy for every active tenant before rolling out the quota-aware code with `TENANT_AUTH_ENABLED=true`. Tenant execution and model requests fail closed with HTTP 503 if a policy is missing or quota admission cannot reach PostgreSQL. Services without tenant authorization continue to use the legacy request path. Use the same platform writer database across agent replicas and the Memory Gateway.

As a database operator, configure each policy. Replace the example UUID with a registered tenant ID.

```sql
INSERT INTO tenant_quota_policy (
    tenant_id, request_limit, request_window_seconds,
    concurrency_limit, lease_seconds,
    token_limit, token_window_seconds, tokens_per_call
) VALUES (
    'ae936c39-8200-4109-805e-782a8bc47ba4',
    100, 60, 4, 60, 1000000, 3600, 100000
);
```

Give the runtime role permission to read and lock policy rows (`SELECT FOR UPDATE`) and to read and write the window, lease, and reservation tables. Policy creation and limit changes are operator responsibilities. Change window lengths at a planned boundary. A change to the duration creates different bucket keys. Upgrades add new tables and leave the tenant registry, memberships, memory, and conversations in place. Downgrading removes the policy and accounting tables. Stop quota-aware traffic and export any records you need before downgrade.

## Enforcement

- **Requests.** Agentic Chat, Agentic RAG, Jira, LangGraph Chat, and Glue/Athena count each public execution once at HTTP ingress, after the tenant context is verified. Health and internal gateway calls do not consume additional execution requests.
- **Algorithms.** Fixed windows were chosen over sliding windows and token buckets. Each bucket needs one row and gives an exact count and simple reset time. Sliding windows smooth clock-boundary bursts but need more state or approximation. Token buckets smooth refill and allow explicitly sized bursts but do not directly represent a fixed-period counter. Fixed windows can admit two bursts on either side of a boundary. Use limits and intervals sized to the workload.
- **Concurrency.** PostgreSQL row locks on the tenant policy serialize admission, so competing replicas cannot both obtain the last permit. The application holds each permit until the invocation exits, including streaming and disconnect handling. A heartbeat renews at one-third of the lease duration. A process crash leaves a lease that expires; an expired lease cannot be renewed. Release deletes by lease ID and is idempotent. Lost renewal cancels local execution. An external provider or blocking operation can continue briefly if its cancellation is not cooperative.
- **Errors.** Ingress limits return HTTP 429 and `Retry-After` in seconds. The concurrency retry estimate is the earliest currently known expiration; a heartbeat can move it. Once SSE headers have been sent, a model quota rejection is an error event containing the status and retry delay rather than a new HTTP response.

## Token accounting and guarantees

Each covered outbound model call reserves `tokens_per_call` before dispatch. The reserve is atomic with the token window counter and concurrent reservations count toward the limit. Direct LiteLLM chat and embedding requests use response usage, and streaming requests ask for a usage chunk. The Strands adapters meter each OpenAI-compatible or Bedrock provider stream using provider metadata. Memory summarization and embedding pass through the same direct client. The token window records use in the bucket in which the call was admitted.

On completion, observed authoritative usage replaces the reservation in a transaction. Reporting the same cumulative usage more than once does not add it twice. Settling the same reservation twice has no effect. A timeout, cancellation, crash, or missing usage retains the full charge. An actual count larger than the reservation is recorded and blocks subsequent calls once the window is exhausted.

**The strict limit is on admitted reservations.** Set `tokens_per_call` to a conservative upper bound from the downstream model and proxy limits. A true provider-side token ceiling requires the provider to enforce and honor that bound across prompts, outputs, and retries. If the bound is underestimated or the provider omits usage, actual token accounting is best effort. Provider-internal retries and model work hidden behind managed services such as Bedrock Knowledge Base are outside the authoritative usage reports. Only the instrumented platform routes participate. Restrict direct access to shared upstream credentials and endpoints to preserve the boundary. Monetary budgets and tenant-specific LiteLLM credentials are separate work.

These controls use PostgreSQL as the quota authority. The checked-in LiteLLM proxy supports provider usage metadata and can also enforce native key or team rate limits when operators configure those identities. The current deployment has shared credentials and does not provision those tenant-specific policies. This milestone leaves the proxy's deployment and monetary settings intact.

## Operating checks

Monitor quota 429s, quota-database 503s, lease renewals, and upstream usage that is missing or exceeds reservations. Schedule retention for old `tenant_quota_window` rows once they are beyond the longest supported settlement or audit period. Deleting a window also removes stranded reservation records through the foreign key. Expired execution leases are reclaimed during successful admission; operators can also prune old expired leases for inactive tenants.

Run `uv run pytest tests/unit/core/quota -q` and use a disposable PostgreSQL database for `uv run pytest tests/integ/tenant --confcutdir=tests/integ`. See [Tenant identity](tenant-identity.md) for the local database environment.
