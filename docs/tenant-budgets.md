# Tenant monetary budgets

## Provisioning and rollout

Milestone 4 enforces monthly USD budgets in PostgreSQL alongside the token quota. Apply Alembic revision `09b3b480de77`, create each tenant's policy, and register all provider/model/operation combinations before routing tenant traffic to the new code. Tenant model calls fail closed if the policy or price is missing, or if the token reservation is smaller than the registered model ceiling. Calls without tenant authorization keep the existing legacy path. Use the same platform writer database for agent replicas and the Memory Gateway.

Money is stored as integer nano-USD. One USD is 1,000,000,000 nano-USD, and a quoted rate of USD 1 per million tokens is 1,000 nano-USD per token. The example policy and tariffs below are illustrative. Check the underlying model, region, tool and output limits, and any proxy fallback or retry configuration before registering a price and upper token bound.

```sql
INSERT INTO tenant_budget_policy (tenant_id, monthly_limit_nusd, warning_percent)
VALUES ('ae936c39-8200-4109-805e-782a8bc47ba4', 50000000000, 80);

INSERT INTO model_budget_price (
    provider, model, operation, input_nusd_per_token, output_nusd_per_token, token_ceiling
) VALUES
    ('litellm', 'anthropic.claude-sonnet-4-20250514-v1:0', 'chat', 3000, 15000, 200000),
    ('litellm', 'amazon.titan-embed-text-v2:0', 'embedding', 100, 0, 8192);
```

Use the exact alias passed to LiteLLM or the exact direct Bedrock model ID. Register chat and embedding separately. At admission, the platform reserves the registered token ceiling multiplied by the higher input or output rate. The Milestone 3 `tokens_per_call` setting must cover this ceiling. Only enable `trust_response_cost` for a LiteLLM tariff after verifying that the configured proxy reliably reports the complete non-streaming cost in USD. By default the ledger uses reported token splits and the request's tariff snapshot.

The runtime writer needs permission to read and lock the tenant budget policy and write billing periods and reservations. Operators manage policy and tariff rows. Updating `monthly_limit_nusd` takes effect at the next admission for the current UTC month. If the new limit is below already consumed or reserved amounts, new admissions are rejected. Existing receipts and historical periods remain in place. Billing metrics for tenant owners and admins are available through the Memory Gateway at `GET /tenant-budget` with the verified user bearer token and tenant selection. Responses are marked `no-store`, and monetary amounts are exact nano-USD strings.

## Accounting workflow

The platform uses one spending ledger. The existing LiteLLM deployment has shared credentials and disabled spend logs, so its budget settings cannot identify the tenant reliably. The application reserves tokens and money in one transaction using the verified context. The conditional budget update permits dispatch only if consumed plus reserved plus the new estimate fits the configured allocation.

- **RESERVED without a dispatch marker** means the call has not passed the durable dispatch gate. Release stops any subsequent dispatch attempt for that receipt.
- **RESERVED with a dispatch marker** means the app may have called the provider, including if it crashed immediately after marking. Exceeding a timeout does not release it.
- **UNKNOWN** holds funds for a dispatched call with missing cost evidence, including failed or interrupted streams. Known token counts can still be reconciled independently.
- **SETTLED** records the actual provider cost when a trusted response header is available, or calculates the charge from authoritative token usage and the captured tariff. An actual cost above the estimate is recorded in full and may block subsequent calls. The same receipt cannot settle twice.
- **RELEASED** refunds both the token and monetary reservations only when the dispatch marker was never set.

Calls are attributed to the UTC month in which they were admitted. The next month's budget opens automatically on use. Late reconciliation updates the original month. Unresolved prior-month charges still appear in the outstanding count.

## Recovery

Run these commands as a database operator using the platform's PostgreSQL configuration and restricted checkout. Use an upstream invoice or corroborated usage record before settling a dispatched call. The listing shows the first 100 outstanding receipts and any available sanitized upstream request IDs. A crash before the upstream ID was observed may require independent billing investigation.

```sh
PYTHONPATH=src uv run python -m agentic_platform.core.budget.admin --tenant TENANT_UUID outstanding
PYTHONPATH=src uv run python -m agentic_platform.core.budget.admin --tenant TENANT_UUID status
PYTHONPATH=src uv run python -m agentic_platform.core.budget.admin --tenant TENANT_UUID mark-unknown RECEIPT_UUID
PYTHONPATH=src uv run python -m agentic_platform.core.budget.admin --tenant TENANT_UUID release-undispatched RECEIPT_UUID
PYTHONPATH=src uv run python -m agentic_platform.core.budget.admin --tenant TENANT_UUID settle RECEIPT_UUID --amount-nusd CONFIRMED_INTEGER_AMOUNT
```

Use `settle --amount-nusd 0` only after confirming a dispatched call was free. When settling from cost alone, any unverified token reservation stays charged. Logs report failed database reconciliation with the tenant and receipt IDs. The status endpoint includes current consumed and reserved amounts, available funds, the warning threshold, admission rejections, reconciliation failures, and the outstanding count across periods.

## Limits

The admission invariant is strict for reserved amounts. A provider-side spending cap also requires a correctly bounded charge. Provider retries, proxy fallbacks, cached-token pricing, and charges hidden inside managed services can differ from the configured tariff. Incomplete evidence stays reserved. A verified provider overage is booked even when it exceeds the budget. This design does not allocate a global monthly budget across tenants. Operators should size individual tenant allocations to fit the overall budget.

The shared LiteLLM chat, streaming, and embedding clients, Strands OpenAI and Bedrock model calls, and the direct Bedrock gateway methods go through accounting. Direct Bedrock gateway client extraction is blocked for tenant requests. Bedrock Knowledge Base operations can perform managed model work without returning cost evidence, and calls made outside the app with upstream credentials bypass this ledger. Restrict provider credentials and network access to the trusted services. Monetary telemetry reflects the ledger, so compare it with provider billing rather than assuming an invoice match.

Rollback refuses to drop the budget schema while receipts exist. Quiesce budget-aware services and explicitly export and archive the ledger before a rollback.

## Tests

Run `uv run pytest tests/unit/core/budget tests/unit/core/quota`. For the database tests, use a disposable PostgreSQL instance as described in [Tenant identity](tenant-identity.md), then run `uv run pytest tests/integ/tenant --confcutdir=tests/integ`.
