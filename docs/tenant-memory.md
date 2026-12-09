# Tenant memory and conversation isolation

## Trust boundary

Enable `TENANT_AUTH_ENABLED=true` on both the calling agent service and Memory Gateway. The client forwards the original Cognito access token and the selected tenant from the verified request context. It requires an HTTPS `MEMORY_GATEWAY_ENDPOINT` for tenant requests and does not follow redirects. The gateway independently validates the token and rechecks membership, including suspensions. A tenant header sent to a service with tenant authorization disabled receives HTTP 403. Request bodies cannot set tenant identity. Service tokens do not inherit a user's tenant rights.

## PostgreSQL migration and rollout

1. Back up the database and stop memory writers and readers for a coordinated rollout. Apply Alembic revision `73e5cd05b219` before bringing up the new memory code. The previous code does not bind row-level security context.
2. Grant the memory gateway runtime role the required table and sequence privileges. Use separate, non-owner runtime roles without `SUPERUSER` or `BYPASSRLS`; the migration enables and forces row-level security on both tables. Verify this for both read and write credentials. Do not give untrusted services direct access under the gateway database role.
3. Existing rows remain in the legacy partition (`tenant_id IS NULL`). Tenant mode never reads or modifies them. Preserve or export legacy records as needed. To move records, authorize an explicit owner-to-tenant mapping, resolve session ID collisions, and copy rows using an authorized maintenance role while preserving session-to-memory relationships. Never infer tenant ownership from the user's memberships.
4. Downgrade refuses to flatten tenant-scoped records into legacy data. Export and remove tenant-scoped rows explicitly before rolling back. The migration and rollback preserve existing legacy rows.

Public session IDs can repeat across tenants. PostgreSQL enforces separate uniqueness for legacy sessions and sessions within each tenant. Tenant memory queries also filter by the authenticated user, including vector searches. The memory client sets tenant and user values transaction-locally on each connection. RLS denies unbound connections and protects against omitted application filters. A caller with arbitrary SQL access under the gateway role could set those values itself, so RLS complements the service and database-credential boundary.

## AgentCore Memory

Set `BEDROCK_AGENTCORE_TENANT_MEMORY_ID` to an explicitly provisioned resource dedicated to tenant traffic. Keep it distinct from `BEDROCK_AGENTCORE_MEMORY_ID` used for legacy calls. Tenant actors derive from tenant and caller identity. Tenant session identifiers also include the caller's public session ID. The encoded identifiers are used for every tenant event read, write, and deletion. Tenant code never discovers a resource or falls back to legacy history. The configured tenant resource may be shared by tenants at the AWS level; separation is enforced by the gateway's actor and session namespaces. Scope the gateway role to its configured resource, and keep agents from calling that resource directly. Resource provisioning and IAM deployment are operator work.

## Delete one memory entry

Send `POST /delete-memory` with the public `session_id` and the `memory_id` returned by memory creation or retrieval. The gateway uses the verified tenant and caller. PostgreSQL additionally matches both IDs. A missing entry or an entry outside the verified scope receives the same HTTP 404 response.

AgentCore returns its stable event ID as `memory_id`. Refresh older results that used generated IDs before attempting deletion. The gateway role needs `bedrock-agentcore:DeleteEvent` on the configured memory resource. The operation deletes one short-term event, which can also remove that event from reconstructed session history. It does not delete the memory resource, erase independent derived long-term records, or purge backups. PostgreSQL deletion removes the selected memory row while preserving the separate session transcript.

## Agentic Chat history

The chat wrapper and Strands agent are request-local. RAG and Glue/Athena also create request-local agents. This removes accidental process-wide conversation continuity in legacy mode while keeping legacy request and response routes.

For persistent tenant chat, set `CHAT_PERSIST_HISTORY=true`, enable tenant authorization at both ends, and configure the Memory Gateway with its PostgreSQL provider and HTTPS endpoint. Clients should keep reusing the same session UUID. Chat stores user and assistant text turns. Tool execution state is request-local. AgentCore events support tenant-scoped reads and writes, while conditional chat history uses PostgreSQL. The AgentCore provider rejects conditional history requests explicitly.

Chat reads a revision from the writer and commits the next turn only if the revision still matches. Two requests can generate concurrently without sharing in-process state, but only one can persist against the same revision. A stale non-streaming request receives HTTP 409. A stale stream emits an error and skips the success event; streamed text before that event is provisional. Cancellation before persistence leaves the conversation unchanged. A write already in progress can complete if the client disconnects at commit time.

## Verification

The tenant migration integration tests use disposable PostgreSQL. Run them with the database configuration in [Tenant identity](tenant-identity.md) and `uv run pytest tests/integ/tenant --confcutdir=tests/integ`. Install pgvector on that PostgreSQL instance to exercise the actual cosine operator. The test substitutes a text embedding column when the extension is unavailable, covering the other database operations and RLS on a real server.
