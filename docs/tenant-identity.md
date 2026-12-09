# Tenant identity

Milestone 1 adds a PostgreSQL tenant registry and verifies tenant membership before an opted-in HTTP service starts handling a request. It provides a trusted identity for later memory, budget, and quota enforcement. Wait for the memory isolation milestone, including removal of shared mutable agent history, before serving multiple tenants on one deployment. Tenant selection alone does not isolate the existing memory or chat history.

## Configure a service

1. Apply Alembic revision `51b90f0ba646` using the existing PostgreSQL migration workflow. The revision adds `tenant` and `tenant_membership` without changing the existing user or memory tables.
2. As a database operator, create a tenant with an operator-assigned UUID and add one membership per Cognito user subject. A user can have different roles in different tenants. Provision existing users explicitly. The old `platform_user.organization_id` field and any existing memory rows stay unchanged.
3. Give each participating service a PostgreSQL connection to the writer endpoint with `SELECT` on both tenant tables. Reuse the service's platform database configuration and grant write access to membership data only to the operator. When configured for Aurora IAM authentication, the service also needs database connectivity and the corresponding `rds-db:connect` permission.
4. Set `TENANT_AUTH_ENABLED=true` on the participating service, and supply its Cognito registration (`AWS_DEFAULT_REGION`, `COGNITO_USER_POOL_ID`, `COGNITO_USER_CLIENT_ID`, and a distinct `COGNITO_M2M_CLIENT_ID` if used). Tenant mode verifies Cognito access tokens even for local development and AgentCore requests. The caller must forward a verifiable user bearer token. An AgentCore deployment that only passes platform-managed identity outside the request bearer token needs an identity adapter before enabling tenant mode.
5. Send one `X-Tenant-ID` header with the requested tenant UUID and the caller's bearer access token. During Milestone 1 use the mode to validate ingress and signed identity. Downstream tenant selection propagation and authorization at each memory backend are subsequent work.

Example operator provisioning:

```sql
BEGIN;
INSERT INTO tenant (id, name)
VALUES ('ae936c39-8200-4109-805e-782a8bc47ba4', 'Team A');

INSERT INTO tenant_membership (tenant_id, user_id, role)
VALUES ('ae936c39-8200-4109-805e-782a8bc47ba4', 'verified-cognito-sub', 'member');
COMMIT;
```

Roles are `owner`, `admin`, and `member`. Milestone 1 exposes the verified role for downstream policy. Membership and tenant rows can independently be suspended by setting `status='suspended'`. Lookup uses the writer endpoint so an asynchronous reader replica cannot serve a stale authorization after suspension. A request already authorized can finish.

## Request outcomes

Missing or invalid credentials receive HTTP 401. A missing, repeated, or malformed tenant selection receives HTTP 400. Service identities, missing memberships, and suspended tenants or memberships receive HTTP 403. Authorization database failures receive HTTP 503. Health, documentation, and browser preflight routes do not require tenant selection.

A tenant ID or user ID supplied in an application payload does not determine the verified context. The middleware keeps context bound through stream completion and clears it on exit.

## Local verification

Run `uv run pytest tests/unit/core/tenant -q` from the repository root. The tests substitute Cognito verification and membership reads while exercising the HTTP middleware.

The migration integration test needs a disposable PostgreSQL database. Set `TEST_TENANT_DATABASE_URL` to its SQLAlchemy URL, configure the local `PG_*` variables as for the existing PostgreSQL integration tests, and run:

```sh
uv run pytest tests/integ/tenant/test_tenant_migration.py --confcutdir=tests/integ
```

The test runs the new revision's upgrade, exercises the real membership query and constraints, runs the downgrade, and rolls back its transaction.
