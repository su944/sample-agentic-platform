"""Read-only budget metrics for the selected tenant's financial operators."""

from fastapi import APIRouter, HTTPException, Response
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from agentic_platform.core.budget import ledger
from agentic_platform.core.context.request_context import get_tenant_context
from agentic_platform.core.quota import store
from agentic_platform.core.tenant.models import TenantRole

router = APIRouter()


@router.get("/tenant-budget")
def tenant_budget(response: Response):
    tenant = get_tenant_context()
    if tenant is None or tenant.role not in (TenantRole.OWNER, TenantRole.ADMIN):
        raise HTTPException(status_code=403, detail="A tenant owner or admin is required")
    try:
        with store.writer().connect() as conn:
            metrics = ledger.status(conn, tenant.tenant_id, conn.scalar(text("SELECT clock_timestamp()")))
    except (SQLAlchemyError, RuntimeError) as error:
        raise ledger.BudgetUnavailable() from error
    response.headers["Cache-Control"] = "no-store"
    # Keep exact money when decoded by clients with IEEE-754 JSON numbers.
    return {key: str(value) if key.endswith("_nusd") else value for key, value in metrics.items()}
