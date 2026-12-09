"""Bind authentication and verified tenant context for an entire HTTP response."""

import logging

from fastapi import HTTPException
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from agentic_platform.core.context.request_context import auth_context_var, auth_token_var, tenant_context_var
from agentic_platform.core.tenant.service import authorize_tenant

logger = logging.getLogger(__name__)
TENANT_EXEMPT_PATHS = frozenset({"/health", "/ping", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"})


class RequestContextMiddleware:
    """Propagate request-local auth, including while an SSE stream is open."""

    def __init__(self, app: ASGIApp, tenant_enabled: bool = False, blocked_paths: tuple[str, ...] = ()):
        self.app = app
        self.tenant_enabled = tenant_enabled
        self.blocked_paths = frozenset(blocked_paths)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope)
        auth = getattr(request.state, "auth", None)
        tenant = None
        selections = request.headers.getlist("X-Tenant-ID")
        if not self.tenant_enabled and selections:
            await JSONResponse(
                {"detail": "Tenant authorization is disabled on this service"}, status_code=403
            )(scope, receive, send)
            return
        if self.tenant_enabled and request.method != "OPTIONS" and request.url.path not in TENANT_EXEMPT_PATHS:
            try:
                tenant = await run_in_threadpool(authorize_tenant, auth, selections)
            except HTTPException as error:
                await JSONResponse({"detail": error.detail}, status_code=error.status_code)(scope, receive, send)
                return
            except (SQLAlchemyError, RuntimeError):
                logger.error("Tenant authorization repository unavailable")
                await JSONResponse({"detail": "Tenant authorization unavailable"}, status_code=503)(scope, receive, send)
                return

        if tenant is not None and scope["path"] in self.blocked_paths:
            await JSONResponse(
                {"detail": "This service does not have tenant-scoped data access"}, status_code=403
            )(scope, receive, send)
            return

        header = request.headers.get("Authorization", "").split()
        bearer = header[1] if auth is not None and len(header) == 2 and header[0].lower() == "bearer" else None
        auth_reset = auth_context_var.set(auth)
        bearer_reset = auth_token_var.set(bearer)
        tenant_reset = tenant_context_var.set(tenant)
        try:
            await self.app(scope, receive, send)
        finally:
            tenant_context_var.reset(tenant_reset)
            auth_token_var.reset(bearer_reset)
            auth_context_var.reset(auth_reset)
