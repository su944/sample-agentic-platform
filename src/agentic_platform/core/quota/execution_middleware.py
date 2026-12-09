"""Admit agent executions once and hold their leases through streaming."""

import logging

import anyio
from fastapi import HTTPException
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agentic_platform.core.context.request_context import get_tenant_context
from agentic_platform.core.quota import store

logger = logging.getLogger(__name__)


class ExecutionQuotaMiddleware:
    def __init__(self, app: ASGIApp, paths: tuple[str, ...]):
        self.app = app
        self.paths = frozenset(paths)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        tenant = get_tenant_context()
        if (
            tenant is None or scope["type"] != "http"
            or scope.get("method") != "POST" or scope["path"] not in self.paths
        ):
            await self.app(scope, receive, send)
            return

        try:
            # If the parent is cancelled during the database call, still
            # receive the committed ID and enter the cleanup block.
            with anyio.CancelScope(shield=True):
                permit = await run_in_threadpool(store.acquire_execution, tenant.tenant_id)
        except HTTPException as error:
            await JSONResponse(
                {"detail": error.detail}, status_code=error.status_code, headers=error.headers
            )(scope, receive, send)
            return
        except (SQLAlchemyError, RuntimeError):
            logger.error("Execution quota database unavailable")
            await JSONResponse({"detail": "Execution admission unavailable"}, status_code=503)(scope, receive, send)
            return

        started = completed = lease_lost = False

        async def tracked_send(message: Message) -> None:
            nonlocal started, completed
            if message["type"] == "http.response.start":
                started = True
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                completed = True
            await send(message)

        try:
            with anyio.CancelScope() as execution:
                async with anyio.create_task_group() as tasks:
                    async def heartbeat() -> None:
                        nonlocal lease_lost
                        while True:
                            await anyio.sleep(permit.lease_seconds / 3)
                            try:
                                renewed = await run_in_threadpool(store.renew_execution, permit)
                            except (HTTPException, SQLAlchemyError, RuntimeError):
                                renewed = False
                            if not renewed:
                                logger.warning("Execution lease lost")
                                lease_lost = True
                                execution.cancel()
                                return

                    tasks.start_soon(heartbeat)
                    try:
                        await self.app(scope, receive, tracked_send)
                    finally:
                        tasks.cancel_scope.cancel()
            if lease_lost and not started:
                await JSONResponse({"detail": "Execution lease lost"}, status_code=503)(scope, receive, send)
            elif lease_lost and not completed:
                await send({"type": "http.response.body", "body": b"", "more_body": False})
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await run_in_threadpool(store.release_execution, permit)
                except (SQLAlchemyError, RuntimeError):
                    logger.error("Could not release execution lease; it will expire")
