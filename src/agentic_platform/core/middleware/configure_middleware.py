from typing import List
import logging
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agentic_platform.core.middleware.auth.auth_middleware import AuthMiddleware
from agentic_platform.core.quota.execution_middleware import ExecutionQuotaMiddleware
from agentic_platform.core.middleware.path_middleware import PathTransformMiddleware
from agentic_platform.core.middleware.request_context_middleware import RequestContextMiddleware, TENANT_EXEMPT_PATHS

ENVIRONMENT: str = os.getenv("ENVIRONMENT")

def configuration_server_middleware(
    app: FastAPI, path_prefix: str, excluded_paths: List[str] = None, *, execution_paths: tuple[str, ...] = (),
    tenant_blocked_paths: tuple[str, ...] = (),
) -> FastAPI:
    '''
    Configure the middleware for the servers. This is common to all servers.
    FastAPI is like a stack (LIFO) of middleware and order matters.

    Args:
        app: The FastAPI app to configure.
        path_prefix: The path prefix for the server. ALB sends the full path to the pod so we rewrite it in middleware.
        excluded_paths: The paths to exclude from our oAuth middleware.
    '''
    tenant_setting = os.getenv("TENANT_AUTH_ENABLED", "false").lower()
    if tenant_setting not in {"true", "false"}:
        raise ValueError("TENANT_AUTH_ENABLED must be true or false")
    tenant_enabled = tenant_setting == "true"
    if tenant_enabled and execution_paths:
        app.add_middleware(ExecutionQuotaMiddleware, paths=execution_paths)
    app.add_middleware(
        RequestContextMiddleware, tenant_enabled=tenant_enabled, blocked_paths=tenant_blocked_paths,
    )

    # Tenant mode also verifies Cognito locally and on AgentCore so authorization
    # can depend on a verified user subject, including in local development.
    if tenant_enabled:
        # SDK debug messages can include prompts, tool responses, and headers.
        for namespace in ("strands", "botocore", "boto3", "openai", "litellm", "httpx", "httpcore", "bedrock_agentcore"):
            logging.getLogger(namespace).setLevel(logging.WARNING)
        app.add_middleware(AuthMiddleware, excluded_paths=list(TENANT_EXEMPT_PATHS), require_verified_auth=True)
    elif ENVIRONMENT != "agentcore":
        app.add_middleware(AuthMiddleware, excluded_paths=excluded_paths)

    # Converts things like /llm-gateway/model/llama3-70b/converse to /model/llama3-70b/converse
    app.add_middleware(PathTransformMiddleware, path_prefix=path_prefix)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"], # nosemgrep: wildcard-cors
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Service-ID", "X-Tenant-ID"],
        expose_headers=["Retry-After"],
    )

    return app
