"""Reserve model capacity and reconcile provider-reported usage and cost."""

from collections.abc import Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_CEILING, localcontext
import logging
import re

import anyio
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from agentic_platform.core.budget.ledger import BudgetUnavailable, CostEvidence, ModelCall
from agentic_platform.core.context.request_context import get_tenant_context
from agentic_platform.core.quota import store

logger = logging.getLogger(__name__)


@dataclass
class ModelUsage:
    total: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    response_cost_nusd: int | None = None
    provider_request_id: str | None = None
    terminal: bool = True

    def observe(self, usage: Mapping | None, *, embedding=False) -> None:
        if not isinstance(usage, Mapping):
            return
        total = usage.get("total_tokens", usage.get("totalTokens"))
        prompt = usage.get("prompt_tokens", usage.get("inputTokens"))
        completion = usage.get("completion_tokens", usage.get("outputTokens"))
        if embedding:
            prompt = prompt if prompt is not None else total
            completion = 0
        if type(prompt) is int and type(completion) is int and min(prompt, completion) >= 0:
            # Ignore zero placeholders and inconsistent cumulative snapshots.
            combined = prompt + completion
            if combined > 0 and (total is None or total == combined) and combined >= (self.total or 0):
                self.input_tokens, self.output_tokens = prompt, completion
                self.total = combined
                return
        if type(total) is int and total > (self.total or 0):
            self.total = total
            self.input_tokens = self.output_tokens = None

    def observe_response_cost(self, value: str | None) -> None:
        # A zero price can be a provider placeholder; require positive header
        # evidence. An operator can reconcile an independently confirmed zero.
        if not isinstance(value, str) or len(value) > 60:
            return
        try:
            amount = Decimal(value)
            if amount.is_finite() and 0 < amount < Decimal("1e20"):
                with localcontext() as context:
                    context.prec = 80
                    self.response_cost_nusd = int((amount * 10**9).to_integral_value(rounding=ROUND_CEILING))
        except InvalidOperation:
            pass

    def observe_reference(self, value) -> None:
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", value):
            self.provider_request_id = value

    def evidence(self, completed: bool):
        if not completed:
            return CostEvidence(provider_request_id=self.provider_request_id)
        return CostEvidence(self.input_tokens, self.output_tokens, self.response_cost_nusd, self.provider_request_id)


def _reserve(tenant_id, call: ModelCall):
    try:
        return store.reserve_tokens(tenant_id, call)
    except (SQLAlchemyError, RuntimeError):
        logger.error("Model admission database unavailable")
        raise store.QuotaUnavailable() from None


def _mark(reservation) -> None:
    try:
        store.mark_dispatched(reservation)
    except (SQLAlchemyError, RuntimeError):
        raise BudgetUnavailable() from None


def _settle(reservation, usage: ModelUsage, completed: bool) -> None:
    try:
        store.settle_tokens(reservation, usage.total if completed else None, usage.evidence(completed))
    except (SQLAlchemyError, RuntimeError, store.QuotaUnavailable, BudgetUnavailable):
        # Charges stay reserved when reconciliation itself cannot reach the database.
        logger.error("Model reconciliation unavailable", extra={
            "tenant_id": str(reservation.tenant_id), "reservation_id": str(reservation.id),
        })


@contextmanager
def accounting(call: ModelCall):
    tenant = get_tenant_context()
    usage = ModelUsage()
    reservation = _reserve(tenant.tenant_id, call) if tenant is not None else None
    if reservation is None:
        yield usage
        return
    # If dispatch marking fails, do not send to the provider. The operator can
    # release a receipt only if it was never marked as dispatched.
    _mark(reservation)
    completed = False
    try:
        yield usage
        completed = True
    finally:
        _settle(reservation, usage, completed and usage.terminal)


@asynccontextmanager
async def async_accounting(call: ModelCall):
    tenant = get_tenant_context()
    usage = ModelUsage()
    if tenant is None:
        yield usage
        return
    with anyio.CancelScope(shield=True):
        reservation = await run_in_threadpool(_reserve, tenant.tenant_id, call)
        await run_in_threadpool(_mark, reservation)

    completed = False
    try:
        yield usage
        completed = True
    finally:
        with anyio.CancelScope(shield=True):
            await run_in_threadpool(_settle, reservation, usage, completed and usage.terminal)
