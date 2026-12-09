"""Operator reconciliation CLI. Requires privileged PostgreSQL access."""

import argparse
import json
from uuid import UUID

from sqlalchemy import text

from agentic_platform.core.budget import ledger
from agentic_platform.core.quota import store


def _money(value: str) -> int:
    try:
        money = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Amount must be an integer number of nano-USD") from error
    if not 0 <= money < 10**30:
        raise argparse.ArgumentTypeError("Amount must be nonnegative and at most 30 digits")
    return money


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenant", type=UUID, required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("status")
    actions.add_parser("outstanding")
    for name in ("mark-unknown", "release-undispatched", "settle"):
        command = actions.add_parser(name)
        command.add_argument("receipt", type=UUID)
        if name == "settle":
            command.add_argument("--amount-nusd", required=True, type=_money)
    args = parser.parse_args(argv)
    if args.action in ("status", "outstanding"):
        with store.writer().connect() as conn:
            if args.action == "status":
                data = ledger.status(conn, args.tenant, conn.scalar(text("SELECT clock_timestamp()")))
            else:
                rows = conn.execute(text("""
                    SELECT id, month, provider, model, operation, provider_request_id, estimate_nusd,
                           state, created_at, dispatched_at
                    FROM tenant_budget_reservation
                    WHERE tenant_id = :tenant AND state IN ('RESERVED', 'UNKNOWN')
                    ORDER BY created_at, id LIMIT 100
                """), {"tenant": args.tenant}).mappings()
                data = [dict(row) for row in rows]
    else:
        state = store.settle_tokens(
            store.Reservation(args.tenant, args.receipt, billable=True), None,
            operator_cost=getattr(args, "amount_nusd", None), release=args.action == "release-undispatched",
        )
        data = {"new_state": state}
    print(json.dumps(data, default=str))


if __name__ == "__main__":
    main()
