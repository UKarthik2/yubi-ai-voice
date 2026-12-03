"""Command-line interface for voiceaudit."""

from __future__ import annotations

import argparse
from pathlib import Path

from voiceaudit.auditlog import verify_log


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for voiceaudit subcommands."""
    parser = argparse.ArgumentParser(prog="voiceaudit", description="Voice agent safety auditor")
    sub = parser.add_subparsers(dest="command", required=True)

    verify_p = sub.add_parser("verify-log", help="Verify hash-chained audit JSONL integrity")
    verify_p.add_argument("log_path", type=Path, help="Path to audit_log.jsonl")

    sub.add_parser("run", help="Run end-to-end sample audit & benchmarks (available Phase 5+)")
    sub.add_parser("bench", help="Run benchmark suite (available Phase 6+)")

    ns = parser.parse_args(argv)
    if ns.command == "verify-log":
        res = verify_log(ns.log_path)
        print(
            f"valid={res.valid} records={res.record_count} head_hash={res.head_hash}"
        )
        if not res.valid:
            for err in res.errors:
                print(f"ERROR: {err}")
            return 1
        return 0

    print(f"Subcommand {ns.command!r} will be enabled in later phases.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
