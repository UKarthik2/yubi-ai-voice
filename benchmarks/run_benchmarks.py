"""Standalone benchmark script entrypoint."""

from __future__ import annotations

import json
from pathlib import Path

from voiceaudit.bench import run_benchmark_suite

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    report = run_benchmark_suite(repo_root=REPO_ROOT, results_dir=REPO_ROOT / "results")
    print("Environment:", json.dumps(report["environment"]))
    for row in report["scaling"]:
        print(
            f"workers={row['workers']}: {row['calls_per_sec']} calls/s "
            f"(p50={row['p50_ms']}ms p95={row['p95_ms']}ms p99={row['p99_ms']}ms, "
            f"rss={row['rss_mb']}MB, 100k/day={row['headroom_vs_100k_day']}x, "
            f"1M/day={row['headroom_vs_1m_day']}x)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
