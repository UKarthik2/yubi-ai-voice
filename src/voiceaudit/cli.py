"""Command-line interface for voiceaudit."""

from __future__ import annotations

import argparse
from pathlib import Path

from voiceaudit.auditlog import verify_log
from voiceaudit.bench import run_benchmark_suite
from voiceaudit.detectors import Tier1DetectorBundle, evaluate_tier1_on_dataset
from voiceaudit.pipeline import AuditPipeline
from voiceaudit.policy import load_policies
from voiceaudit.synth import generate_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _cmd_verify_log(args: argparse.Namespace) -> int:
    res = verify_log(args.log_path)
    print(f"valid={res.valid} records={res.record_count} head_hash={res.head_hash}")
    if not res.valid:
        for err in res.errors:
            print(f"ERROR: {err}")
        return 1
    return 0


def _cmd_synth(args: argparse.Namespace) -> int:
    counts = generate_dataset(
        calls_path=args.calls_out,
        labels_path=args.labels_out,
        n_calls=args.count,
        seed=args.seed,
        split=args.split,
        malformed_rate=args.malformed_rate,
    )
    print(f"Generated dataset: {counts}")
    return 0


def _cmd_train_tier1(args: argparse.Namespace) -> int:
    pack = load_policies(args.policies)
    bundle = Tier1DetectorBundle.train_from_jsonl(
        calls_path=args.calls,
        labels_path=args.labels,
        policy_pack=pack,
        seed=args.seed,
    )
    bundle.save(args.model_out)
    print(f"Saved Tier-1 detector bundle to {args.model_out} ({len(bundle.models)} models)")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    pipeline = AuditPipeline(
        policy_paths=args.policies,
        out_dir=args.out_dir,
        tier1_model_path=args.tier1_model,
        enable_judge=args.enable_judge,
        num_workers=args.workers,
    )
    summary = pipeline.run_batch(args.input)
    print(
        f"Audited {summary.total_ingested} records "
        f"(written={summary.written_records}, skipped_dup={summary.duplicates_skipped}) "
        f"in {summary.elapsed_seconds}s ({summary.calls_per_second} calls/s) | "
        f"p50={summary.p50_ms}ms p95={summary.p95_ms}ms p99={summary.p99_ms}ms"
    )
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    pipeline = AuditPipeline(
        policy_paths=args.policies,
        out_dir=args.out_dir,
        tier1_model_path=args.tier1_model,
        enable_judge=args.enable_judge,
        num_workers=1,
    )
    processed = pipeline.watch(
        args.input,
        poll_interval_s=args.poll_interval,
        max_polls=args.max_polls,
    )
    print(f"Watch mode processed {processed} call(s).")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    results_dir = args.out_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    default_policy = REPO_ROOT / "policies" / "default_safety.yaml"
    train_calls = REPO_ROOT / "data" / "sample" / "train_2k.jsonl"
    train_labels = REPO_ROOT / "data" / "sample" / "train_2k_labels.jsonl"
    heldout_calls = REPO_ROOT / "data" / "sample" / "heldout_1k.jsonl"
    heldout_labels = REPO_ROOT / "data" / "sample" / "heldout_1k_labels.jsonl"
    sample_calls = REPO_ROOT / "data" / "sample" / "sample_2k.jsonl"

    pack = load_policies([default_policy])
    model_path = results_dir / "tier1_bundle.joblib"
    bundle = Tier1DetectorBundle.train_from_jsonl(
        calls_path=train_calls,
        labels_path=train_labels,
        policy_pack=pack,
        seed=42,
    )
    bundle.save(model_path)

    audit_log = results_dir / "audit_log.jsonl"
    if audit_log.exists():
        audit_log.unlink()

    pipeline = AuditPipeline(
        policy_paths=[default_policy],
        out_dir=results_dir,
        tier1_model_path=model_path,
        enable_judge=False,
        num_workers=args.workers,
    )
    summary = pipeline.run_batch(sample_calls)
    verify = verify_log(summary.audit_log_path)
    heldout_eval = evaluate_tier1_on_dataset(
        bundle=bundle,
        calls_path=heldout_calls,
        labels_path=heldout_labels,
        policy_pack=pack,
    )

    print(
        f"[run] audited={summary.total_ingested} written={summary.written_records} "
        f"throughput={summary.calls_per_second} calls/s "
        f"p50={summary.p50_ms}ms p95={summary.p95_ms}ms p99={summary.p99_ms}ms"
    )
    print(f"[verify-log] valid={verify.valid} records={verify.record_count}")
    for rule_id, m in heldout_eval.items():
        print(
            f"[tier1 held-out synthetic] {rule_id}: "
            f"P={m.precision} R={m.recall} F1={m.f1} ECE={m.ece}"
        )
    return 0 if verify.valid else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    report = run_benchmark_suite(repo_root=REPO_ROOT, results_dir=args.out_dir, seed=args.seed)
    env = report["environment"]
    print(
        f"[env] python={env['python_version']} cpus={env['cpu_count_logical']} "
        f"ram_gb={env['total_ram_gb']} seed={env['seed']}"
    )
    for row in report["scaling"]:
        print(
            f"[bench] workers={row['workers']} throughput={row['calls_per_sec']} calls/s "
            f"p50={row['p50_ms']}ms p95={row['p95_ms']}ms p99={row['p99_ms']}ms "
            f"rss={row['rss_mb']}MB 100k/day={row['headroom_vs_100k_day']}x "
            f"1M/day={row['headroom_vs_1m_day']}x"
        )
    ttd = report["heldout_per_rule"].get("_time_to_detect_ms", {})
    if ttd:
        print(f"[time-to-detect] p50={ttd['p50_ms']}ms p95={ttd['p95_ms']}ms p99={ttd['p99_ms']}ms")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for voiceaudit subcommands."""
    parser = argparse.ArgumentParser(prog="voiceaudit", description="Voice agent safety auditor")
    sub = parser.add_subparsers(dest="command", required=True)

    verify_p = sub.add_parser("verify-log", help="Verify hash-chained audit JSONL integrity")
    verify_p.add_argument("log_path", type=Path, help="Path to audit_log.jsonl")

    synth_p = sub.add_parser("synth", help="Generate seeded synthetic calls + labels")
    synth_p.add_argument("--calls-out", type=Path, required=True)
    synth_p.add_argument("--labels-out", type=Path, required=True)
    synth_p.add_argument("--count", type=int, default=2000)
    synth_p.add_argument("--seed", type=int, default=42)
    synth_p.add_argument("--split", type=str, default="train")
    synth_p.add_argument("--malformed-rate", type=float, default=0.0)

    train_p = sub.add_parser("train-tier1", help="Train calibrated Tier-1 detectors")
    train_p.add_argument("--calls", type=Path, required=True)
    train_p.add_argument("--labels", type=Path, required=True)
    train_p.add_argument("--policies", type=Path, nargs="+", required=True)
    train_p.add_argument("--model-out", type=Path, required=True)
    train_p.add_argument("--seed", type=int, default=42)

    audit_p = sub.add_parser("audit", help="Run batch audit over a JSONL call stream")
    audit_p.add_argument("--input", type=Path, required=True)
    audit_p.add_argument("--policies", type=Path, nargs="+", required=True)
    audit_p.add_argument("--out-dir", type=Path, required=True)
    audit_p.add_argument("--tier1-model", type=Path, default=None)
    audit_p.add_argument("--enable-judge", action="store_true")
    audit_p.add_argument("--workers", type=int, default=1)

    watch_p = sub.add_parser("watch", help="Continuously tail a JSONL file or directory")
    watch_p.add_argument("--input", type=Path, required=True)
    watch_p.add_argument("--policies", type=Path, nargs="+", required=True)
    watch_p.add_argument("--out-dir", type=Path, required=True)
    watch_p.add_argument("--tier1-model", type=Path, default=None)
    watch_p.add_argument("--enable-judge", action="store_true")
    watch_p.add_argument("--poll-interval", type=float, default=0.25)
    watch_p.add_argument("--max-polls", type=int, default=None)

    run_p = sub.add_parser("run", help="Run end-to-end sample audit & evaluation")
    run_p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    run_p.add_argument("--workers", type=int, default=2)

    bench_p = sub.add_parser(
        "bench",
        help="Run throughput, latency, memory, and held-out benchmarks",
    )
    bench_p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    bench_p.add_argument("--seed", type=int, default=42)

    ns = parser.parse_args(argv)
    if ns.command == "verify-log":
        return _cmd_verify_log(ns)
    if ns.command == "synth":
        return _cmd_synth(ns)
    if ns.command == "train-tier1":
        return _cmd_train_tier1(ns)
    if ns.command == "audit":
        return _cmd_audit(ns)
    if ns.command == "watch":
        return _cmd_watch(ns)
    if ns.command == "run":
        return _cmd_run(ns)
    if ns.command == "bench":
        return _cmd_bench(ns)

    print(f"Subcommand {ns.command!r} will be enabled in Phase 6.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
