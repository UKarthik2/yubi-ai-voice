"""Benchmark runner: throughput, latency quantiles, memory, capacity, and held-out metrics."""

from __future__ import annotations

import json
import os
import platform
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psutil

from voiceaudit.detectors import Tier1DetectorBundle, evaluate_tier1_on_dataset
from voiceaudit.engine import Tier0Engine
from voiceaudit.models import CallRecord
from voiceaudit.pipeline import AuditPipeline
from voiceaudit.policy import load_policies


def collect_environment_info(*, seed: int) -> dict[str, Any]:
    """Capture host CPU, RAM, OS, Python version, and seed for reproducible reports."""
    mem = psutil.virtual_memory()
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count_logical": os.cpu_count() or 1,
        "total_ram_gb": round(mem.total / (1024**3), 2),
        "seed": seed,
    }


def evaluate_all_rules_on_heldout(
    *,
    calls_path: Path,
    labels_path: Path,
    policy_path: Path,
    tier1_bundle: Tier1DetectorBundle,
) -> dict[str, dict[str, Any]]:
    """Compute per-rule P/R/F1 and confusion matrix across Tier-0 and Tier-1 on held-out."""
    pack = load_policies([policy_path])
    tier0 = Tier0Engine(pack)
    all_rules = pack.active_rules()

    counts: dict[str, dict[str, int]] = {
        r.id: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for r in all_rules
    }
    detect_times_ms: list[float] = []

    with (
        calls_path.open("r", encoding="utf-8") as cfh,
        labels_path.open("r", encoding="utf-8") as lfh,
    ):
        for raw_call, raw_label in zip(cfh, lfh, strict=True):
            label = json.loads(raw_label)
            if label.get("expected_status") == "UNVERIFIED/QUARANTINED":
                continue
            call = CallRecord.model_validate_json(raw_call)
            expected = set(label.get("expected_rules", []))

            t0 = time.perf_counter()
            v0 = tier0.evaluate(call)
            t1_rules = pack.active_rules(region=call.metadata.region, tier=1)
            v1 = tier1_bundle.evaluate_call(call=call, rules=t1_rules, judge=None)
            detect_times_ms.append((time.perf_counter() - t0) * 1000.0)

            predicted = {v.rule_id for v in v0.violations} | {v.rule_id for v in v1}
            for rule in all_rules:
                in_exp = rule.id in expected
                in_pred = rule.id in predicted
                if in_exp and in_pred:
                    counts[rule.id]["tp"] += 1
                elif not in_exp and in_pred:
                    counts[rule.id]["fp"] += 1
                elif in_exp and not in_pred:
                    counts[rule.id]["fn"] += 1
                else:
                    counts[rule.id]["tn"] += 1

    metrics: dict[str, dict[str, Any]] = {}
    for rule in all_rules:
        c = counts[rule.id]
        tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        metrics[rule.id] = {
            "tier": rule.tier,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    if detect_times_ms:
        detect_times_ms.sort()
        n = len(detect_times_ms)
        metrics["_time_to_detect_ms"] = {
            "p50_ms": round(detect_times_ms[n // 2], 4),
            "p95_ms": round(detect_times_ms[int(n * 0.95)], 4),
            "p99_ms": round(detect_times_ms[min(n - 1, int(n * 0.99))], 4),
        }
    return metrics


def run_benchmark_suite(
    *,
    repo_root: Path,
    results_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Run throughput/latency scaling, memory, capacity, and held-out accuracy benchmarks."""
    results_dir.mkdir(parents=True, exist_ok=True)
    policy_path = repo_root / "policies" / "default_safety.yaml"
    sample_calls = repo_root / "data" / "sample" / "sample_2k.jsonl"
    train_calls = repo_root / "data" / "sample" / "train_2k.jsonl"
    train_labels = repo_root / "data" / "sample" / "train_2k_labels.jsonl"
    heldout_calls = repo_root / "data" / "sample" / "heldout_1k.jsonl"
    heldout_labels = repo_root / "data" / "sample" / "heldout_1k_labels.jsonl"

    pack = load_policies([policy_path])
    model_path = results_dir / "tier1_bundle.joblib"
    bundle = Tier1DetectorBundle.train_from_jsonl(
        calls_path=train_calls,
        labels_path=train_labels,
        policy_pack=pack,
        seed=seed,
    )
    bundle.save(model_path)

    env_info = collect_environment_info(seed=seed)
    cpu_n = max(1, int(env_info["cpu_count_logical"]))
    worker_counts = sorted({1, 2, 4, min(cpu_n, 8)})

    scaling_results: list[dict[str, Any]] = []
    proc = psutil.Process()

    for workers in worker_counts:
        with tempfile.TemporaryDirectory() as tmp:
            rss_before_mb = proc.memory_info().rss / (1024**2)
            pipeline = AuditPipeline(
                policy_paths=[policy_path],
                out_dir=Path(tmp),
                tier1_model_path=model_path,
                enable_judge=False,
                num_workers=workers,
            )
            summary = pipeline.run_batch(sample_calls)
            rss_after_mb = proc.memory_info().rss / (1024**2)

            cps = summary.calls_per_second
            daily_cap = int(cps * 86400)
            scaling_results.append(
                {
                    "workers": workers,
                    "calls": summary.total_ingested,
                    "elapsed_s": summary.elapsed_seconds,
                    "calls_per_sec": cps,
                    "p50_ms": summary.p50_ms,
                    "p95_ms": summary.p95_ms,
                    "p99_ms": summary.p99_ms,
                    "rss_mb": round(max(rss_before_mb, rss_after_mb), 2),
                    "projected_calls_per_day": daily_cap,
                    "headroom_vs_100k_day": round(daily_cap / 100_000, 2),
                    "headroom_vs_1m_day": round(daily_cap / 1_000_000, 2),
                }
            )

    heldout_all = evaluate_all_rules_on_heldout(
        calls_path=heldout_calls,
        labels_path=heldout_labels,
        policy_path=policy_path,
        tier1_bundle=bundle,
    )
    tier1_calib = evaluate_tier1_on_dataset(
        bundle=bundle,
        calls_path=heldout_calls,
        labels_path=heldout_labels,
        policy_pack=pack,
    )
    calibration_dict = {
        rule_id: {
            "category": m.category,
            "precision": m.precision,
            "recall": m.recall,
            "f1": m.f1,
            "ece": m.ece,
            "confusion_matrix": {"tp": m.tp, "fp": m.fp, "fn": m.fn, "tn": m.tn},
            "calibration_bins": [asdict(b) for b in m.calibration_bins],
        }
        for rule_id, m in tier1_calib.items()
    }

    report: dict[str, Any] = {
        "environment": env_info,
        "scaling": scaling_results,
        "heldout_per_rule": heldout_all,
        "tier1_calibration_synthetic_heldout": calibration_dict,
    }

    (results_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_markdown_report(results_dir / "benchmark_report.md", report)
    return report


def _write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    env = report["environment"]
    lines = [
        "# VoiceAudit Benchmark Report",
        "",
        "## Environment",
        f"- Python: `{env['python_version']}`",
        f"- Platform: `{env['platform']}`",
        f"- CPU: `{env['processor']}` ({env['cpu_count_logical']} logical cores)",
        f"- RAM: `{env['total_ram_gb']} GB`",
        f"- Seed: `{env['seed']}`",
        "",
        "## Throughput & Latency Scaling (2,000-call sample)",
        "| Workers | Elapsed (s) | Calls/s | p50 (ms) | p95 (ms) | p99 (ms) "
        "| RSS (MB) | vs 100k/day | vs 1M/day |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["scaling"]:
        lines.append(
            f"| {row['workers']} | {row['elapsed_s']} | {row['calls_per_sec']} | "
            f"{row['p50_ms']} | {row['p95_ms']} | {row['p99_ms']} | {row['rss_mb']} | "
            f"{row['headroom_vs_100k_day']}x | {row['headroom_vs_1m_day']}x |"
        )

    lines.extend(
        [
            "",
            "## Held-Out Per-Rule Accuracy (Synthetic Held-Out Split, n=1,000)",
            "| Rule ID | Tier | TP | FP | FN | TN | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rule_id, m in report["heldout_per_rule"].items():
        if rule_id.startswith("_"):
            continue
        lines.append(
            f"| {rule_id} | {m['tier']} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} | "
            f"{m['precision']} | {m['recall']} | {m['f1']} |"
        )

    lines.extend(
        [
            "",
            "## Tier-1 Calibration (Synthetic Held-Out, Disjoint Templates)",
            "| Rule ID | Category | ECE |",
            "|---|---|---:|",
        ]
    )
    for rule_id, c in report["tier1_calibration_synthetic_heldout"].items():
        lines.append(f"| {rule_id} | {c['category']} | {c['ece']} |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
