"""Phase 5 tests: sharded pipeline, idempotency, fail-closed quarantine, watch mode,
Prometheus metrics, and agent sliding-window kill-switch alerts.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from voiceaudit.auditlog import verify_log
from voiceaudit.models import (
    AuditVerdict,
    CallMetadata,
    CallRecord,
    Severity,
    Speaker,
    Turn,
    VerdictStatus,
    Violation,
)
from voiceaudit.pipeline import AuditPipeline, shard_for_call_id
from voiceaudit.synth import generate_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY = REPO_ROOT / "policies" / "default_safety.yaml"


def test_deterministic_sharding_and_cross_worker_byte_identity(tmp_path: Path) -> None:
    assert shard_for_call_id("call-abc", 4) == shard_for_call_id("call-abc", 4)

    calls_path = tmp_path / "calls.jsonl"
    labels_path = tmp_path / "labels.jsonl"
    generate_dataset(
        calls_path=calls_path,
        labels_path=labels_path,
        n_calls=120,
        seed=77,
        split="train",
        malformed_rate=0.05,
    )

    out1 = tmp_path / "out_w1"
    out2 = tmp_path / "out_w2"
    p1 = AuditPipeline(policy_paths=[DEFAULT_POLICY], out_dir=out1, num_workers=1)
    p2 = AuditPipeline(policy_paths=[DEFAULT_POLICY], out_dir=out2, num_workers=2)

    s1 = p1.run_batch(calls_path)
    s2 = p2.run_batch(calls_path)

    assert s1.total_ingested == 120
    assert s2.total_ingested == 120
    assert s1.written_records == 120
    assert s2.written_records == 120
    assert out1.joinpath("audit_log.jsonl").read_bytes() == out2.joinpath(
        "audit_log.jsonl"
    ).read_bytes()
    assert verify_log(s1.audit_log_path).valid is True
    assert verify_log(s2.audit_log_path).valid is True


def test_idempotency_and_fail_closed_quarantine_in_pipeline(tmp_path: Path) -> None:
    t0 = datetime(2026, 5, 12, 14, 0, 0, tzinfo=UTC)
    good = CallRecord(
        metadata=CallMetadata(
            call_id="dup-call-1",
            agent_id="agent-1",
            region="US-CA",
            local_start_time=t0,
            timezone="America/Los_Angeles",
        ),
        turns=[
            Turn(
                turn_index=0,
                speaker=Speaker.AGENT,
                text="Hello, I am an AI assistant.",
                timestamp=t0,
            )
        ],
    )
    good_line = json.dumps(good.model_dump(mode="json"))
    bad_line = '{"metadata": {"call_id": "bad-json-1"'

    calls_path = tmp_path / "dup_and_bad.jsonl"
    calls_path.write_text(f"{good_line}\n{good_line}\n{bad_line}\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    pipeline = AuditPipeline(policy_paths=[DEFAULT_POLICY], out_dir=out_dir, num_workers=1)
    summary = pipeline.run_batch(calls_path)

    assert summary.total_ingested == 3
    assert summary.written_records == 2
    assert summary.duplicates_skipped == 1

    entries = [
        json.loads(line)
        for line in summary.audit_log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(entries) == 2
    assert entries[0]["verdict"]["call_id"] == "dup-call-1"
    assert entries[1]["verdict"]["status"] == VerdictStatus.QUARANTINED.value
    assert verify_log(summary.audit_log_path).valid is True


def test_prometheus_metrics_and_kill_switch_alert(tmp_path: Path) -> None:
    out_dir = tmp_path / "metrics_out"
    pipeline = AuditPipeline(
        policy_paths=[DEFAULT_POLICY],
        out_dir=out_dir,
        kill_switch_window=10,
        kill_switch_min_calls=5,
        kill_switch_threshold=0.40,
    )
    ts = datetime(2026, 5, 12, 14, 0, 0, tzinfo=UTC)
    for idx in range(6):
        violations = (
            [
                Violation(
                    rule_id="INV-003-DO-NOT-CALL",
                    severity=Severity.CRITICAL,
                    tier=0,
                    description="DNC violation",
                    evidence_span="dnc_status=true",
                    turn_index=0,
                    timestamp=ts,
                )
            ]
            if idx < 3
            else []
        )
        verdict = AuditVerdict.from_violations(
            call_id=f"ks-{idx}",
            agent_id="agent-risky",
            violations=violations,
            policy_version="1.0.0",
            audited_at=ts,
        )
        pipeline._commit_verdict(verdict, latency_s=0.002)

    pipeline._flush_artifacts()
    prom_text = pipeline.metrics_path.read_text(encoding="utf-8")
    assert "voiceaudit_calls_audited_total" in prom_text
    assert 'voiceaudit_agent_quarantine_recommended{agent_id="agent-risky"} 1' in prom_text

    alerts = json.loads(pipeline.alerts_path.read_text(encoding="utf-8"))
    assert len(alerts) == 1
    assert alerts[0]["agent_id"] == "agent-risky"
    assert alerts[0]["critical_rate"] >= 0.40


def test_watch_mode_tails_new_calls_incrementally(tmp_path: Path) -> None:
    watch_file = tmp_path / "stream.jsonl"
    t0 = datetime(2026, 5, 12, 14, 0, 0, tzinfo=UTC)
    c1 = CallRecord(
        metadata=CallMetadata(
            call_id="watch-1",
            agent_id="agent-1",
            region="US-CA",
            local_start_time=t0,
            timezone="America/Los_Angeles",
        ),
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="I am an AI assistant.", timestamp=t0)
        ],
    )
    c2 = c1.model_copy(deep=True)
    c2.metadata.call_id = "watch-2"
    c2.metadata.dnc_status = True

    watch_file.write_text(json.dumps(c1.model_dump(mode="json")) + "\n", encoding="utf-8")

    out_dir = tmp_path / "watch_out"
    pipeline = AuditPipeline(policy_paths=[DEFAULT_POLICY], out_dir=out_dir)
    processed_1 = pipeline.watch(watch_file, poll_interval_s=0.01, max_polls=2)
    assert processed_1 == 1

    with watch_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(c2.model_dump(mode="json")) + "\n")

    processed_2 = pipeline.watch(watch_file, poll_interval_s=0.01, max_polls=2)
    assert processed_2 == 1
    res = verify_log(pipeline.audit_log_path)
    assert res.valid is True
    assert res.record_count == 2
