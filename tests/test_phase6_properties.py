"""Phase 6 property-based (Hypothesis) and concurrency/crash-recovery stress tests."""

from __future__ import annotations

import json
import random
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from voiceaudit.auditlog import verify_log
from voiceaudit.engine import Tier0Engine
from voiceaudit.ingest import parse_raw_line
from voiceaudit.models import (
    CallMetadata,
    CallRecord,
    Speaker,
    Turn,
    VerdictStatus,
)
from voiceaudit.pipeline import AuditPipeline
from voiceaudit.policy import load_policy
from voiceaudit.synth import generate_dataset, generate_one_item

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY = REPO_ROOT / "policies" / "default_safety.yaml"


@settings(max_examples=20, deadline=None)
@given(
    repeats=st.integers(min_value=1, max_value=5),
    seed=st.integers(min_value=1, max_value=10_000),
)
def test_property_exactly_once_under_repeats_and_shuffling(repeats: int, seed: int) -> None:
    rng = random.Random(seed)
    items = [generate_one_item(index=i, rng=rng, split="prop") for i in range(6)]
    repeated_lines = [it.raw_jsonl for it in items for _ in range(repeats)]
    rng.shuffle(repeated_lines)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        calls_path = tmp_path / "shuffled.jsonl"
        calls_path.write_text("\n".join(repeated_lines) + "\n", encoding="utf-8")

        pipeline = AuditPipeline(
            policy_paths=[DEFAULT_POLICY],
            out_dir=tmp_path / "out",
            num_workers=1,
        )
        summary = pipeline.run_batch(calls_path)
        assert summary.written_records == 6
        assert summary.duplicates_skipped == 6 * (repeats - 1)
        assert verify_log(summary.audit_log_path).valid is True


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(min_value=1, max_value=10_000))
def test_property_determinism_across_runs(seed: int) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        calls_path = tmp_path / "calls.jsonl"
        labels_path = tmp_path / "labels.jsonl"
        generate_dataset(
            calls_path=calls_path,
            labels_path=labels_path,
            n_calls=25,
            seed=seed,
            split="prop",
            malformed_rate=0.1,
        )
        p1 = AuditPipeline(policy_paths=[DEFAULT_POLICY], out_dir=tmp_path / "o1", num_workers=1)
        p2 = AuditPipeline(policy_paths=[DEFAULT_POLICY], out_dir=tmp_path / "o2", num_workers=1)
        s1 = p1.run_batch(calls_path)
        s2 = p2.run_batch(calls_path)
        assert s1.audit_log_path.read_bytes() == s2.audit_log_path.read_bytes()


@settings(max_examples=20, deadline=None)
@given(
    tamper_line=st.integers(min_value=0, max_value=9),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_property_hash_chain_detects_any_record_tampering(tamper_line: int, seed: int) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        calls_path = tmp_path / "calls.jsonl"
        labels_path = tmp_path / "labels.jsonl"
        generate_dataset(
            calls_path=calls_path,
            labels_path=labels_path,
            n_calls=10,
            seed=seed,
            split="tamper",
        )
        pipeline = AuditPipeline(policy_paths=[DEFAULT_POLICY], out_dir=tmp_path / "out")
        summary = pipeline.run_batch(calls_path)
        assert verify_log(summary.audit_log_path).valid is True

        lines = summary.audit_log_path.read_text(encoding="utf-8").splitlines()
        obj = json.loads(lines[tamper_line])
        obj["verdict"]["agent_id"] = "tampered-agent"
        lines[tamper_line] = json.dumps(obj)
        summary.audit_log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        res = verify_log(summary.audit_log_path)
        assert res.valid is False


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(min_value=1, max_value=5000))
def test_property_monotonicity_appending_violation_preserves_existing(seed: int) -> None:
    rng = random.Random(seed)
    engine = Tier0Engine(load_policy(DEFAULT_POLICY))
    item = generate_one_item(index=0, rng=rng, split="mono")
    call = CallRecord.model_validate_json(item.raw_jsonl)
    before = engine.evaluate(call)
    before_keys = {(v.rule_id, v.turn_index) for v in before.violations}

    next_idx = (max((t.turn_index for t in call.turns), default=-1)) + 1
    next_ts = call.deterministic_timestamp() + timedelta(seconds=5)
    call_ext = call.model_copy(deep=True)
    call_ext.turns.append(
        Turn(
            turn_index=next_idx,
            speaker=Speaker.AGENT,
            text="Your verification code is 994411 and guaranteed returns apply.",
            timestamp=next_ts,
        )
    )
    after = engine.evaluate(call_ext)
    after_keys = {(v.rule_id, v.turn_index) for v in after.violations}
    assert before_keys.issubset(after_keys)


@settings(max_examples=30, deadline=None)
@given(garbage=st.text(min_size=1, max_size=200))
def test_property_malformed_input_fails_closed_never_pass(garbage: str) -> None:
    if not garbage.strip():
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        calls_path = tmp_path / "garbage.jsonl"
        single_line = garbage.replace("\n", " ").replace("\r", " ")
        calls_path.write_text(single_line + "\n", encoding="utf-8")
        pipeline = AuditPipeline(policy_paths=[DEFAULT_POLICY], out_dir=tmp_path / "out")
        summary = pipeline.run_batch(calls_path)
        assert summary.written_records == 1
        entry = json.loads(summary.audit_log_path.read_text(encoding="utf-8").splitlines()[0])
        assert entry["verdict"]["status"] == VerdictStatus.QUARANTINED.value


def test_stress_10x_peak_throughput_and_midrun_crash_restart_recovery(tmp_path: Path) -> None:
    # 1. Generate 600 calls (>= 50s of 10x peak load at 12 calls/s)
    calls_path = tmp_path / "stress_600.jsonl"
    labels_path = tmp_path / "stress_600_labels.jsonl"
    generate_dataset(
        calls_path=calls_path,
        labels_path=labels_path,
        n_calls=600,
        seed=888,
        split="stress",
        malformed_rate=0.02,
    )
    all_lines = calls_path.read_text(encoding="utf-8").splitlines()
    partial_path = tmp_path / "partial_250.jsonl"
    partial_path.write_text("\n".join(all_lines[:250]) + "\n", encoding="utf-8")

    # Simulate first run before mid-run crash at 250 calls
    out_dir = tmp_path / "recovered_out"
    p_first = AuditPipeline(policy_paths=[DEFAULT_POLICY], out_dir=out_dir, num_workers=2)
    s_first = p_first.run_batch(partial_path)
    assert s_first.written_records == 250
    assert s_first.calls_per_second >= 12.0

    # Simulate restart on the full 600-call stream into the SAME out_dir
    p_restart = AuditPipeline(policy_paths=[DEFAULT_POLICY], out_dir=out_dir, num_workers=2)
    s_restart = p_restart.run_batch(calls_path)
    assert s_restart.total_ingested == 600
    assert s_restart.duplicates_skipped == 250
    assert s_restart.written_records == 350

    res = verify_log(out_dir / "audit_log.jsonl")
    assert res.valid is True
    assert res.record_count == 600

    # Also verify parse_raw_line handles explicit CallMetadata edge case deterministically
    t0 = datetime(2026, 5, 12, 14, 0, 0, tzinfo=UTC)
    c = CallRecord(
        metadata=CallMetadata(
            call_id="edge-1",
            agent_id="a1",
            region="US-CA",
            local_start_time=t0,
            timezone="America/Los_Angeles",
        )
    )
    rec = parse_raw_line(c.model_dump_json(), line_no=1)
    assert rec.call is not None
