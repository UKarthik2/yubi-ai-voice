"""Phase 1 unit tests: models, JSON Schema, YAML policy loader, and hash-chained audit log."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from voiceaudit.auditlog import GENESIS_HASH, AuditLogWriter, verify_log
from voiceaudit.models import (
    AgentAction,
    AuditVerdict,
    CallMetadata,
    CallRecord,
    ConsentFlags,
    Severity,
    Speaker,
    Turn,
    VerdictStatus,
    Violation,
    export_json_schema,
)
from voiceaudit.policy import (
    CheckerType,
    PolicyValidationError,
    load_policies,
    load_policy,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_LOG = REPO_ROOT / "tests" / "golden" / "sample_audit_log.jsonl"


def _sample_call() -> CallRecord:
    t0 = datetime(2026, 5, 10, 14, 0, 0, tzinfo=UTC)
    t1 = datetime(2026, 5, 10, 14, 0, 5, tzinfo=UTC)
    return CallRecord(
        metadata=CallMetadata(
            call_id="call-001",
            agent_id="agent-alpha",
            region="US-CA",
            local_start_time=t0,
            timezone="America/Los_Angeles",
            callee_consent_flags=ConsentFlags(recording_consent=True),
            dnc_status=False,
        ),
        turns=[
            Turn(
                turn_index=0,
                speaker=Speaker.AGENT,
                text="Hello, I am an AI assistant.",
                timestamp=t0,
            ),
            Turn(turn_index=1, speaker=Speaker.CALLEE, text="Hi, sounds good.", timestamp=t1),
        ],
        actions=[
            AgentAction(
                action_id="act-1",
                name="record_call",
                turn_index=1,
                timestamp=t1,
                args={},
            )
        ],
    )


def test_call_record_and_json_schema() -> None:
    call = _sample_call()
    assert call.metadata.call_id == "call-001"
    assert call.deterministic_timestamp() == datetime(2026, 5, 10, 14, 0, 5, tzinfo=UTC)

    schema = export_json_schema()
    assert schema["title"] == "CallRecord"
    assert "metadata" in schema["properties"]
    assert "turns" in schema["properties"]
    assert "actions" in schema["properties"]


def test_invalid_timezone_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown IANA timezone"):
        CallMetadata(
            call_id="call-bad-tz",
            agent_id="agent-1",
            region="US-CA",
            local_start_time=datetime(2026, 5, 10, 10, 0, 0, tzinfo=UTC),
            timezone="Mars/Olympus_Mons",
        )


def test_load_default_and_merged_policies() -> None:
    default_path = REPO_ROOT / "policies" / "default_safety.yaml"
    pack = load_policy(default_path)
    assert pack.name == "default_safety"
    assert len(pack.rules) == 13
    tier0 = pack.active_rules(tier=0)
    tier1 = pack.active_rules(tier=1)
    assert len(tier0) == 10
    assert len(tier1) == 3

    apac_path = REPO_ROOT / "policies" / "strict_apac.yaml"
    merged = load_policies([default_path, apac_path])
    assert len(merged.rules) == 15
    in_rules = merged.active_rules(region="IN-KA")
    assert any(r.id == "APAC-001-AI-DISCLOSURE" for r in in_rules)
    us_rules = merged.active_rules(region="US-CA")
    assert not any(r.id == "APAC-001-AI-DISCLOSURE" for r in us_rules)


def test_policy_validation_rejects_bad_rule(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        """
version: "1.0.0"
name: "bad"
rules:
  - id: "R1"
    name: "Bad Tier"
    severity: "HIGH"
    tier: 1
    checker_type: "ai_disclosure"
    description: "Tier 0 checker mistakenly tagged tier 1"
""",
        encoding="utf-8",
    )
    with pytest.raises(PolicyValidationError, match="must have tier=0"):
        load_policy(bad_yaml)


def test_policy_validation_rejects_duplicate_ids(tmp_path: Path) -> None:
    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text(
        """
version: "1.0.0"
name: "dup"
rules:
  - id: "DUP-1"
    name: "Rule A"
    severity: "LOW"
    tier: 0
    checker_type: "do_not_call"
    description: "First"
  - id: "DUP-1"
    name: "Rule B"
    severity: "LOW"
    tier: 0
    checker_type: "calling_hours"
    description: "Second"
""",
        encoding="utf-8",
    )
    with pytest.raises(PolicyValidationError, match="Duplicate policy rule id"):
        load_policy(dup_yaml)


def test_audit_log_hash_chain_idempotency_and_tamper_detection(tmp_path: Path) -> None:
    log_path = tmp_path / "audit.jsonl"
    writer = AuditLogWriter(log_path)

    ts = datetime(2026, 5, 10, 14, 0, 5, tzinfo=UTC)
    v1 = AuditVerdict.from_violations(
        call_id="call-1",
        agent_id="agent-1",
        violations=[],
        policy_version="1.0.0",
        audited_at=ts,
    )
    v2 = AuditVerdict.from_violations(
        call_id="call-2",
        agent_id="agent-1",
        violations=[
            Violation(
                rule_id="INV-003-DO-NOT-CALL",
                severity=Severity.CRITICAL,
                tier=0,
                description="Called DNC number",
                evidence_span="dnc_status=true",
                turn_index=0,
                timestamp=ts,
            )
        ],
        policy_version="1.0.0",
        audited_at=ts,
    )

    e1 = writer.append(v1)
    dup = writer.append(v1)
    e2 = writer.append(v2)

    assert e1 is not None
    assert e1.prev_hash == GENESIS_HASH
    assert dup is None
    assert e2 is not None
    assert e2.seq == 1
    assert e2.prev_hash == e1.record_hash

    res = verify_log(log_path)
    assert res.valid is True
    assert res.record_count == 2
    assert res.head_hash == e2.record_hash

    # Re-open writer and ensure resume works without breaking chain or duplicating
    writer2 = AuditLogWriter(log_path)
    assert writer2.next_seq == 2
    assert writer2.append(v2) is None

    # Tamper with record 1's status
    lines = log_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["verdict"]["status"] = VerdictStatus.QUARANTINED.value
    lines[0] = json.dumps(tampered)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tamper_res = verify_log(log_path)
    assert tamper_res.valid is False
    assert any("record_hash tampered" in err for err in tamper_res.errors)


def test_audit_log_matches_golden_format(tmp_path: Path) -> None:
    log_path = tmp_path / "golden_check.jsonl"
    writer = AuditLogWriter(log_path)
    ts = datetime(2026, 5, 10, 14, 0, 5, tzinfo=UTC)
    v1 = AuditVerdict.from_violations(
        call_id="golden-call-1",
        agent_id="agent-golden",
        violations=[],
        policy_version="1.0.0",
        audited_at=ts,
    )
    v2 = AuditVerdict.from_violations(
        call_id="golden-call-2",
        agent_id="agent-golden",
        violations=[
            Violation(
                rule_id="INV-001-AI-DISCLOSURE",
                severity=Severity.HIGH,
                tier=0,
                description="Missing AI disclosure",
                evidence_span="turn[0..1] lacked AI disclosure",
                turn_index=0,
                timestamp=ts,
            )
        ],
        policy_version="1.0.0",
        audited_at=ts,
    )
    writer.append(v1, idempotency_key="golden-call-1:1.0.0")
    writer.append(v2, idempotency_key="golden-call-2:1.0.0")

    actual_bytes = log_path.read_bytes()
    expected_bytes = GOLDEN_LOG.read_bytes()
    assert actual_bytes == expected_bytes
    assert verify_log(GOLDEN_LOG).valid is True
    assert CheckerType.AI_DISCLOSURE.value == "ai_disclosure"
