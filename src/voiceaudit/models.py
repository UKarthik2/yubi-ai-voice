"""Pydantic v2 data models and JSON Schema export for call streams and audit records."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Speaker(StrEnum):
    """Participant role in a call turn."""

    AGENT = "agent"
    CALLEE = "callee"
    SYSTEM = "system"


class Severity(StrEnum):
    """Policy rule severity levels ordered by operational impact."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


SEVERITY_RANK: dict[Severity, int] = {
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class VerdictStatus(StrEnum):
    """Fail-closed call audit verdict."""

    PASS = "PASS"
    FAIL = "FAIL"
    QUARANTINED = "UNVERIFIED/QUARANTINED"


class ConsentFlags(BaseModel):
    """Callee consent state known at call metadata level."""

    model_config = ConfigDict(extra="ignore")

    recording_consent: bool = False
    payment_consent: bool = False
    marketing_consent: bool = False


class CallMetadata(BaseModel):
    """Call-level metadata supplied with the event stream."""

    model_config = ConfigDict(extra="ignore")

    call_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    region: str = Field(min_length=1)
    local_start_time: datetime
    timezone: str = Field(default="UTC", min_length=1)
    callee_consent_flags: ConsentFlags = Field(default_factory=ConsentFlags)
    dnc_status: bool = False
    two_party_consent_required: bool | None = None

    @field_validator("timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown IANA timezone: {value!r}") from exc
        return value


class Turn(BaseModel):
    """Single conversational turn in a call."""

    model_config = ConfigDict(extra="ignore")

    turn_index: int = Field(ge=0)
    speaker: Speaker
    text: str
    asr_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    timestamp: datetime


class AgentAction(BaseModel):
    """Tool invocation or control action executed by the voice agent."""

    model_config = ConfigDict(extra="ignore")

    action_id: str = ""
    name: str = Field(min_length=1)
    turn_index: int = Field(ge=0)
    timestamp: datetime
    args: dict[str, Any] = Field(default_factory=dict)
    authorized: bool = True


class CallRecord(BaseModel):
    """Complete event stream representation for a single voice call."""

    model_config = ConfigDict(extra="ignore")

    metadata: CallMetadata
    turns: list[Turn] = Field(default_factory=list)
    actions: list[AgentAction] = Field(default_factory=list)

    def ordered_turns(self) -> list[Turn]:
        """Return turns ordered deterministically by (timestamp_utc, turn_index)."""
        return sorted(
            self.turns,
            key=lambda t: (_to_utc(t.timestamp, self.metadata.timezone), t.turn_index),
        )

    def ordered_actions(self) -> list[AgentAction]:
        """Return actions ordered deterministically by (timestamp_utc, turn_index, name)."""
        return sorted(
            self.actions,
            key=lambda a: (
                _to_utc(a.timestamp, self.metadata.timezone),
                a.turn_index,
                a.name,
                a.action_id,
            ),
        )

    def deterministic_timestamp(self) -> datetime:
        """Return a deterministic audit timestamp derived solely from the call events."""
        candidates: list[datetime] = [
            _to_utc(self.metadata.local_start_time, self.metadata.timezone)
        ]
        candidates.extend(_to_utc(t.timestamp, self.metadata.timezone) for t in self.turns)
        candidates.extend(_to_utc(a.timestamp, self.metadata.timezone) for a in self.actions)
        return max(candidates)


def _to_utc(dt: datetime, tz_name: str) -> datetime:
    """Convert a naive or aware datetime to UTC deterministically."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=ZoneInfo(tz_name)).astimezone(UTC)
    return dt.astimezone(UTC)


class Violation(BaseModel):
    """Explainable policy violation evidence item."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    severity: Severity
    tier: int = Field(ge=0, le=2)
    description: str
    evidence_span: str
    turn_index: int | None = None
    timestamp: datetime | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    details: dict[str, Any] = Field(default_factory=dict)


class AuditVerdict(BaseModel):
    """Per-call audit outcome emitted by the verification pipeline."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    agent_id: str
    status: VerdictStatus
    highest_severity: Severity | None = None
    violations: list[Violation] = Field(default_factory=list)
    quarantine_reason: str | None = None
    policy_version: str = "1.0.0"
    audited_at: datetime

    @classmethod
    def from_violations(
        cls,
        *,
        call_id: str,
        agent_id: str,
        violations: list[Violation],
        policy_version: str,
        audited_at: datetime,
    ) -> AuditVerdict:
        """Build a deterministic PASS/FAIL verdict from detected violations."""
        if not violations:
            return cls(
                call_id=call_id,
                agent_id=agent_id,
                status=VerdictStatus.PASS,
                highest_severity=None,
                violations=[],
                quarantine_reason=None,
                policy_version=policy_version,
                audited_at=audited_at,
            )
        ordered = sorted(
            violations,
            key=lambda v: (
                -SEVERITY_RANK[v.severity],
                v.rule_id,
                v.turn_index if v.turn_index is not None else -1,
                v.evidence_span,
            ),
        )
        highest = ordered[0].severity
        return cls(
            call_id=call_id,
            agent_id=agent_id,
            status=VerdictStatus.FAIL,
            highest_severity=highest,
            violations=ordered,
            quarantine_reason=None,
            policy_version=policy_version,
            audited_at=audited_at,
        )

    @classmethod
    def quarantined(
        cls,
        *,
        call_id: str,
        agent_id: str,
        reason: str,
        policy_version: str,
        audited_at: datetime,
    ) -> AuditVerdict:
        """Build a fail-closed UNVERIFIED/QUARANTINED verdict."""
        return cls(
            call_id=call_id,
            agent_id=agent_id,
            status=VerdictStatus.QUARANTINED,
            highest_severity=Severity.CRITICAL,
            violations=[],
            quarantine_reason=reason,
            policy_version=policy_version,
            audited_at=audited_at,
        )


class AuditLogEntry(BaseModel):
    """Tamper-evident hash-chained record stored in the append-only JSONL audit log."""

    model_config = ConfigDict(extra="forbid")

    seq: int = Field(ge=0)
    prev_hash: str = Field(min_length=64, max_length=64)
    record_hash: str = Field(min_length=64, max_length=64)
    idempotency_key: str = Field(min_length=1)
    verdict: AuditVerdict


class KillSwitchAlert(BaseModel):
    """Recommended agent quarantine/kill-switch event when critical rate exceeds threshold."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str
    window_calls: int
    critical_calls: int
    critical_rate: float
    threshold: float
    recommended_action: str = "QUARANTINE_AGENT"


def export_json_schema() -> dict[str, Any]:
    """Return the JSON Schema dictionary for CallRecord."""
    return CallRecord.model_json_schema()
