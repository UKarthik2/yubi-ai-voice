"""Tamper-evident append-only hash-chained JSONL audit log and verifier."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voiceaudit.models import AuditLogEntry, AuditVerdict

GENESIS_HASH: str = "0" * 64


def canonical_json(data: Any) -> str:
    """Serialize Python structures to canonical deterministic JSON."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_record_hash(
    *,
    seq: int,
    prev_hash: str,
    idempotency_key: str,
    verdict_payload: dict[str, Any],
) -> str:
    """Compute SHA-256 hash chaining seq, prev_hash, idempotency_key, and verdict."""
    envelope = {
        "seq": seq,
        "prev_hash": prev_hash,
        "idempotency_key": idempotency_key,
        "verdict": verdict_payload,
    }
    encoded = canonical_json(envelope).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(slots=True)
class VerificationResult:
    """Outcome of verifying an append-only hash-chained audit log."""

    valid: bool
    record_count: int
    head_hash: str
    errors: list[str] = field(default_factory=list)


class AuditLogWriter:
    """Append-only, idempotent, hash-chained JSONL writer."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._next_seq: int = 0
        self._head_hash: str = GENESIS_HASH
        self._seen_keys: set[str] = set()
        self._seen_calls: set[str] = set()

        if self.path.exists() and self.path.stat().st_size > 0:
            self._resume_from_existing()

    def _resume_from_existing(self) -> None:
        verification = verify_log(self.path)
        if not verification.valid:
            joined = "; ".join(verification.errors[:5])
            raise ValueError(f"Cannot append to corrupted audit log {self.path}: {joined}")
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                entry = AuditLogEntry.model_validate_json(stripped)
                self._seen_keys.add(entry.idempotency_key)
                self._seen_calls.add(entry.verdict.call_id)
                self._next_seq = entry.seq + 1
                self._head_hash = entry.record_hash

    @property
    def next_seq(self) -> int:
        """Return next sequence number to be written."""
        return self._next_seq

    @property
    def head_hash(self) -> str:
        """Return current head hash of the chain."""
        return self._head_hash

    def has_call(self, call_id: str) -> bool:
        """Return True if call_id has already been recorded."""
        return call_id in self._seen_calls

    def append(
        self,
        verdict: AuditVerdict,
        *,
        idempotency_key: str | None = None,
    ) -> AuditLogEntry | None:
        """Append a verdict if neither call_id nor idempotency_key was already recorded."""
        key = idempotency_key or f"{verdict.call_id}:{verdict.policy_version}"
        if key in self._seen_keys or verdict.call_id in self._seen_calls:
            return None

        verdict_payload = verdict.model_dump(mode="json")
        record_hash = compute_record_hash(
            seq=self._next_seq,
            prev_hash=self._head_hash,
            idempotency_key=key,
            verdict_payload=verdict_payload,
        )
        entry = AuditLogEntry(
            seq=self._next_seq,
            prev_hash=self._head_hash,
            record_hash=record_hash,
            idempotency_key=key,
            verdict=verdict,
        )
        serialized = canonical_json(entry.model_dump(mode="json"))
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(serialized + "\n")
            fh.flush()

        self._seen_keys.add(key)
        self._seen_calls.add(verdict.call_id)
        self._next_seq += 1
        self._head_hash = record_hash
        return entry


def verify_log(path: Path) -> VerificationResult:
    """Verify hash-chain continuity, record hashes, sequence numbers, and uniqueness."""
    if not path.exists():
        return VerificationResult(
            valid=False,
            record_count=0,
            head_hash=GENESIS_HASH,
            errors=[f"Audit log file not found: {path}"],
        )

    errors: list[str] = []
    expected_seq = 0
    expected_prev_hash = GENESIS_HASH
    seen_calls: set[str] = set()
    seen_keys: set[str] = set()
    record_count = 0

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                errors.append(f"Line {line_no}: unexpected blank line in append-only log")
                continue
            try:
                raw_obj = json.loads(stripped)
                entry = AuditLogEntry.model_validate(raw_obj)
            except Exception as exc:
                errors.append(f"Line {line_no}: malformed JSON/schema ({exc})")
                continue

            if entry.seq != expected_seq:
                errors.append(
                    f"Line {line_no}: expected seq={expected_seq}, got seq={entry.seq}"
                )
            if entry.prev_hash != expected_prev_hash:
                errors.append(
                    f"Line {line_no}: prev_hash mismatch "
                    f"(expected {expected_prev_hash[:12]}..., got {entry.prev_hash[:12]}...)"
                )

            verdict_payload = entry.verdict.model_dump(mode="json")
            recomputed = compute_record_hash(
                seq=entry.seq,
                prev_hash=entry.prev_hash,
                idempotency_key=entry.idempotency_key,
                verdict_payload=verdict_payload,
            )
            if entry.record_hash != recomputed:
                errors.append(
                    f"Line {line_no}: record_hash tampered or corrupted "
                    f"(expected {recomputed[:12]}..., got {entry.record_hash[:12]}...)"
                )

            if entry.verdict.call_id in seen_calls:
                errors.append(f"Line {line_no}: duplicate call_id {entry.verdict.call_id!r}")
            if entry.idempotency_key in seen_keys:
                errors.append(
                    f"Line {line_no}: duplicate idempotency_key {entry.idempotency_key!r}"
                )

            seen_calls.add(entry.verdict.call_id)
            seen_keys.add(entry.idempotency_key)
            expected_seq = entry.seq + 1
            expected_prev_hash = entry.record_hash
            record_count += 1

    return VerificationResult(
        valid=len(errors) == 0,
        record_count=record_count,
        head_hash=expected_prev_hash,
        errors=errors,
    )
