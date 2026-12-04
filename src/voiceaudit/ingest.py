"""Streaming JSONL call ingestion with deterministic fail-closed error capture."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from voiceaudit.models import CallRecord

FALLBACK_AUDIT_TS: datetime = datetime(1970, 1, 1, 0, 0, 0, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class IngestRecord:
    """Result of parsing a single JSONL call event line."""

    line_no: int
    call_id: str
    agent_id: str
    call: CallRecord | None
    parse_error: str | None


def _fallback_call_id(raw_line: str, line_no: int) -> str:
    digest = hashlib.sha256(raw_line.encode("utf-8", errors="replace")).hexdigest()[:12]
    return f"malformed-line-{line_no}-{digest}"


def parse_raw_line(raw_line: str, *, line_no: int = 1) -> IngestRecord:
    """Parse one JSONL line into a CallRecord or a fail-closed parse-error stub."""
    stripped = raw_line.strip()
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return IngestRecord(
            line_no=line_no,
            call_id=_fallback_call_id(stripped, line_no),
            agent_id="unknown",
            call=None,
            parse_error=f"Malformed JSON at line {line_no}: {exc}",
        )

    if not isinstance(obj, dict):
        return IngestRecord(
            line_no=line_no,
            call_id=_fallback_call_id(stripped, line_no),
            agent_id="unknown",
            call=None,
            parse_error=f"Expected JSON object at line {line_no}, got {type(obj).__name__}",
        )

    meta = obj.get("metadata")
    raw_call_id = (
        str(meta.get("call_id"))
        if isinstance(meta, dict) and meta.get("call_id")
        else _fallback_call_id(stripped, line_no)
    )
    raw_agent_id = (
        str(meta.get("agent_id"))
        if isinstance(meta, dict) and meta.get("agent_id")
        else "unknown"
    )

    try:
        call = CallRecord.model_validate(obj)
    except Exception as exc:
        return IngestRecord(
            line_no=line_no,
            call_id=raw_call_id,
            agent_id=raw_agent_id,
            call=None,
            parse_error=f"Schema validation error at line {line_no}: {exc}",
        )

    return IngestRecord(
        line_no=line_no,
        call_id=call.metadata.call_id,
        agent_id=call.metadata.agent_id,
        call=call,
        parse_error=None,
    )


def stream_jsonl(path: Path) -> Iterator[IngestRecord]:
    """Stream non-empty JSONL lines from disk in bounded O(1) memory."""
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            if not raw_line.strip():
                continue
            yield parse_raw_line(raw_line, line_no=line_no)
