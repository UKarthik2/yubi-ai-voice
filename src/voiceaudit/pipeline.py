"""Sharded multiprocessing audit pipeline with backpressure, idempotency, and watch mode."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import queue
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from voiceaudit.auditlog import AuditLogWriter
from voiceaudit.detectors import Tier1DetectorBundle
from voiceaudit.engine import Tier0Engine
from voiceaudit.ingest import FALLBACK_AUDIT_TS, IngestRecord, parse_raw_line, stream_jsonl
from voiceaudit.judge import JudgeAdapter, MockJudge
from voiceaudit.metrics import MetricsCollector, SlidingWindowKillSwitch
from voiceaudit.models import AuditVerdict, VerdictStatus, Violation
from voiceaudit.policy import PolicyPack, load_policies


def shard_for_call_id(call_id: str, num_workers: int) -> int:
    """Deterministically map a call_id to a worker shard index via SHA-256."""
    if num_workers <= 1:
        return 0
    digest = hashlib.sha256(call_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % num_workers


class CallAuditor:
    """Single-call evaluator combining Tier-0, optional Tier-1, and optional Tier-2 judge."""

    def __init__(
        self,
        *,
        policy_pack: PolicyPack,
        tier1_bundle: Tier1DetectorBundle | None = None,
        judge: JudgeAdapter | None = None,
    ) -> None:
        self.policy_pack = policy_pack
        self.tier0 = Tier0Engine(policy_pack)
        self.tier1_bundle = tier1_bundle
        self.judge = judge

    def audit_record(self, record: IngestRecord) -> AuditVerdict:
        """Audit one IngestRecord deterministically, failing closed on any error."""
        if record.call is None or record.parse_error is not None:
            return AuditVerdict.quarantined(
                call_id=record.call_id,
                agent_id=record.agent_id,
                reason=record.parse_error or "Unparseable call record",
                policy_version=self.policy_pack.version,
                audited_at=FALLBACK_AUDIT_TS,
            )

        call = record.call
        audited_at = call.deterministic_timestamp()
        try:
            verdict = self.tier0.evaluate(call)
            if verdict.status == VerdictStatus.QUARANTINED:
                return verdict

            all_violations: list[Violation] = list(verdict.violations)
            if self.tier1_bundle is not None:
                tier1_rules = self.policy_pack.active_rules(
                    region=call.metadata.region,
                    tier=1,
                )
                all_violations.extend(
                    self.tier1_bundle.evaluate_call(
                        call=call,
                        rules=tier1_rules,
                        judge=self.judge,
                    )
                )

            return AuditVerdict.from_violations(
                call_id=call.metadata.call_id,
                agent_id=call.metadata.agent_id,
                violations=all_violations,
                policy_version=self.policy_pack.version,
                audited_at=audited_at,
            )
        except Exception as exc:
            return AuditVerdict.quarantined(
                call_id=call.metadata.call_id,
                agent_id=call.metadata.agent_id,
                reason=f"Unhandled auditor error {type(exc).__name__}: {exc}",
                policy_version=self.policy_pack.version,
                audited_at=audited_at,
            )


def _worker_loop(
    in_queue: Any,
    out_queue: Any,
    policy_paths: list[str],
    tier1_model_path: str | None,
    enable_judge: bool,
) -> None:
    """Worker process loop reading bounded shard items and returning JSON verdicts."""
    pack = load_policies([Path(p) for p in policy_paths])
    bundle = Tier1DetectorBundle.load(Path(tier1_model_path)) if tier1_model_path else None
    judge: JudgeAdapter | None = MockJudge() if enable_judge else None
    auditor = CallAuditor(policy_pack=pack, tier1_bundle=bundle, judge=judge)

    while True:
        item = in_queue.get()
        if item is None:
            break
        seq_idx, record = item
        t0 = time.perf_counter()
        try:
            verdict = auditor.audit_record(record)
        except Exception as exc:
            verdict = AuditVerdict.quarantined(
                call_id=record.call_id,
                agent_id=record.agent_id,
                reason=f"Worker exception {type(exc).__name__}: {exc}",
                policy_version=pack.version,
                audited_at=FALLBACK_AUDIT_TS,
            )
        dt = time.perf_counter() - t0
        out_queue.put((seq_idx, verdict.model_dump_json(), dt))


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    """Summary returned by batch or watch pipeline execution."""

    total_ingested: int
    written_records: int
    duplicates_skipped: int
    elapsed_seconds: float
    calls_per_second: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    audit_log_path: Path
    report_path: Path
    metrics_path: Path
    alerts_path: Path


class AuditPipeline:
    """Streaming, idempotent, sharded audit pipeline with fail-closed log persistence."""

    def __init__(
        self,
        *,
        policy_paths: Sequence[Path],
        out_dir: Path,
        tier1_model_path: Path | None = None,
        enable_judge: bool = False,
        num_workers: int = 1,
        queue_size: int = 256,
        kill_switch_window: int = 20,
        kill_switch_min_calls: int = 10,
        kill_switch_threshold: float = 0.25,
    ) -> None:
        self.policy_paths = [Path(p) for p in policy_paths]
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tier1_model_path = Path(tier1_model_path) if tier1_model_path else None
        self.enable_judge = enable_judge
        self.num_workers = max(1, num_workers)
        self.queue_size = max(16, queue_size)

        self.audit_log_path = self.out_dir / "audit_log.jsonl"
        self.report_path = self.out_dir / "violations_report.json"
        self.metrics_path = self.out_dir / "metrics.prom"
        self.alerts_path = self.out_dir / "kill_switch_alerts.json"

        self.writer = AuditLogWriter(self.audit_log_path)
        self._watch_offsets: dict[Path, int] = {}
        self._watch_line_counts: dict[Path, int] = {}
        self.metrics = MetricsCollector(
            kill_switch=SlidingWindowKillSwitch(
                window_size=kill_switch_window,
                min_calls=kill_switch_min_calls,
                critical_rate_threshold=kill_switch_threshold,
            )
        )

    def _commit_verdict(self, verdict: AuditVerdict, latency_s: float) -> bool:
        entry = self.writer.append(verdict)
        if entry is None:
            self.metrics.record_duplicate_skipped()
            return False
        self.metrics.observe(verdict, latency_seconds=latency_s)
        return True

    def _flush_artifacts(self) -> None:
        self.metrics_path.write_text(self.metrics.to_prometheus_text(), encoding="utf-8")
        alerts = [a.model_dump(mode="json") for a in self.metrics.kill_switch.active_alerts()]
        self.alerts_path.write_text(json.dumps(alerts, indent=2) + "\n", encoding="utf-8")
        report = {
            "calls_by_status": dict(sorted(self.metrics.calls_by_status.items())),
            "quarantined_total": self.metrics.quarantined_total,
            "duplicates_skipped_total": self.metrics.duplicates_skipped_total,
            "violations": [
                {"rule_id": rule_id, "severity": sev, "count": cnt}
                for (rule_id, sev), cnt in sorted(self.metrics.violations_by_rule_sev.items())
            ],
            "latency_ms": self.metrics.latency_quantiles_ms(),
            "kill_switch_alerts": alerts,
        }
        self.report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def process_records(self, records: Iterable[IngestRecord]) -> PipelineSummary:
        """Process a stream of IngestRecords via 1 inline worker or N sharded processes."""
        t_start = time.perf_counter()
        total_ingested = 0
        written_records = 0

        if self.num_workers == 1:
            pack = load_policies(self.policy_paths)
            bundle = (
                Tier1DetectorBundle.load(self.tier1_model_path)
                if self.tier1_model_path
                else None
            )
            judge: JudgeAdapter | None = MockJudge() if self.enable_judge else None
            auditor = CallAuditor(policy_pack=pack, tier1_bundle=bundle, judge=judge)

            for record in records:
                total_ingested += 1
                t0 = time.perf_counter()
                verdict = auditor.audit_record(record)
                dt = time.perf_counter() - t0
                if self._commit_verdict(verdict, dt):
                    written_records += 1
        else:
            written_records, total_ingested = self._run_multiprocess(records)

        elapsed = max(1e-9, time.perf_counter() - t_start)
        self._flush_artifacts()
        quantiles = self.metrics.latency_quantiles_ms()
        return PipelineSummary(
            total_ingested=total_ingested,
            written_records=written_records,
            duplicates_skipped=self.metrics.duplicates_skipped_total,
            elapsed_seconds=round(elapsed, 4),
            calls_per_second=round(total_ingested / elapsed, 2),
            p50_ms=quantiles["p50_ms"],
            p95_ms=quantiles["p95_ms"],
            p99_ms=quantiles["p99_ms"],
            audit_log_path=self.audit_log_path,
            report_path=self.report_path,
            metrics_path=self.metrics_path,
            alerts_path=self.alerts_path,
        )

    def _run_multiprocess(self, records: Iterable[IngestRecord]) -> tuple[int, int]:
        """Run sharded worker processes with bounded queues and deterministic sequence merge."""
        ctx = mp.get_context("spawn")
        in_queues = [ctx.Queue(maxsize=self.queue_size) for _ in range(self.num_workers)]
        out_queue: Any = ctx.Queue(maxsize=self.queue_size * self.num_workers)
        policy_strs = [str(p) for p in self.policy_paths]
        tier1_str = str(self.tier1_model_path) if self.tier1_model_path else None

        workers = [
            ctx.Process(
                target=_worker_loop,
                args=(in_queues[idx], out_queue, policy_strs, tier1_str, self.enable_judge),
                daemon=True,
            )
            for idx in range(self.num_workers)
        ]
        for proc in workers:
            proc.start()

        total_ingested = 0
        written_records = 0
        pending: dict[int, tuple[AuditVerdict, float]] = {}
        next_emit_seq = 0
        lock = threading.Lock()
        collector_errors: list[BaseException] = []

        def _drain_pending_locked() -> None:
            nonlocal next_emit_seq, written_records
            while next_emit_seq in pending:
                verdict, dt = pending.pop(next_emit_seq)
                if self._commit_verdict(verdict, dt):
                    written_records += 1
                next_emit_seq += 1

        def _collector() -> None:
            try:
                while True:
                    msg = out_queue.get()
                    if msg is None:
                        break
                    seq_idx, verdict_json, dt = msg
                    verdict = AuditVerdict.model_validate_json(verdict_json)
                    with lock:
                        pending[seq_idx] = (verdict, dt)
                        _drain_pending_locked()
            except BaseException as exc:  # pragma: no cover - defensive collector guard
                collector_errors.append(exc)

        collector_thread = threading.Thread(target=_collector, daemon=True)
        collector_thread.start()

        try:
            for seq_idx, record in enumerate(records):
                shard = shard_for_call_id(record.call_id, self.num_workers)
                # Bounded put applies backpressure if a worker shard falls behind.
                while True:
                    try:
                        in_queues[shard].put((seq_idx, record), timeout=0.05)
                        break
                    except queue.Full as exc:
                        if collector_errors:
                            raise collector_errors[0] from exc
                total_ingested += 1
        finally:
            for q in in_queues:
                q.put(None)
            for proc in workers:
                proc.join()
            out_queue.put(None)
            collector_thread.join()

        if collector_errors:
            raise collector_errors[0]

        with lock:
            _drain_pending_locked()
        return written_records, total_ingested

    def run_batch(self, input_path: Path) -> PipelineSummary:
        """Audit all calls from a JSONL file in streaming bounded-memory mode."""
        return self.process_records(stream_jsonl(input_path))

    def watch(
        self,
        watch_path: Path,
        *,
        poll_interval_s: float = 0.25,
        max_polls: int | None = None,
    ) -> int:
        """Continuously tail a JSONL file or directory of JSONL files as new calls arrive."""
        polls = 0
        total_processed = 0

        pack = load_policies(self.policy_paths)
        bundle = (
            Tier1DetectorBundle.load(self.tier1_model_path) if self.tier1_model_path else None
        )
        judge: JudgeAdapter | None = MockJudge() if self.enable_judge else None
        auditor = CallAuditor(policy_pack=pack, tier1_bundle=bundle, judge=judge)

        while max_polls is None or polls < max_polls:
            targets = (
                [watch_path]
                if watch_path.is_file()
                else sorted(watch_path.glob("*.jsonl"))
                if watch_path.is_dir()
                else []
            )
            batch_changed = False
            for file_path in targets:
                pos = self._watch_offsets.get(file_path, 0)
                size = file_path.stat().st_size
                if size <= pos:
                    continue
                with file_path.open("r", encoding="utf-8") as fh:
                    fh.seek(pos)
                    while True:
                        raw_line = fh.readline()
                        if not raw_line:
                            break
                        if not raw_line.endswith("\n"):
                            # Wait for complete newline-terminated JSONL record.
                            fh.seek(pos)
                            break
                        pos = fh.tell()
                        line_no = self._watch_line_counts.get(file_path, 0) + 1
                        self._watch_line_counts[file_path] = line_no
                        if not raw_line.strip():
                            continue
                        record = parse_raw_line(raw_line, line_no=line_no)
                        t0 = time.perf_counter()
                        verdict = auditor.audit_record(record)
                        dt = time.perf_counter() - t0
                        if self._commit_verdict(verdict, dt):
                            total_processed += 1
                        batch_changed = True
                self._watch_offsets[file_path] = pos

            if batch_changed:
                self._flush_artifacts()
            polls += 1
            if max_polls is None or polls < max_polls:
                time.sleep(poll_interval_s)

        return total_processed
