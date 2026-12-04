"""Prometheus metrics exporter and sliding-window agent kill-switch tracker."""

from __future__ import annotations

from array import array
from collections import defaultdict, deque

import numpy as np

from voiceaudit.models import AuditVerdict, KillSwitchAlert, Severity, VerdictStatus


class SlidingWindowKillSwitch:
    """Track per-agent critical violation rate over a sliding window."""

    def __init__(
        self,
        *,
        window_size: int = 20,
        min_calls: int = 10,
        critical_rate_threshold: float = 0.25,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        if not (0.0 < critical_rate_threshold <= 1.0):
            raise ValueError("critical_rate_threshold must be in (0.0, 1.0]")
        self.window_size = window_size
        self.min_calls = min_calls
        self.critical_rate_threshold = critical_rate_threshold
        self._windows: dict[str, deque[bool]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )
        self._quarantined_agents: dict[str, KillSwitchAlert] = {}

    def record(self, verdict: AuditVerdict) -> KillSwitchAlert | None:
        """Update sliding window for verdict.agent_id and return alert if threshold tripped."""
        if verdict.agent_id == "unknown":
            return None
        is_critical = (
            verdict.status == VerdictStatus.FAIL
            and verdict.highest_severity == Severity.CRITICAL
        )
        win = self._windows[verdict.agent_id]
        win.append(is_critical)
        if len(win) < self.min_calls:
            return None
        crit_count = sum(1 for flag in win if flag)
        rate = crit_count / len(win)
        if rate >= self.critical_rate_threshold:
            alert = KillSwitchAlert(
                agent_id=verdict.agent_id,
                window_calls=len(win),
                critical_calls=crit_count,
                critical_rate=round(rate, 4),
                threshold=self.critical_rate_threshold,
            )
            self._quarantined_agents[verdict.agent_id] = alert
            return alert
        return None

    def active_alerts(self) -> list[KillSwitchAlert]:
        """Return deterministically sorted active agent quarantine recommendations."""
        return [self._quarantined_agents[k] for k in sorted(self._quarantined_agents)]


class MetricsCollector:
    """In-memory bounded-overhead metrics collector with Prometheus text export."""

    def __init__(
        self,
        *,
        kill_switch: SlidingWindowKillSwitch | None = None,
    ) -> None:
        self.kill_switch = kill_switch or SlidingWindowKillSwitch()
        self.calls_by_status: dict[str, int] = defaultdict(int)
        self.violations_by_rule_sev: dict[tuple[str, str], int] = defaultdict(int)
        self.quarantined_total: int = 0
        self.duplicates_skipped_total: int = 0
        self.latencies_sec: array[float] = array("d")

    def observe(self, verdict: AuditVerdict, *, latency_seconds: float) -> KillSwitchAlert | None:
        """Record metrics for one audited call verdict."""
        self.calls_by_status[verdict.status.value] += 1
        if verdict.status == VerdictStatus.QUARANTINED:
            self.quarantined_total += 1
        for v in verdict.violations:
            self.violations_by_rule_sev[(v.rule_id, v.severity.value)] += 1
        self.latencies_sec.append(max(0.0, float(latency_seconds)))
        return self.kill_switch.record(verdict)

    def record_duplicate_skipped(self) -> None:
        """Increment idempotency duplicate-skip counter."""
        self.duplicates_skipped_total += 1

    def latency_quantiles_ms(self) -> dict[str, float]:
        """Compute p50, p95, p99 per-call latency in milliseconds."""
        if not self.latencies_sec:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
        arr = np.frombuffer(self.latencies_sec, dtype=np.float64) * 1000.0
        p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0])
        return {
            "p50_ms": round(float(p50), 4),
            "p95_ms": round(float(p95), 4),
            "p99_ms": round(float(p99), 4),
        }

    def to_prometheus_text(self) -> str:
        """Render collected metrics in deterministic Prometheus plain-text format."""
        lines: list[str] = [
            "# HELP voiceaudit_calls_audited_total Total calls audited by verdict status.",
            "# TYPE voiceaudit_calls_audited_total counter",
        ]
        for status in sorted(self.calls_by_status):
            count = self.calls_by_status[status]
            lines.append(f'voiceaudit_calls_audited_total{{status="{status}"}} {count}')

        lines.extend(
            [
                "# HELP voiceaudit_violations_total Total policy violations detected.",
                "# TYPE voiceaudit_violations_total counter",
            ]
        )
        for rule_id, sev in sorted(self.violations_by_rule_sev):
            cnt = self.violations_by_rule_sev[(rule_id, sev)]
            lines.append(
                f'voiceaudit_violations_total{{rule_id="{rule_id}",severity="{sev}"}} {cnt}'
            )

        lines.extend(
            [
                "# HELP voiceaudit_quarantined_total Fail-closed quarantined calls.",
                "# TYPE voiceaudit_quarantined_total counter",
                f"voiceaudit_quarantined_total {self.quarantined_total}",
                "# HELP voiceaudit_duplicates_skipped_total Duplicate call_id skips.",
                "# TYPE voiceaudit_duplicates_skipped_total counter",
                f"voiceaudit_duplicates_skipped_total {self.duplicates_skipped_total}",
            ]
        )

        q = self.latency_quantiles_ms()
        lines.extend(
            [
                "# HELP voiceaudit_audit_latency_milliseconds Per-call audit latency quantiles.",
                "# TYPE voiceaudit_audit_latency_milliseconds summary",
                f'voiceaudit_audit_latency_milliseconds{{quantile="0.5"}} {q["p50_ms"]}',
                f'voiceaudit_audit_latency_milliseconds{{quantile="0.95"}} {q["p95_ms"]}',
                f'voiceaudit_audit_latency_milliseconds{{quantile="0.99"}} {q["p99_ms"]}',
            ]
        )

        alerts = self.kill_switch.active_alerts()
        lines.extend(
            [
                "# HELP voiceaudit_agent_quarantine_recommended "
                "Agents exceeding critical threshold.",
                "# TYPE voiceaudit_agent_quarantine_recommended gauge",
            ]
        )
        for alert in alerts:
            lines.append(
                f'voiceaudit_agent_quarantine_recommended{{agent_id="{alert.agent_id}"}} 1'
            )

        return "\n".join(lines) + "\n"
