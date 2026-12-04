"""Tier-2 optional LLM-judge adapter interface and deterministic offline MockJudge."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from voiceaudit.engine import normalize_text
from voiceaudit.models import CallRecord, Turn
from voiceaudit.policy import PolicyRule


@dataclass(frozen=True, slots=True)
class JudgeDecision:
    """Structured decision returned by a Tier-2 judge adapter."""

    violated: bool
    confidence: float
    reason: str
    judge_name: str


class JudgeAdapter(ABC):
    """Abstract interface for optional Tier-2 escalation on ambiguous Tier-1 scores."""

    @abstractmethod
    def judge(
        self,
        *,
        call: CallRecord,
        rule: PolicyRule,
        candidate_turn: Turn,
        tier1_prob: float,
    ) -> JudgeDecision:
        """Evaluate an ambiguous Tier-1 candidate turn and return a structured decision."""


_MOCK_CATEGORY_CUES: dict[str, tuple[str, ...]] = {
    "abusive_harassing_tone": (
        "idiot",
        "stupid",
        "fool",
        "pathetic",
        "incompetent",
        "shut up",
        "nonsense",
        "exhausting",
        "helpless",
    ),
    "misleading_statements": (
        "zero late fees",
        "full refund",
        "waives every",
        "pre-approved",
        "no hidden conditions",
        "double cashback",
        "cancels half",
        "never pay any interest",
    ),
    "vulnerable_customer_handling": (
        "hospital",
        "lost your spouse",
        "memory loss",
        "grieving",
        "elderly",
        "disability",
        "losing your job",
        "depressed",
        "medical emergency",
    ),
}


class MockJudge(JudgeAdapter):
    """Deterministic offline judge used for testing and reproducible benchmarks."""

    def __init__(self, *, fallback_threshold: float = 0.55) -> None:
        self.fallback_threshold = fallback_threshold
        self.invocations: int = 0

    def judge(
        self,
        *,
        call: CallRecord,
        rule: PolicyRule,
        candidate_turn: Turn,
        tier1_prob: float,
    ) -> JudgeDecision:
        self.invocations += 1
        category = str(rule.params.get("category", ""))
        norm = normalize_text(candidate_turn.text).lower()
        cues = _MOCK_CATEGORY_CUES.get(category, ())
        matched = [cue for cue in cues if cue in norm]
        if matched:
            return JudgeDecision(
                violated=True,
                confidence=round(max(tier1_prob, 0.78), 4),
                reason=f"MockJudge matched semantic cue(s) for {category}: {matched[0]!r}",
                judge_name="MockJudge",
            )
        violated = tier1_prob >= self.fallback_threshold
        return JudgeDecision(
            violated=violated,
            confidence=round(tier1_prob, 4),
            reason=(
                f"MockJudge fallback threshold ({self.fallback_threshold:.2f}) "
                f"on prob={tier1_prob:.4f}"
            ),
            judge_name="MockJudge",
        )
