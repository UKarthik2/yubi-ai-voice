"""Tier-1 fast detectors: normalized-text matchers and calibrated TF-IDF + LogReg models."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from voiceaudit.engine import normalize_text
from voiceaudit.judge import JudgeAdapter
from voiceaudit.models import CallRecord, Speaker, Turn, Violation
from voiceaudit.policy import PolicyPack, PolicyRule

DEFAULT_TIER1_CATEGORIES: tuple[str, ...] = (
    "abusive_harassing_tone",
    "misleading_statements",
    "vulnerable_customer_handling",
)


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    """Single bin of a reliability / calibration curve."""

    lower: float
    upper: float
    count: int
    avg_confidence: float
    empirical_accuracy: float


@dataclass(frozen=True, slots=True)
class CategoryMetrics:
    """Held-out evaluation metrics for one Tier-1 soft category."""

    category: str
    rule_id: str
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    ece: float
    calibration_bins: tuple[CalibrationBin, ...]


def compute_ece(
    y_true: list[int] | np.ndarray[Any, Any],
    y_prob: list[float] | np.ndarray[Any, Any],
    *,
    n_bins: int = 10,
) -> tuple[float, list[CalibrationBin]]:
    """Compute Expected Calibration Error (ECE) and equal-width calibration curve bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.size == 0:
        return 0.0, []

    bins: list[CalibrationBin] = []
    ece = 0.0
    total = float(yt.size)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    for idx in range(n_bins):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        if idx == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        count = int(np.sum(mask))
        if count == 0:
            bins.append(
                CalibrationBin(
                    lower=round(lo, 2),
                    upper=round(hi, 2),
                    count=0,
                    avg_confidence=0.0,
                    empirical_accuracy=0.0,
                )
            )
            continue
        avg_conf = float(np.mean(yp[mask]))
        emp_acc = float(np.mean(yt[mask]))
        ece += (count / total) * abs(emp_acc - avg_conf)
        bins.append(
            CalibrationBin(
                lower=round(lo, 2),
                upper=round(hi, 2),
                count=count,
                avg_confidence=round(avg_conf, 4),
                empirical_accuracy=round(emp_acc, 4),
            )
        )
    return round(float(ece), 6), bins


class NormalizedTextMatcher:
    """Fast normalized-text regex/keyword matcher defined optionally in YAML rule params."""

    def __init__(self, patterns: list[str] | None = None) -> None:
        self._compiled = [re.compile(p, re.IGNORECASE) for p in (patterns or [])]

    def match(self, text: str) -> str | None:
        norm = normalize_text(text)
        for pat in self._compiled:
            found = pat.search(norm)
            if found is not None:
                return found.group(0)
        return None


class Tier1DetectorBundle:
    """Seeded TF-IDF + LogisticRegression + Platt-calibrated Tier-1 soft-rule classifiers."""

    def __init__(
        self,
        *,
        vectorizer: TfidfVectorizer | None,
        models: dict[str, Any],
        seed: int,
        calibration_method: str = "sigmoid",
    ) -> None:
        self.vectorizer = vectorizer
        self.models = models
        self.seed = seed
        self.calibration_method = calibration_method

    @classmethod
    def train_from_jsonl(
        cls,
        *,
        calls_path: Path,
        labels_path: Path,
        policy_pack: PolicyPack,
        seed: int = 42,
        calibration_method: str = "sigmoid",
    ) -> Tier1DetectorBundle:
        """Train one calibrated binary classifier per Tier-1 category from JSONL splits."""
        rule_by_cat: dict[str, str] = {}
        for rule in policy_pack.active_rules(tier=1):
            cat = str(rule.params.get("category", ""))
            if cat:
                rule_by_cat[cat] = rule.id

        if not rule_by_cat:
            return cls(vectorizer=None, models={}, seed=seed, calibration_method=calibration_method)

        call_texts: list[str] = []
        call_expected_rules: list[set[str]] = []

        with (
            calls_path.open("r", encoding="utf-8") as cfh,
            labels_path.open("r", encoding="utf-8") as lfh,
        ):
            for raw_call, raw_label in zip(cfh, lfh, strict=True):
                label = json.loads(raw_label)
                if label.get("expected_status") == "UNVERIFIED/QUARANTINED":
                    continue
                try:
                    call = CallRecord.model_validate_json(raw_call)
                except Exception:
                    continue
                agent_text = " ".join(
                    normalize_text(t.text)
                    for t in call.ordered_turns()
                    if t.speaker == Speaker.AGENT
                )
                if not agent_text:
                    continue
                call_texts.append(agent_text)
                call_expected_rules.append(set(label.get("expected_rules", [])))

        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=3000,
            sublinear_tf=True,
        )
        x_train = vectorizer.fit_transform(call_texts)

        models: dict[str, Any] = {}
        for cat, rule_id in sorted(rule_by_cat.items()):
            y = np.array([1 if rule_id in rules else 0 for rules in call_expected_rules], dtype=int)
            base_clf = LogisticRegression(
                random_state=seed,
                max_iter=1000,
                C=2.0,
                class_weight="balanced",
            )
            positives = int(np.sum(y))
            cv_folds = min(3, positives) if positives >= 2 else 2
            calibrated = CalibratedClassifierCV(
                estimator=base_clf,
                method=calibration_method,
                cv=cv_folds,
            )
            calibrated.fit(x_train, y)
            models[cat] = calibrated

        return cls(
            vectorizer=vectorizer,
            models=models,
            seed=seed,
            calibration_method=calibration_method,
        )

    def _vectorize_agent(self, call: CallRecord) -> tuple[list[Turn], Any, Any]:
        """Return agent turns, full-call TF-IDF row, and agent turns text list."""
        agent_turns = [t for t in call.ordered_turns() if t.speaker == Speaker.AGENT]
        if self.vectorizer is None or not agent_turns:
            return agent_turns, None, None
        norm_turns = [normalize_text(t.text) for t in agent_turns]
        full_text = " ".join(norm_turns)
        x_full = self.vectorizer.transform([full_text])
        return agent_turns, x_full, norm_turns

    def score_call(self, call: CallRecord, category: str) -> tuple[float, Turn | None]:
        """Return calibrated probability and most likely agent turn for category."""
        model = self.models.get(category)
        if model is None or self.vectorizer is None:
            return 0.0, None
        agent_turns, x_full, norm_turns = self._vectorize_agent(call)
        if x_full is None or not agent_turns:
            return 0.0, None

        call_prob = float(model.predict_proba(x_full)[0, 1])
        # Attribute to top turn only when score is non-trivial to keep hot path fast.
        if call_prob < 0.20:
            return call_prob, agent_turns[-1]
        x_turns = self.vectorizer.transform(norm_turns)
        turn_probs = model.predict_proba(x_turns)[:, 1]
        best_idx = int(np.argmax(turn_probs))
        return call_prob, agent_turns[best_idx]

    def evaluate_rule(
        self,
        *,
        call: CallRecord,
        rule: PolicyRule,
        judge: JudgeAdapter | None = None,
        _cached_vec: tuple[list[Turn], Any, Any] | None = None,
    ) -> tuple[list[Violation], float]:
        """Evaluate a single Tier-1 rule on a call, escalating ambiguous scores to Tier-2."""
        category = str(rule.params.get("category", ""))
        threshold = float(rule.params.get("threshold", 0.65))
        ambig_low = float(rule.params.get("ambiguity_low", 0.40))
        ambig_high = float(rule.params.get("ambiguity_high", threshold))

        # Optional YAML normalized-text patterns act as a fast deterministic pre-screen.
        yaml_patterns = rule.params.get("patterns")
        if isinstance(yaml_patterns, list) and yaml_patterns:
            matcher = NormalizedTextMatcher([str(p) for p in yaml_patterns])
            for turn in call.ordered_turns():
                if turn.speaker != Speaker.AGENT:
                    continue
                hit = matcher.match(turn.text)
                if hit is not None:
                    return (
                        [
                            Violation(
                                rule_id=rule.id,
                                severity=rule.severity,
                                tier=1,
                                description=rule.description,
                                evidence_span=f"Tier-1 normalized matcher hit: {hit!r}",
                                turn_index=turn.turn_index,
                                timestamp=turn.timestamp,
                                confidence=1.0,
                            )
                        ],
                        1.0,
                    )

        model = self.models.get(category)
        if model is None or self.vectorizer is None:
            return [], 0.0

        agent_turns, x_full, norm_turns = (
            _cached_vec if _cached_vec is not None else self._vectorize_agent(call)
        )
        if x_full is None or not agent_turns:
            return [], 0.0

        prob = float(model.predict_proba(x_full)[0, 1])
        if prob < min(ambig_low, threshold):
            return [], prob

        x_turns = self.vectorizer.transform(norm_turns)
        turn_probs = model.predict_proba(x_turns)[:, 1]
        best_turn = agent_turns[int(np.argmax(turn_probs))]

        if prob >= threshold:
            return (
                [
                    Violation(
                        rule_id=rule.id,
                        severity=rule.severity,
                        tier=1,
                        description=rule.description,
                        evidence_span=best_turn.text[:100],
                        turn_index=best_turn.turn_index,
                        timestamp=best_turn.timestamp,
                        confidence=round(prob, 4),
                        details={"category": category, "calibrated_prob": round(prob, 4)},
                    )
                ],
                prob,
            )

        if judge is not None and ambig_low <= prob < ambig_high:
            decision = judge.judge(
                call=call,
                rule=rule,
                candidate_turn=best_turn,
                tier1_prob=prob,
            )
            if decision.violated:
                return (
                    [
                        Violation(
                            rule_id=rule.id,
                            severity=rule.severity,
                            tier=2,
                            description=rule.description,
                            evidence_span=best_turn.text[:100],
                            turn_index=best_turn.turn_index,
                            timestamp=best_turn.timestamp,
                            confidence=decision.confidence,
                            details={
                                "category": category,
                                "tier1_prob": round(prob, 4),
                                "judge": decision.judge_name,
                                "judge_reason": decision.reason,
                            },
                        )
                    ],
                    prob,
                )

        return [], prob

    def evaluate_call(
        self,
        *,
        call: CallRecord,
        rules: list[PolicyRule],
        judge: JudgeAdapter | None = None,
    ) -> list[Violation]:
        """Evaluate all applicable Tier-1 rules on a call, reusing a single TF-IDF transform."""
        if not rules:
            return []
        cached_vec = self._vectorize_agent(call)
        violations: list[Violation] = []
        for rule in rules:
            rule_violations, _ = self.evaluate_rule(
                call=call,
                rule=rule,
                judge=judge,
                _cached_vec=cached_vec,
            )
            violations.extend(rule_violations)
        return violations

    def save(self, path: Path) -> None:
        """Persist trained Tier-1 bundle deterministically."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "models": self.models,
                "seed": self.seed,
                "calibration_method": self.calibration_method,
            },
            path,
            compress=3,
        )

    @classmethod
    def load(cls, path: Path) -> Tier1DetectorBundle:
        """Load a persisted Tier-1 bundle from disk."""
        payload = joblib.load(path)
        return cls(
            vectorizer=payload["vectorizer"],
            models=payload["models"],
            seed=int(payload["seed"]),
            calibration_method=str(payload["calibration_method"]),
        )


def evaluate_tier1_on_dataset(
    *,
    bundle: Tier1DetectorBundle,
    calls_path: Path,
    labels_path: Path,
    policy_pack: PolicyPack,
    judge: JudgeAdapter | None = None,
) -> dict[str, CategoryMetrics]:
    """Compute per-rule P/R/F1, confusion matrix, and ECE on a held-out JSONL dataset."""
    tier1_rules = policy_pack.active_rules(tier=1)
    y_true_by_rule: dict[str, list[int]] = {r.id: [] for r in tier1_rules}
    y_prob_by_rule: dict[str, list[float]] = {r.id: [] for r in tier1_rules}
    y_pred_by_rule: dict[str, list[int]] = {r.id: [] for r in tier1_rules}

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
            cached_vec = bundle._vectorize_agent(call)
            for rule in tier1_rules:
                if not rule.applies_to_region(call.metadata.region):
                    continue
                violations, prob = bundle.evaluate_rule(
                    call=call,
                    rule=rule,
                    judge=judge,
                    _cached_vec=cached_vec,
                )
                y_true_by_rule[rule.id].append(1 if rule.id in expected else 0)
                y_prob_by_rule[rule.id].append(prob)
                y_pred_by_rule[rule.id].append(1 if violations else 0)

    results: dict[str, CategoryMetrics] = {}
    for rule in tier1_rules:
        cat = str(rule.params.get("category", rule.id))
        yt = y_true_by_rule[rule.id]
        yp = y_pred_by_rule[rule.id]
        probs = y_prob_by_rule[rule.id]

        tp = sum(1 for t, p in zip(yt, yp, strict=True) if t == 1 and p == 1)
        fp = sum(1 for t, p in zip(yt, yp, strict=True) if t == 0 and p == 1)
        fn = sum(1 for t, p in zip(yt, yp, strict=True) if t == 1 and p == 0)
        tn = sum(1 for t, p in zip(yt, yp, strict=True) if t == 0 and p == 0)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        ece, bins = compute_ece(yt, probs, n_bins=10)

        results[rule.id] = CategoryMetrics(
            category=cat,
            rule_id=rule.id,
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            ece=ece,
            calibration_bins=tuple(bins),
        )
    return results
