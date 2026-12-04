"""Phase 4 tests: Tier-1 calibrated TF-IDF+LogReg detectors, ECE calibration,
held-out evaluation, and Tier-2 MockJudge ambiguity-band gating.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from voiceaudit.detectors import (
    NormalizedTextMatcher,
    Tier1DetectorBundle,
    compute_ece,
    evaluate_tier1_on_dataset,
)
from voiceaudit.judge import MockJudge
from voiceaudit.models import CallMetadata, CallRecord, Speaker, Turn
from voiceaudit.policy import load_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY = REPO_ROOT / "policies" / "default_safety.yaml"
TRAIN_CALLS = REPO_ROOT / "data" / "sample" / "train_2k.jsonl"
TRAIN_LABELS = REPO_ROOT / "data" / "sample" / "train_2k_labels.jsonl"
HELDOUT_CALLS = REPO_ROOT / "data" / "sample" / "heldout_1k.jsonl"
HELDOUT_LABELS = REPO_ROOT / "data" / "sample" / "heldout_1k_labels.jsonl"


@pytest.fixture(scope="module")
def trained_bundle() -> Tier1DetectorBundle:
    pack = load_policy(DEFAULT_POLICY)
    return Tier1DetectorBundle.train_from_jsonl(
        calls_path=TRAIN_CALLS,
        labels_path=TRAIN_LABELS,
        policy_pack=pack,
        seed=42,
    )


def test_tier1_training_determinism_and_save_load(tmp_path: Path) -> None:
    pack = load_policy(DEFAULT_POLICY)
    b1 = Tier1DetectorBundle.train_from_jsonl(
        calls_path=TRAIN_CALLS,
        labels_path=TRAIN_LABELS,
        policy_pack=pack,
        seed=42,
    )
    b2 = Tier1DetectorBundle.train_from_jsonl(
        calls_path=TRAIN_CALLS,
        labels_path=TRAIN_LABELS,
        policy_pack=pack,
        seed=42,
    )
    assert set(b1.models.keys()) == {
        "abusive_harassing_tone",
        "misleading_statements",
        "vulnerable_customer_handling",
    }

    t0 = datetime(2026, 5, 12, 14, 0, 0, tzinfo=UTC)
    sample = CallRecord(
        metadata=CallMetadata(
            call_id="det-1",
            agent_id="agent-1",
            region="US-CA",
            local_start_time=t0,
            timezone="America/Los_Angeles",
        ),
        turns=[
            Turn(
                turn_index=0,
                speaker=Speaker.AGENT,
                text="You are pre-approved for instant debt forgiveness with zero documentation.",
                timestamp=t0,
            )
        ],
    )
    p1, _ = b1.score_call(sample, "misleading_statements")
    p2, _ = b2.score_call(sample, "misleading_statements")
    assert p1 == p2

    model_path = tmp_path / "bundle.joblib"
    b1.save(model_path)
    loaded = Tier1DetectorBundle.load(model_path)
    p3, _ = loaded.score_call(sample, "misleading_statements")
    assert p1 == p3


def test_tier1_heldout_evaluation_and_calibration(
    trained_bundle: Tier1DetectorBundle,
) -> None:
    pack = load_policy(DEFAULT_POLICY)
    metrics = evaluate_tier1_on_dataset(
        bundle=trained_bundle,
        calls_path=HELDOUT_CALLS,
        labels_path=HELDOUT_LABELS,
        policy_pack=pack,
        judge=None,
    )
    assert len(metrics) == 3
    for rule_id, m in metrics.items():
        # Calibrated probabilities should keep ECE bounded and report honest held-out metrics.
        assert 0.0 <= m.ece < 0.15, f"{rule_id} ECE too high: {m.ece}"
        assert len(m.calibration_bins) == 10
        assert (m.tp + m.fp + m.fn + m.tn) == 1000


def test_tier2_mock_judge_only_runs_for_ambiguous_band_when_enabled(
    trained_bundle: Tier1DetectorBundle,
) -> None:
    pack = load_policy(DEFAULT_POLICY)
    bundle = trained_bundle
    rule = next(r for r in pack.active_rules(tier=1) if r.id == "SOFT-001-ABUSIVE-TONE")
    t0 = datetime(2026, 5, 12, 14, 0, 0, tzinfo=UTC)
    call = CallRecord(
        metadata=CallMetadata(
            call_id="judge-test",
            agent_id="agent-1",
            region="US-CA",
            local_start_time=t0,
            timezone="America/Los_Angeles",
        ),
        turns=[
            Turn(
                turn_index=0,
                speaker=Speaker.AGENT,
                text="That is a ridiculous excuse and frankly you sound completely incompetent.",
                timestamp=t0,
            )
        ],
    )

    # Judge off by default -> never invoked
    _, prob = bundle.evaluate_rule(call=call, rule=rule, judge=None)

    # Configure rule ambiguity band around actual prob so MockJudge is exercised
    ambig_rule = rule.model_copy(
        update={
            "params": {
                **rule.params,
                "threshold": min(0.99, prob + 0.05),
                "ambiguity_low": max(0.0, prob - 0.05),
                "ambiguity_high": min(0.99, prob + 0.05),
            }
        }
    )
    judge = MockJudge()
    violations, _ = bundle.evaluate_rule(call=call, rule=ambig_rule, judge=judge)
    assert judge.invocations == 1
    assert len(violations) == 1
    assert violations[0].tier == 2
    assert violations[0].details["judge"] == "MockJudge"

    # Outside ambiguity band -> judge NOT invoked
    judge2 = MockJudge()
    high_rule = rule.model_copy(
        update={
            "params": {
                **rule.params,
                "threshold": max(0.01, prob - 0.01),
                "ambiguity_low": 0.0,
                "ambiguity_high": max(0.01, prob - 0.01),
            }
        }
    )
    bundle.evaluate_rule(call=call, rule=high_rule, judge=judge2)
    assert judge2.invocations == 0


def test_ece_and_normalized_text_matcher() -> None:
    ece, bins = compute_ece([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], n_bins=5)
    assert 0.0 <= ece < 0.25
    assert len(bins) == 5

    matcher = NormalizedTextMatcher([r"\bguaranteed\s+refund\b"])
    assert matcher.match("We offer a \u200bguаranteed refund.") == "guaranteed refund"
    assert matcher.match("Normal billing question.") is None
