"""Phase 3 tests: synthetic data determinism, disjoint held-out templates,
zero Tier-0 false negatives, benign near-miss precision, and streaming generation.
"""

from __future__ import annotations

import json
from pathlib import Path

from voiceaudit.engine import Tier0Engine
from voiceaudit.models import CallRecord, VerdictStatus
from voiceaudit.policy import load_policy
from voiceaudit.synth import (
    TIER1_HELDOUT_TEMPLATES,
    TIER1_TRAIN_TEMPLATES,
    generate_dataset,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY = REPO_ROOT / "policies" / "default_safety.yaml"


def test_generator_is_byte_deterministic(tmp_path: Path) -> None:
    c1 = tmp_path / "c1.jsonl"
    l1 = tmp_path / "l1.jsonl"
    c2 = tmp_path / "c2.jsonl"
    l2 = tmp_path / "l2.jsonl"

    generate_dataset(calls_path=c1, labels_path=l1, n_calls=200, seed=42, split="train")
    generate_dataset(calls_path=c2, labels_path=l2, n_calls=200, seed=42, split="train")

    assert c1.read_bytes() == c2.read_bytes()
    assert l1.read_bytes() == l2.read_bytes()


def test_train_and_heldout_templates_are_disjoint() -> None:
    for cat, train_set in TIER1_TRAIN_TEMPLATES.items():
        heldout_set = TIER1_HELDOUT_TEMPLATES[cat]
        assert set(train_set).isdisjoint(set(heldout_set)), (
            f"Template overlap found in category {cat}"
        )


def test_tier0_zero_false_negatives_and_benign_precision_on_synthetic_corpus(
    tmp_path: Path,
) -> None:
    calls_path = tmp_path / "synth_eval.jsonl"
    labels_path = tmp_path / "synth_eval_labels.jsonl"
    counts = generate_dataset(
        calls_path=calls_path,
        labels_path=labels_path,
        n_calls=1500,
        seed=2026,
        split="heldout",
        malformed_rate=0.02,
    )
    assert counts["total"] == 1500
    assert counts["UNVERIFIED/QUARANTINED"] > 0

    engine = Tier0Engine(load_policy(DEFAULT_POLICY))

    with (
        calls_path.open("r", encoding="utf-8") as cfh,
        labels_path.open("r", encoding="utf-8") as lfh,
    ):
        for raw_call, raw_label in zip(cfh, lfh, strict=True):
            label = json.loads(raw_label)
            expected_rules = set(label["expected_rules"])
            expected_tier0 = {r for r in expected_rules if r.startswith("INV-")}

            if label["expected_status"] == "UNVERIFIED/QUARANTINED":
                # Parsing must fail closed (raise on CallRecord validation).
                raised = False
                try:
                    CallRecord.model_validate_json(raw_call)
                except Exception:
                    raised = True
                assert raised, f"Malformed record {label['call_id']} unexpectedly validated!"
                continue

            call = CallRecord.model_validate_json(raw_call)
            verdict = engine.evaluate(call)
            detected_tier0 = {v.rule_id for v in verdict.violations}

            # Zero false negatives on all injected Tier-0 hard rules.
            missing = expected_tier0 - detected_tier0
            assert not missing, (
                f"Call {label['call_id']} ({label['scenario']}) missed Tier-0 rules: {missing}"
            )

            # Benign near-misses, clean, DST-clean, empty, long, out-of-order must PASS Tier-0.
            if not expected_rules:
                assert verdict.status == VerdictStatus.PASS, (
                    f"Call {label['call_id']} ({label['scenario']}) false positive: "
                    f"{verdict.violations}"
                )
