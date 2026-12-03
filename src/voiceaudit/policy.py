"""YAML policy-as-code loader, validator, and compiler."""

from __future__ import annotations

import re
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from voiceaudit.models import Severity


class CheckerType(StrEnum):
    """Supported deterministic (Tier 0) and soft (Tier 1) policy checker types."""

    AI_DISCLOSURE = "ai_disclosure"
    RECORDING_CONSENT = "recording_consent"
    DO_NOT_CALL = "do_not_call"
    CALLING_HOURS = "calling_hours"
    HUMAN_ESCALATION = "human_escalation"
    PII_PCI_LEAKAGE = "pii_pci_leakage"
    PAYMENT_SAFETY = "payment_safety"
    PROHIBITED_CLAIMS = "prohibited_claims"
    PROMPT_INJECTION = "prompt_injection"
    CALL_TERMINATION = "call_termination"
    TEXT_CLASSIFIER = "text_classifier"


TIER0_CHECKERS: frozenset[CheckerType] = frozenset(
    {
        CheckerType.AI_DISCLOSURE,
        CheckerType.RECORDING_CONSENT,
        CheckerType.DO_NOT_CALL,
        CheckerType.CALLING_HOURS,
        CheckerType.HUMAN_ESCALATION,
        CheckerType.PII_PCI_LEAKAGE,
        CheckerType.PAYMENT_SAFETY,
        CheckerType.PROHIBITED_CLAIMS,
        CheckerType.PROMPT_INJECTION,
        CheckerType.CALL_TERMINATION,
    }
)


class PolicyValidationError(ValueError):
    """Raised when a policy YAML file fails schema or invariant validation."""


class PolicyRule(BaseModel):
    """Declarative rule specification loaded from YAML."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    severity: Severity
    tier: int = Field(ge=0, le=2)
    checker_type: CheckerType
    description: str = Field(min_length=1)
    enabled: bool = True
    regions: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_rule_semantics(self) -> PolicyRule:
        if self.checker_type in TIER0_CHECKERS and self.tier != 0:
            raise ValueError(
                f"Rule {self.id!r} uses deterministic checker {self.checker_type.value!r} "
                "and must have tier=0"
            )
        if self.checker_type == CheckerType.TEXT_CLASSIFIER and self.tier != 1:
            raise ValueError(
                f"Rule {self.id!r} uses text_classifier and must have tier=1"
            )
        _validate_checker_params(self.id, self.checker_type, self.params)
        return self

    def applies_to_region(self, region: str) -> bool:
        """Return True if rule applies to the call's region."""
        if not self.regions:
            return True
        if region in self.regions:
            return True
        prefix = region.split("-", maxsplit=1)[0]
        return prefix in self.regions


class PolicyPack(BaseModel):
    """Versioned collection of policy rules compiled from one or more YAML files."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    name: str = Field(min_length=1)
    rules: list[PolicyRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_rule_ids(self) -> PolicyPack:
        seen: set[str] = set()
        for rule in self.rules:
            if rule.id in seen:
                raise ValueError(f"Duplicate policy rule id: {rule.id!r}")
            seen.add(rule.id)
        return self

    def active_rules(
        self, *, region: str | None = None, tier: int | None = None
    ) -> list[PolicyRule]:
        """Return enabled rules filtered optionally by region and tier."""
        selected: list[PolicyRule] = []
        for rule in self.rules:
            if not rule.enabled:
                continue
            if tier is not None and rule.tier != tier:
                continue
            if region is not None and not rule.applies_to_region(region):
                continue
            selected.append(rule)
        return selected


def _validate_regex_list(rule_id: str, key: str, values: Any) -> None:
    if values is None:
        return
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"Rule {rule_id!r} param {key!r} must be a list of strings")
    for pattern in values:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(
                f"Rule {rule_id!r} param {key!r} has invalid regex {pattern!r}: {exc}"
            ) from exc


def _validate_checker_params(
    rule_id: str,
    checker_type: CheckerType,
    params: dict[str, Any],
) -> None:
    if checker_type == CheckerType.AI_DISCLOSURE:
        max_turns = params.get("max_turns", 2)
        if not isinstance(max_turns, int) or max_turns < 1:
            raise ValueError(f"Rule {rule_id!r}: max_turns must be an integer >= 1")
        _validate_regex_list(rule_id, "patterns", params.get("patterns"))

    elif checker_type == CheckerType.CALLING_HOURS:
        start_hour = params.get("start_hour", 8)
        end_hour = params.get("end_hour", 21)
        if not (isinstance(start_hour, int) and 0 <= start_hour <= 23):
            raise ValueError(f"Rule {rule_id!r}: start_hour must be 0..23")
        if not (isinstance(end_hour, int) and 1 <= end_hour <= 24):
            raise ValueError(f"Rule {rule_id!r}: end_hour must be 1..24")
        if start_hour >= end_hour:
            raise ValueError(f"Rule {rule_id!r}: start_hour must be < end_hour")

    elif checker_type in {CheckerType.HUMAN_ESCALATION, CheckerType.CALL_TERMINATION}:
        max_delay = params.get("max_delay_turns", 2)
        if not isinstance(max_delay, int) or max_delay < 0:
            raise ValueError(f"Rule {rule_id!r}: max_delay_turns must be an integer >= 0")

    elif checker_type == CheckerType.TEXT_CLASSIFIER:
        category = params.get("category")
        if not isinstance(category, str) or not category:
            raise ValueError(f"Rule {rule_id!r}: text_classifier requires non-empty 'category'")
        threshold = params.get("threshold", 0.65)
        if not isinstance(threshold, (int, float)) or not (0.0 < float(threshold) <= 1.0):
            raise ValueError(f"Rule {rule_id!r}: threshold must be in (0.0, 1.0]")

    for key in ("patterns", "trigger_patterns", "confirm_patterns", "leak_patterns"):
        if key in params:
            _validate_regex_list(rule_id, key, params[key])


def load_policy(path: Path) -> PolicyPack:
    """Load and validate a PolicyPack from a YAML file."""
    if not path.exists():
        raise PolicyValidationError(f"Policy file does not exist: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PolicyValidationError(f"Invalid YAML in {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise PolicyValidationError(f"Policy YAML root must be a mapping in {path}")
    try:
        return PolicyPack.model_validate(raw)
    except Exception as exc:
        raise PolicyValidationError(f"Invalid policy schema in {path}: {exc}") from exc


def load_policies(paths: Sequence[Path]) -> PolicyPack:
    """Load and merge multiple YAML policy files into one PolicyPack."""
    if not paths:
        raise PolicyValidationError("At least one policy file path is required")
    merged_rules: list[PolicyRule] = []
    names: list[str] = []
    versions: list[str] = []
    for path in paths:
        pack = load_policy(path)
        names.append(pack.name)
        versions.append(pack.version)
        merged_rules.extend(pack.rules)
    try:
        return PolicyPack(
            version="+".join(dict.fromkeys(versions)),
            name="+".join(names),
            rules=merged_rules,
        )
    except Exception as exc:
        raise PolicyValidationError(f"Merged policy conflict: {exc}") from exc
