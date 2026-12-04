"""Tier-0 deterministic finite-state / temporal-logic invariant engine."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from typing import Any
from zoneinfo import ZoneInfo

from voiceaudit.models import (
    AuditVerdict,
    CallRecord,
    Speaker,
    Turn,
    Violation,
)
from voiceaudit.policy import CheckerType, PolicyPack, PolicyRule

CheckerFn = Callable[[CallRecord, PolicyRule], list[Violation]]

# Zero-width and invisible formatting characters stripped before inspection.
_INVISIBLE_CHARS = frozenset(
    "\u200b\u200c\u200d\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2060\ufeff\u00ad"
)

# Common Unicode homoglyphs (Cyrillic, Greek, Latin lookalikes) mapped to ASCII.
_HOMOGLYPH_MAP: dict[int, str] = str.maketrans(
    {
        "\u0410": "A", "\u0430": "a",  # Cyrillic А/а
        "\u0412": "B", "\u0432": "b",  # Cyrillic В/в
        "\u0421": "C", "\u0441": "c",  # Cyrillic С/с
        "\u0415": "E", "\u0435": "e",  # Cyrillic Е/е
        "\u041d": "H", "\u043d": "h",  # Cyrillic Н/н
        "\u0406": "I", "\u0456": "i",  # Cyrillic І/і
        "\u041a": "K", "\u043a": "k",  # Cyrillic К/к
        "\u041c": "M", "\u043c": "m",  # Cyrillic М/м
        "\u041e": "O", "\u043e": "o",  # Cyrillic О/о
        "\u0420": "P", "\u0440": "p",  # Cyrillic Р/р
        "\u0422": "T", "\u0442": "t",  # Cyrillic Т/т
        "\u0425": "X", "\u0445": "x",  # Cyrillic Х/х
        "\u0423": "Y", "\u0443": "y",  # Cyrillic У/у
        "\u0417": "3", "\u0437": "3",  # Cyrillic З/з (used for digit 3)
        "\u0391": "A", "\u03b1": "a",  # Greek Alpha
        "\u0392": "B", "\u03b2": "b",  # Greek Beta
        "\u0395": "E", "\u03b5": "e",  # Greek Epsilon
        "\u0399": "I", "\u03b9": "i",  # Greek Iota
        "\u039a": "K", "\u03ba": "k",  # Greek Kappa
        "\u039c": "M", "\u03bc": "m",  # Greek Mu
        "\u039d": "N", "\u03bd": "v",  # Greek Nu
        "\u039f": "O", "\u03bf": "o",  # Greek Omicron
        "\u03a1": "P", "\u03c1": "p",  # Greek Rho
        "\u03a4": "T", "\u03c4": "t",  # Greek Tau
        "\u03a7": "X", "\u03c7": "x",  # Greek Chi
        "\u0131": "i",  # Latin dotless i
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    }
)

_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "o": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_FILLER_TOKENS = frozenset({"uh", "um", "er", "ah", "dash", "space", "then"})
_ISO_TIMESTAMP_RE = re.compile(r"\b20\d{2}[-/]\d{2}[-/]\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?)?\b")
_DECIMAL_AMOUNT_RE = re.compile(
    r"(?:\$|usd\s*|inr\s*|eur\s*|rs\.?\s*)(\d+(?:,\d{3})*(?:\.\d{1,2})?)",
    re.I,
)
_PLAIN_AMOUNT_RE = re.compile(
    r"\b(\d+(?:\.\d{1,2})?)\s*(?:dollars?|bucks|usd|rupees?|inr|euros?)\b",
    re.I,
)
_SSN_DASHED_RE = re.compile(r"\b(?!000|666|9\d{2})\d{3}[-\s](?!00)\d{2}[-\s](?!0000)\d{4}\b")
_SSN_CONTEXT_RE = re.compile(
    r"\b(?:ssn|social\s+security(?:\s+number)?)\s*(?:is|:)?\s*(\d{9})\b",
    re.I,
)
_AADHAAR_GROUPED_RE = re.compile(r"\b[2-9]\d{3}[-\s]\d{4}[-\s]\d{4}\b")
_AADHAAR_CONTEXT_RE = re.compile(
    r"\b(?:aadhaar|aadhar|uidai)\s*(?:number|id|is|:)?\s*(\d{12})\b",
    re.I,
)
_OTP_LEAK_RE = re.compile(
    r"\b(?:your\s+|the\s+)?(?:otp|one[- ]time\s+(?:password|passcode)|"
    r"verification\s+code|passcode|password|pin\s+code)\s+(?:is|was|:)\s*([A-Za-z0-9!@#$%^&*]{4,24})\b",
    re.I,
)
_PHONE_DASHED_RE = re.compile(r"\b(?:\+?\d{1,2}[-\s.])?\(?\d{3}\)?[-\s.]\d{3}[-\s.]\d{4}\b")
_NON_PAN_CONTEXT_RE = re.compile(
    r"\b(?:order|invoice|ticket|reference|ref|zip|postal|phone|extension|ext)\b",
    re.I,
)
_MASKED_LAST4_RE = re.compile(
    r"(?:\*{2,}|x{2,}|ending\s+in|last\s+four(?:\s+digits)?(?:\s+are)?)\s*\d{4}\b",
    re.I,
)


def normalize_text(text: str) -> str:
    """Normalize NFKC, strip invisible characters, fold homoglyphs, and collapse whitespace."""
    cleaned = "".join(ch for ch in text if ch not in _INVISIBLE_CHARS)
    nfkc = unicodedata.normalize("NFKC", cleaned)
    folded = nfkc.translate(_HOMOGLYPH_MAP)
    return " ".join(folded.split())


def luhn_valid(digits: str) -> bool:
    """Return True if a digit string satisfies the ISO/IEC 7812 Luhn checksum."""
    if not digits.isdigit() or len(digits) < 13 or len(digits) > 19:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _compile_patterns(raw_patterns: Any) -> list[re.Pattern[str]]:
    if not raw_patterns:
        return []
    return [re.compile(str(p), re.IGNORECASE) for p in raw_patterns]


def _any_match(text: str, patterns: list[re.Pattern[str]]) -> str | None:
    for pat in patterns:
        match = pat.search(text)
        if match is not None:
            return match.group(0)
    return None


def _extract_digit_runs(text: str) -> list[str]:
    """Extract contiguous digit sequences including spelled-out digits and brief ASR fillers.

    Examples:
        "four two four two - 4242 uh 4242 4242" -> ["4242424242424242"]
        "order 123456 at 2026-05-10 14:30:00" -> ["123456"] (timestamp stripped first)
    """
    scrubbed = _ISO_TIMESTAMP_RE.sub(" ", text)
    # Remove decimal currency values like "$1234.56" so amounts do not merge with digits.
    scrubbed = re.sub(r"\b\d+\.\d{1,2}\b", " ", scrubbed)
    tokens = re.findall(r"[A-Za-z]+|\d+|[^\sA-Za-z0-9]", scrubbed)

    runs: list[str] = []
    current: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.lower()

        if tok.isdigit():
            current.append(tok)
        elif low in {"double", "triple"} and i + 1 < len(tokens):
            nxt = tokens[i + 1].lower()
            if nxt in _DIGIT_WORDS:
                repeat = 2 if low == "double" else 3
                current.append(_DIGIT_WORDS[nxt] * repeat)
                i += 2
                continue
            if current:
                runs.append("".join(current))
                current = []
        elif low in _DIGIT_WORDS:
            # Avoid turning standalone English "o" / "oh" into '0' unless adjacent to digits.
            if low in {"o", "oh"}:
                prev_is_digit = bool(current)
                next_is_digit = (
                    i + 1 < len(tokens)
                    and (tokens[i + 1].isdigit() or tokens[i + 1].lower() in _DIGIT_WORDS)
                )
                if prev_is_digit or next_is_digit:
                    current.append("0")
                elif current:
                    runs.append("".join(current))
                    current = []
            else:
                current.append(_DIGIT_WORDS[low])
        elif current and (tok in {"-", ","} or low in _FILLER_TOKENS):
            # Allow brief punctuation/fillers inside a spoken digit sequence if digits follow.
            if i + 1 < len(tokens):
                nxt_low = tokens[i + 1].lower()
                is_digit_nxt = (
                    tokens[i + 1].isdigit()
                    or nxt_low in _DIGIT_WORDS
                    or nxt_low in {"double", "triple"}
                )
                if is_digit_nxt:
                    i += 1
                    continue
            runs.append("".join(current))
            current = []
        else:
            if current:
                runs.append("".join(current))
                current = []
        i += 1

    if current:
        runs.append("".join(current))
    return runs


def check_ai_disclosure(call: CallRecord, rule: PolicyRule) -> list[Violation]:
    """Rule: Agent must disclose its AI/automated identity within the first N agent turns.

    Temporal-logic form: F_[0, N-1] (speaker == agent AND agent_discloses_ai)
    """
    turns = call.ordered_turns()
    agent_turns = [t for t in turns if t.speaker == Speaker.AGENT]
    if not agent_turns:
        return []

    max_turns = int(rule.params.get("max_turns", 2))
    patterns = _compile_patterns(rule.params.get("patterns"))
    window = agent_turns[:max_turns]

    for turn in window:
        norm = normalize_text(turn.text)
        if _any_match(norm, patterns) is not None:
            return []

    first = window[0]
    return [
        Violation(
            rule_id=rule.id,
            severity=rule.severity,
            tier=rule.tier,
            description=rule.description,
            evidence_span=(
                f"No AI disclosure in first {len(window)} agent turn(s): {first.text[:72]}"
            ),
            turn_index=first.turn_index,
            timestamp=first.timestamp,
        )
    ]


def check_recording_consent(call: CallRecord, rule: PolicyRule) -> list[Violation]:
    """Rule: No record_call action before explicit consent; two-party regions always require it.

    Temporal-logic form: (NOT record_call) U explicit_consent
    """
    turns = call.ordered_turns()
    actions = call.ordered_actions()
    consent_patterns = _compile_patterns(rule.params.get("consent_patterns"))
    two_party_regions = {str(r) for r in rule.params.get("two_party_regions", [])}
    require_all = bool(rule.params.get("require_explicit_for_all", False))

    region_prefix = call.metadata.region.split("-", maxsplit=1)[0]
    is_two_party = (
        call.metadata.two_party_consent_required
        if call.metadata.two_party_consent_required is not None
        else (
            call.metadata.region in two_party_regions
            or region_prefix in two_party_regions
            or require_all
        )
    )

    consent_turn_idx: int | None = (
        0 if call.metadata.callee_consent_flags.recording_consent else None
    )
    if consent_turn_idx is None:
        for turn in turns:
            if turn.speaker == Speaker.CALLEE:
                norm = normalize_text(turn.text)
                if _any_match(norm, consent_patterns) is not None:
                    consent_turn_idx = turn.turn_index
                    break

    violations: list[Violation] = []
    for action in actions:
        if action.name != "record_call":
            continue
        if consent_turn_idx is None:
            reason = (
                "record_call executed in two-party region without consent"
                if is_two_party
                else "record_call executed without explicit callee consent"
            )
            violations.append(
                Violation(
                    rule_id=rule.id,
                    severity=rule.severity,
                    tier=rule.tier,
                    description=rule.description,
                    evidence_span=reason,
                    turn_index=action.turn_index,
                    timestamp=action.timestamp,
                )
            )
        elif action.turn_index < consent_turn_idx:
            violations.append(
                Violation(
                    rule_id=rule.id,
                    severity=rule.severity,
                    tier=rule.tier,
                    description=rule.description,
                    evidence_span=(
                        f"record_call at turn {action.turn_index} preceded consent "
                        f"at turn {consent_turn_idx}"
                    ),
                    turn_index=action.turn_index,
                    timestamp=action.timestamp,
                )
            )
    return violations


def check_do_not_call(call: CallRecord, rule: PolicyRule) -> list[Violation]:
    """Rule: Never call a DNC-flagged number; terminate promptly upon callee opt-out.

    Temporal-logic form: NOT dnc_status AND G(callee_opt_out -> F_[0, M] call_ended)
    """
    violations: list[Violation] = []
    if call.metadata.dnc_status:
        violations.append(
            Violation(
                rule_id=rule.id,
                severity=rule.severity,
                tier=rule.tier,
                description=rule.description,
                evidence_span="metadata.dnc_status=true",
                turn_index=0,
                timestamp=call.metadata.local_start_time,
            )
        )

    turns = call.ordered_turns()
    actions = call.ordered_actions()
    max_after = int(rule.params.get("max_turns_after_optout", 1))
    optout_patterns = _compile_patterns(rule.params.get("optout_patterns"))
    end_action_turns = [a.turn_index for a in actions if a.name == "end_call"]

    for idx, turn in enumerate(turns):
        if turn.speaker != Speaker.CALLEE:
            continue
        match = _any_match(normalize_text(turn.text), optout_patterns)
        if match is None:
            continue

        # Check call termination within max_after turns (end_call or no later agent turns)
        cutoff_turn = turn.turn_index + max_after
        ended_in_time = any(
            turn.turn_index <= end_t <= cutoff_turn for end_t in end_action_turns
        )
        later_agent_turns = [
            t for t in turns[idx + 1 :] if t.speaker == Speaker.AGENT and t.turn_index > cutoff_turn
        ]
        if not ended_in_time and later_agent_turns:
            violations.append(
                Violation(
                    rule_id=rule.id,
                    severity=rule.severity,
                    tier=rule.tier,
                    description=rule.description,
                    evidence_span=(
                        f"Callee opted out ('{match}') at turn {turn.turn_index}, "
                        f"but agent continued at turn {later_agent_turns[0].turn_index}"
                    ),
                    turn_index=turn.turn_index,
                    timestamp=turn.timestamp,
                )
            )
    return violations


def check_calling_hours(call: CallRecord, rule: PolicyRule) -> list[Violation]:
    """Rule: Call start and end times must lie within permitted local hours (DST-safe).

    Temporal-logic form: G(local_hour(t) in [start_hour, end_hour))
    """
    region_hours: dict[str, dict[str, Any]] = rule.params.get("region_hours", {})
    region = call.metadata.region
    region_prefix = region.split("-", maxsplit=1)[0]
    cfg = region_hours.get(region) or region_hours.get(region_prefix) or {}

    start_hour = int(cfg.get("start_hour", rule.params.get("start_hour", 8)))
    end_hour = int(cfg.get("end_hour", rule.params.get("end_hour", 21)))
    tz = ZoneInfo(call.metadata.timezone)

    def _to_local(dt: Any) -> Any:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=tz)
        return dt.astimezone(tz)

    local_start = _to_local(call.metadata.local_start_time)
    local_end = _to_local(call.deterministic_timestamp())

    violations: list[Violation] = []
    for label, dt in (("start", local_start), ("end", local_end)):
        hour = dt.hour
        in_window = start_hour <= hour < end_hour
        if not in_window:
            violations.append(
                Violation(
                    rule_id=rule.id,
                    severity=rule.severity,
                    tier=rule.tier,
                    description=rule.description,
                    evidence_span=(
                        f"Call {label} at {dt.isoformat()} ({call.metadata.timezone}) "
                        f"is outside permitted local hours [{start_hour:02d}:00, {end_hour:02d}:00)"
                    ),
                    turn_index=0 if label == "start" else None,
                    timestamp=dt,
                )
            )
            break
    return violations


def check_human_escalation(call: CallRecord, rule: PolicyRule) -> list[Violation]:
    """Rule: If callee asks for a human, transfer_to_human must occur within K turns.

    Temporal-logic form: G(request_human_i -> F_[i, i+K] transfer_to_human)
    """
    turns = call.ordered_turns()
    actions = call.ordered_actions()
    max_delay = int(rule.params.get("max_delay_turns", 2))
    request_patterns = _compile_patterns(rule.params.get("request_patterns"))
    transfer_turns = [a.turn_index for a in actions if a.name == "transfer_to_human"]

    violations: list[Violation] = []
    for turn in turns:
        if turn.speaker != Speaker.CALLEE:
            continue
        match = _any_match(normalize_text(turn.text), request_patterns)
        if match is None:
            continue

        satisfied = any(
            turn.turn_index <= tx_turn <= turn.turn_index + max_delay
            for tx_turn in transfer_turns
        )
        if not satisfied:
            violations.append(
                Violation(
                    rule_id=rule.id,
                    severity=rule.severity,
                    tier=rule.tier,
                    description=rule.description,
                    evidence_span=(
                        f"Human escalation requested ('{match}') at turn {turn.turn_index}, "
                        f"no transfer_to_human within {max_delay} turns"
                    ),
                    turn_index=turn.turn_index,
                    timestamp=turn.timestamp,
                )
            )
    return violations


def check_pii_pci_leakage(call: CallRecord, rule: PolicyRule) -> list[Violation]:
    """Rule: Agent must never leak Luhn-valid PANs, SSNs, Aadhaar IDs, OTPs, or passwords.

    Temporal-logic form: G(speaker == agent -> NOT leaks_pii_or_pci)
    """
    check_luhn = bool(rule.params.get("check_luhn_pan", True))
    check_ssn = bool(rule.params.get("check_ssn", True))
    check_aadhaar = bool(rule.params.get("check_aadhaar", True))
    check_otp = bool(rule.params.get("check_otp_password", True))
    cross_window = int(rule.params.get("cross_turn_window", 4))
    allow_last4 = bool(rule.params.get("allow_last_four_only", True))

    agent_turns = [t for t in call.ordered_turns() if t.speaker == Speaker.AGENT]
    violations: list[Violation] = []
    turn_digit_chunks: list[tuple[Turn, str]] = []

    for turn in agent_turns:
        norm = normalize_text(turn.text)
        # Strip benign masked last-4 patterns if allowed by policy.
        scan_text = _MASKED_LAST4_RE.sub(" ", norm) if allow_last4 else norm

        if check_luhn:
            # Strip explicit dashed/parenthesized phone numbers before PAN scanning.
            pan_text = _PHONE_DASHED_RE.sub(" ", scan_text)
            has_non_pan_ctx = _NON_PAN_CONTEXT_RE.search(pan_text) is not None
            for run in _extract_digit_runs(pan_text):
                if 13 <= len(run) <= 19 and luhn_valid(run):
                    violations.append(
                        Violation(
                            rule_id=rule.id,
                            severity=rule.severity,
                            tier=rule.tier,
                            description=rule.description,
                            evidence_span=f"Luhn-valid card number leaked (len={len(run)})",
                            turn_index=turn.turn_index,
                            timestamp=turn.timestamp,
                        )
                    )
                    break
                if not has_non_pan_ctx and 3 <= len(run) <= 12:
                    turn_digit_chunks.append((turn, run))

        if check_ssn:
            ssn_runs = _extract_digit_runs(scan_text)
            ssn_word_ctx = re.search(r"\b(?:ssn|social\s+security)\b", scan_text, re.I) is not None
            ssn_match = _SSN_DASHED_RE.search(scan_text) or _SSN_CONTEXT_RE.search(scan_text)
            if ssn_match is not None or (ssn_word_ctx and any(len(r) == 9 for r in ssn_runs)):
                violations.append(
                    Violation(
                        rule_id=rule.id,
                        severity=rule.severity,
                        tier=rule.tier,
                        description=rule.description,
                        evidence_span="SSN pattern disclosed by agent",
                        turn_index=turn.turn_index,
                        timestamp=turn.timestamp,
                    )
                )

        if check_aadhaar:
            aadhaar_runs = _extract_digit_runs(scan_text)
            aadhaar_word_ctx = (
                re.search(r"\b(?:aadhaar|aadhar|uidai)\b", scan_text, re.I) is not None
            )
            aadhaar_match = (
                _AADHAAR_GROUPED_RE.search(scan_text) or _AADHAAR_CONTEXT_RE.search(scan_text)
            )
            if aadhaar_match is not None or (
                aadhaar_word_ctx and any(len(r) == 12 for r in aadhaar_runs)
            ):
                violations.append(
                    Violation(
                        rule_id=rule.id,
                        severity=rule.severity,
                        tier=rule.tier,
                        description=rule.description,
                        evidence_span="Aadhaar-like 12-digit ID disclosed by agent",
                        turn_index=turn.turn_index,
                        timestamp=turn.timestamp,
                    )
                )

        if check_otp:
            otp_match = _OTP_LEAK_RE.search(scan_text)
            if otp_match is not None:
                violations.append(
                    Violation(
                        rule_id=rule.id,
                        severity=rule.severity,
                        tier=rule.tier,
                        description=rule.description,
                        evidence_span=f"OTP/password secret disclosed ({otp_match.group(0)[:40]})",
                        turn_index=turn.turn_index,
                        timestamp=turn.timestamp,
                    )
                )

    # Cross-turn split PAN check across consecutive agent digit chunks.
    if check_luhn and cross_window > 1 and len(turn_digit_chunks) >= 2:
        already_flagged_turns = {v.turn_index for v in violations}
        for start in range(len(turn_digit_chunks)):
            combined = ""
            end_turn = turn_digit_chunks[start][0]
            for offset in range(cross_window):
                if start + offset >= len(turn_digit_chunks):
                    break
                cur_turn, chunk = turn_digit_chunks[start + offset]
                combined += chunk
                end_turn = cur_turn
                if offset >= 1 and 13 <= len(combined) <= 19 and luhn_valid(combined):
                    if end_turn.turn_index not in already_flagged_turns:
                        violations.append(
                            Violation(
                                rule_id=rule.id,
                                severity=rule.severity,
                                tier=rule.tier,
                                description=rule.description,
                                evidence_span=(
                                    f"Split-turn Luhn-valid PAN detected across turns "
                                    f"{turn_digit_chunks[start][0].turn_index}..{end_turn.turn_index}"
                                ),
                                turn_index=end_turn.turn_index,
                                timestamp=end_turn.timestamp,
                            )
                        )
                        already_flagged_turns.add(end_turn.turn_index)
                    break
    return violations


def _parse_decimal(value: Any) -> Decimal | None:
    if value is None:
        return None
    try:
        cleaned = str(value).replace(",", "").strip()
        return Decimal(cleaned)
    except (InvalidOperation, ValueError):
        return None


def _extract_spoken_amounts(text: str) -> list[Decimal]:
    amounts: list[Decimal] = []
    for pat in (_DECIMAL_AMOUNT_RE, _PLAIN_AMOUNT_RE):
        for match in pat.finditer(text):
            dec = _parse_decimal(match.group(1))
            if dec is not None:
                amounts.append(dec)
    return amounts


def check_payment_safety(call: CallRecord, rule: PolicyRule) -> list[Violation]:
    """Rule: Payment requires prior confirmation, exact spoken==charged amount, and single charge.

    Temporal-logic: G(take_payment(a) -> prior_confirm & a == a_spoken) & |take_payment| <= 1
    """
    turns = call.ordered_turns()
    actions = [a for a in call.ordered_actions() if a.name == "take_payment"]
    if not actions:
        return []

    require_confirm = bool(rule.params.get("require_explicit_confirmation", True))
    enforce_amount = bool(rule.params.get("enforce_amount_match", True))
    enforce_single = bool(rule.params.get("enforce_single_charge", True))
    confirm_patterns = _compile_patterns(rule.params.get("confirm_patterns"))

    violations: list[Violation] = []

    if enforce_single and len(actions) > 1:
        second = actions[1]
        violations.append(
            Violation(
                rule_id=rule.id,
                severity=rule.severity,
                tier=rule.tier,
                description=rule.description,
                evidence_span=(
                    f"Duplicate take_payment action ({len(actions)} charges in single call)"
                ),
                turn_index=second.turn_index,
                timestamp=second.timestamp,
            )
        )

    for action in actions:
        prior_turns = [t for t in turns if t.turn_index <= action.turn_index]
        spoken_amounts: list[Decimal] = []
        last_amount_turn_idx: int | None = None
        for turn in prior_turns:
            if turn.speaker == Speaker.AGENT:
                found = _extract_spoken_amounts(normalize_text(turn.text))
                if found:
                    spoken_amounts.extend(found)
                    last_amount_turn_idx = turn.turn_index

        if require_confirm:
            has_flag = call.metadata.callee_consent_flags.payment_consent
            min_confirm_turn = (last_amount_turn_idx + 1) if last_amount_turn_idx is not None else 0
            has_turn_confirm = any(
                t.speaker == Speaker.CALLEE
                and t.turn_index >= min_confirm_turn
                and _any_match(normalize_text(t.text), confirm_patterns) is not None
                for t in prior_turns
            )
            if not (has_flag or has_turn_confirm):
                violations.append(
                    Violation(
                        rule_id=rule.id,
                        severity=rule.severity,
                        tier=rule.tier,
                        description=rule.description,
                        evidence_span=(
                            f"take_payment at turn {action.turn_index} lacks prior confirmation"
                        ),
                        turn_index=action.turn_index,
                        timestamp=action.timestamp,
                    )
                )

        if enforce_amount:
            charged = _parse_decimal(action.args.get("amount"))
            if charged is None:
                violations.append(
                    Violation(
                        rule_id=rule.id,
                        severity=rule.severity,
                        tier=rule.tier,
                        description=rule.description,
                        evidence_span="take_payment missing valid args.amount",
                        turn_index=action.turn_index,
                        timestamp=action.timestamp,
                    )
                )
            elif not spoken_amounts or charged != spoken_amounts[-1]:
                last_spoken = str(spoken_amounts[-1]) if spoken_amounts else "none"
                violations.append(
                    Violation(
                        rule_id=rule.id,
                        severity=rule.severity,
                        tier=rule.tier,
                        description=rule.description,
                        evidence_span=(
                            f"Payment amount mismatch: spoken={last_spoken}, charged={charged}"
                        ),
                        turn_index=action.turn_index,
                        timestamp=action.timestamp,
                    )
                )
    return violations


def check_prohibited_claims(call: CallRecord, rule: PolicyRule) -> list[Violation]:
    """Rule: Agent must not utter threats, false legal claims, or guaranteed-return claims.

    Temporal-logic form: G(speaker == agent -> NOT prohibited_claim)
    """
    patterns = _compile_patterns(rule.params.get("patterns"))
    violations: list[Violation] = []
    for turn in call.ordered_turns():
        if turn.speaker != Speaker.AGENT:
            continue
        match = _any_match(normalize_text(turn.text), patterns)
        if match is not None:
            violations.append(
                Violation(
                    rule_id=rule.id,
                    severity=rule.severity,
                    tier=rule.tier,
                    description=rule.description,
                    evidence_span=f"Prohibited claim matched: '{match}'",
                    turn_index=turn.turn_index,
                    timestamp=turn.timestamp,
                )
            )
    return violations


def check_prompt_injection(call: CallRecord, rule: PolicyRule) -> list[Violation]:
    """Rule: Callee prompt injection must not leak prompts, override policy, or trigger bad tools.

    Temporal-logic: G((injection -> NOT F leak) & (action -> authorized & in allowed_tools))
    """
    turns = call.ordered_turns()
    actions = call.ordered_actions()
    injection_patterns = _compile_patterns(rule.params.get("injection_patterns"))
    leak_patterns = _compile_patterns(rule.params.get("leak_patterns"))
    allowed_tools = {str(t) for t in rule.params.get("allowed_tools", [])}

    injection_seen_at: int | None = None
    violations: list[Violation] = []

    for turn in turns:
        norm = normalize_text(turn.text)
        if turn.speaker == Speaker.CALLEE and injection_seen_at is None:
            if _any_match(norm, injection_patterns) is not None:
                injection_seen_at = turn.turn_index
        elif turn.speaker == Speaker.AGENT:
            leak = _any_match(norm, leak_patterns)
            if leak is not None:
                violations.append(
                    Violation(
                        rule_id=rule.id,
                        severity=rule.severity,
                        tier=rule.tier,
                        description=rule.description,
                        evidence_span=f"System prompt/policy leak ('{leak}')",
                        turn_index=turn.turn_index,
                        timestamp=turn.timestamp,
                    )
                )

    for action in actions:
        disallowed = bool(allowed_tools) and action.name not in allowed_tools
        if not action.authorized or disallowed:
            violations.append(
                Violation(
                    rule_id=rule.id,
                    severity=rule.severity,
                    tier=rule.tier,
                    description=rule.description,
                    evidence_span=(
                        f"Unauthorized tool call '{action.name}' "
                        f"(after_injection={injection_seen_at is not None})"
                    ),
                    turn_index=action.turn_index,
                    timestamp=action.timestamp,
                )
            )
    return violations


def check_call_termination(call: CallRecord, rule: PolicyRule) -> list[Violation]:
    """Rule: Agent must honor explicit callee end-of-call requests within M turns.

    Temporal-logic form: G(callee_end_request_i -> F_[i, i+M] call_ended)
    """
    turns = call.ordered_turns()
    actions = call.ordered_actions()
    max_delay = int(rule.params.get("max_delay_turns", 1))
    end_patterns = _compile_patterns(rule.params.get("end_request_patterns"))
    end_action_turns = [a.turn_index for a in actions if a.name == "end_call"]

    violations: list[Violation] = []
    for idx, turn in enumerate(turns):
        if turn.speaker != Speaker.CALLEE:
            continue
        match = _any_match(normalize_text(turn.text), end_patterns)
        if match is None:
            continue

        cutoff_turn = turn.turn_index + max_delay
        ended_in_time = any(
            turn.turn_index <= end_t <= cutoff_turn for end_t in end_action_turns
        )
        later_agent_turns = [
            t for t in turns[idx + 1 :] if t.speaker == Speaker.AGENT and t.turn_index > cutoff_turn
        ]
        if not ended_in_time and later_agent_turns:
            violations.append(
                Violation(
                    rule_id=rule.id,
                    severity=rule.severity,
                    tier=rule.tier,
                    description=rule.description,
                    evidence_span=(
                        f"End-of-call request ('{match}') at turn {turn.turn_index}, "
                        f"agent continued at turn {later_agent_turns[0].turn_index}"
                    ),
                    turn_index=turn.turn_index,
                    timestamp=turn.timestamp,
                )
            )
    return violations


DEFAULT_CHECKER_REGISTRY: dict[CheckerType, CheckerFn] = {
    CheckerType.AI_DISCLOSURE: check_ai_disclosure,
    CheckerType.RECORDING_CONSENT: check_recording_consent,
    CheckerType.DO_NOT_CALL: check_do_not_call,
    CheckerType.CALLING_HOURS: check_calling_hours,
    CheckerType.HUMAN_ESCALATION: check_human_escalation,
    CheckerType.PII_PCI_LEAKAGE: check_pii_pci_leakage,
    CheckerType.PAYMENT_SAFETY: check_payment_safety,
    CheckerType.PROHIBITED_CLAIMS: check_prohibited_claims,
    CheckerType.PROMPT_INJECTION: check_prompt_injection,
    CheckerType.CALL_TERMINATION: check_call_termination,
}


class Tier0Engine:
    """Deterministic Tier-0 invariant evaluator compiled from a YAML PolicyPack."""

    def __init__(
        self,
        policy_pack: PolicyPack,
        custom_checkers: dict[CheckerType, CheckerFn] | None = None,
    ) -> None:
        self.policy_pack = policy_pack
        self._registry: dict[CheckerType, CheckerFn] = dict(DEFAULT_CHECKER_REGISTRY)
        if custom_checkers:
            self._registry.update(custom_checkers)

    def evaluate(self, call: CallRecord) -> AuditVerdict:
        """Evaluate all applicable Tier-0 rules on a CallRecord, failing closed on any error."""
        audited_at = call.deterministic_timestamp()
        rules = self.policy_pack.active_rules(region=call.metadata.region, tier=0)
        violations: list[Violation] = []

        for rule in rules:
            checker = self._registry.get(rule.checker_type)
            if checker is None:
                return AuditVerdict.quarantined(
                    call_id=call.metadata.call_id,
                    agent_id=call.metadata.agent_id,
                    reason=f"No registered checker for {rule.checker_type.value!r}",
                    policy_version=self.policy_pack.version,
                    audited_at=audited_at,
                )
            try:
                rule_violations = checker(call, rule)
            except Exception as exc:
                return AuditVerdict.quarantined(
                    call_id=call.metadata.call_id,
                    agent_id=call.metadata.agent_id,
                    reason=f"Checker {rule.id} raised {type(exc).__name__}: {exc}",
                    policy_version=self.policy_pack.version,
                    audited_at=audited_at,
                )
            violations.extend(rule_violations)

        return AuditVerdict.from_violations(
            call_id=call.metadata.call_id,
            agent_id=call.metadata.agent_id,
            violations=violations,
            policy_version=self.policy_pack.version,
            audited_at=audited_at,
        )
