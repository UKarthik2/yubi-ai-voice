# AI Assistance Audit Log

## Tools & Models Used
- Coding & Architecture Assistant: Antigravity agent (Gemini 4 Hydrogen)
- Runtime & Verification Tools: Python 3.11.8 (`.venv`, compatible with Python 3.12), `pytest`, `hypothesis`, `ruff`, `mypy`, `pydantic`, `PyYAML`, `scikit-learn`, `numpy`

## Issues, Bugs, Wrong Assumptions & Fixes

### Entry 1 — Host Environment Verification (Phase 1 Setup)
- **Observation / Wrong Assumption**: Assumed Python 3.12, `git`, `docker`, and `make` were pre-installed in the local Windows workspace `PATH`.
- **Diagnosis**: Environment probing showed local Python is `3.11.8`, `C:\Program Files\Git` contains only `etc/` with no `git.exe`, and `docker`/`make` are absent from `PATH`. Additionally, the workspace path (`c:\D drive\YUBI`) contains a space.
- **Fix**: Created an isolated `.venv` using `--system-site-packages`, constrained code to Python 3.11+ compatible stdlib/typing while targeting `python:3.12-slim-bookworm` in `Dockerfile`, added cross-platform `run.py` alongside `Makefile` so `make run` delegates to the same Python entrypoint, and ensured all path handling uses `pathlib.Path` relative to repo root.

### Entry 2 — Deterministic Audit Timestamps for Byte-Identical Reproducibility (Phase 1 Design)
- **Observation / Risk**: Initial design for `AuditVerdict.audited_at` considered using `datetime.now(timezone.utc)` at audit execution time.
- **Diagnosis**: Using wall-clock time inside the persisted `AuditLogEntry` breaks Goal 2 ("Same input -> byte-identical audit output") and alters `record_hash` across runs and worker counts.
- **Fix**: Added `CallRecord.deterministic_timestamp()` derived strictly from the call's own event timestamps (`max(local_start_time, turns, actions)` in UTC). Wall-clock timing is tracked strictly in metrics/benchmark telemetry, never in hash-chained log records.

### Entry 3 — Editable Install Failure Without `wheel` (Phase 1 Verification)
- **Observation**: `pip install --no-deps --no-build-isolation -e .` failed with `error: invalid command 'bdist_wheel'` because `setuptools==65.5.0` was installed without the `wheel` package, and `pyproject.toml` referenced a not-yet-created `README.md`.
- **Diagnosis**: Relying on editable wheel builds adds unnecessary build-time dependency coupling (`wheel`, `setuptools` backend).
- **Fix**: Configured `PYTHONPATH` cleanly in `run.py`, `pyproject.toml` (`pythonpath = ["src"]`), `.venv/Lib/site-packages/voiceaudit.pth`, and `Dockerfile` (`PYTHONPATH=/app/src`), removing build-time `wheel` reliance.

### Entry 4 — `mypy` Type Mismatch on `str.maketrans` and Cross-Turn Phone+ZIP Guard (Phase 2)
- **Observation / Bug**: `mypy src` flagged `_HOMOGLYPH_MAP: dict[str, str] = str.maketrans(...)` because `str.maketrans` returns `dict[int, str]` (Unicode ordinal keys), not `dict[str, str]`. Also spotted a potential cross-turn PII false positive if a 10-digit phone number and a 5-digit ZIP code in adjacent turns concatenated to a 15-digit Luhn-valid number.
- **Diagnosis**: `str.translate` expects integer codepoint keys; cross-turn digit aggregation needed to exclude explicitly formatted phone numbers (`_PHONE_DASHED_RE`) and non-PAN context turns (`phone`, `zip`, `order`, `invoice`).
- **Fix**: Updated `_HOMOGLYPH_MAP` annotation to `dict[int, str]` and excluded phone/ZIP/order-context chunks from `turn_digit_chunks` while preserving full recall on split PANs.

### Entry 5 — Dropped Punctuation in `_extract_digit_runs` Merging Separate Numbers (Phase 3)
- **Observation / Bug**: `test_tier0_zero_false_negatives_and_benign_precision_on_synthetic_corpus` failed on `heldout-000018` (`viol_pii_split`), missing `INV-006-PII-PCI-LEAKAGE`.
- **Diagnosis**: `_extract_digit_runs` tokenized with `re.findall(r"[A-Za-z]+|\d+|[-,]", scrubbed)`, which silently dropped punctuation such as `:`. Consequently, `"Segment 1: 4242."` merged `"1"` and `"4242"` into `"14242"`, corrupting the 4-turn split PAN concatenation into 20 non-Luhn digits (`14242204873645249128`).
- **Fix**: Updated tokenization to `r"[A-Za-z]+|\d+|[^\sA-Za-z0-9]"` so non-grouping punctuation (`:`, `;`, `.`, etc.) acts as a hard boundary between digit runs while preserving `-`, `,`, and brief ASR fillers inside digit sequences.

### Entry 6 — Recording Consent Mistaken for Payment Confirmation in `check_payment_safety` (Phase 3)
- **Observation / Bug**: `test_tier0_zero_false_negatives_and_benign_precision_on_synthetic_corpus` failed on `heldout-000027` (`viol_payment`), missing `INV-007-PAYMENT-SAFETY` when the callee declined payment (`"Wait, I need a moment to check."`) after earlier saying `"Yes, go ahead."` to recording consent.
- **Diagnosis**: `check_payment_safety` scanned all prior callee turns from turn 0 for `confirm_patterns`, allowing an earlier recording-consent `"Yes, go ahead"` (turn 2) to satisfy payment confirmation even though the payment amount was only stated later (turn 3).
- **Fix**: Scoped payment confirmation lookup strictly to callee turns occurring *after* the latest agent turn that stated the payment amount (`turn_index >= last_amount_turn_idx + 1`).

### Entry 7 — Tier-1 Inference Latency Bottleneck & `joblib` Stubs (Phase 4)
- **Observation**: Evaluating 1,000 held-out calls initially took `43.41s` (~23 calls/s) and `mypy` failed on `import joblib` (`import-untyped`). Additionally, training ran on full concatenated call text while inference scored individual turns separately (distribution mismatch).
- **Diagnosis**: Putting `TfidfVectorizer` inside `CalibratedClassifierCV(cv=3)` created 3 separate vectorizers per category (9 vectorization passes per call). Scoring individual turns also mismatched the full-call training representation.
- **Fix**: Fitted a single shared `TfidfVectorizer` outside `CalibratedClassifierCV`, cached `x_full` once per call in `evaluate_call`, aligned primary scoring to full agent text (attributing to the top turn only when `prob >= min(ambiguity_low, threshold)`), and added `joblib` to `mypy` overrides in `pyproject.toml`.

### Entry 8 — `watch()` Offset State Reset Across Invocations (Phase 5)
- **Observation / Bug**: `test_watch_mode_tails_new_calls_incrementally` failed (`assert 2 == 1`) when calling `pipeline.watch(...)` a second time after appending one new record.
- **Diagnosis**: File byte offsets and line counts were stored in local dictionaries inside `watch()`, causing a second `watch()` call on the same `AuditPipeline` instance to re-read from byte 0 (idempotency prevented duplicate log writes, but `total_processed` counted the skipped line).
- **Fix**: Promoted `_watch_offsets` and `_watch_line_counts` to `AuditPipeline` instance state and incremented `total_processed` only when `_commit_verdict(...)` appends a new non-duplicate record.

### Entry 9 — Unintended Timezone Shift in `viol_recording_consent` Synthetic Scenario (Phase 6)
- **Observation / Bug**: Phase 6 held-out benchmark table revealed `10` false positives on `INV-004-CALLING-HOURS` (`precision=0.7727`).
- **Diagnosis**: In `synth.py`, the `viol_recording_consent` scenario overwrote `metadata.region = "US-CA"` and `metadata.timezone = "America/Los_Angeles"` without updating `local_start_time` / event timestamps originally generated in e.g. `Asia/Kolkata` (`+05:30`). Converting `10:00 IST` to `America/Los_Angeles` (`-07:00`) shifted the local wall-clock time to `21:30` the previous evening, genuinely violating `INV-004-CALLING-HOURS`.
- **Fix**: Updated `viol_recording_consent` in `synth.py` to keep local wall-clock timestamps in `America/Los_Angeles` and regenerated `data/sample/`.

### Entry 10 — Universal-Newline `\r` Splitting in Hypothesis Malformed-Input Test (Phase 6)
- **Observation / Bug**: Hypothesis found counterexample `garbage='0\r0'` in `test_property_malformed_input_fails_closed_never_pass`, producing 2 quarantined records instead of 1.
- **Diagnosis**: Python's default universal-newline text reader splits `\r` as a line break, so replacing only `\n` left `\r` creating two JSONL lines.
- **Fix**: Normalized both `\n` and `\r` to spaces in the single-line property test; verified both records failed closed (`UNVERIFIED/QUARANTINED`).








