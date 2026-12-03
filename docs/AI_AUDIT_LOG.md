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


