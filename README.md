# VoiceAudit — AI Voice Agent Safety & Invariant Verification

`voiceaudit` is a deterministic, fail-closed safety auditing framework for autonomous voice agents designed for **100,000+ calls/day** (with 10x peak headroom). Hard regulatory and safety invariants are enforced by deterministic finite-state/temporal-logic checkers compiled from YAML policy-as-code, paired with calibrated Tier-1 ML detectors, an optional Tier-2 judge adapter, and a tamper-evident SHA-256 hash-chained audit log.

## Quickstart (One Command)

```bash
make run
```

Cross-platform Windows equivalent (same single code path):

```bash
python run.py run
```

This trains the seeded Tier-1 detectors on `data/sample/train_2k.jsonl`, audits `data/sample/sample_2k.jsonl` (2,000 calls, offline, `< 1 min`), verifies the hash-chained `results/audit_log.jsonl`, writes `results/violations_report.json`, `results/metrics.prom`, and `results/kill_switch_alerts.json`, and prints held-out Tier-1 metrics.

## Architecture

```mermaid
flowchart LR
    In["JSONL Call Stream / Watch Dir"] --> Ingest["Streaming Ingest (Fail-Closed)"]
    Ingest -->|Valid CallRecord| Shard["SHA-256(call_id) % N"]
    Ingest -->|Parse/Schema Error| Quar["UNVERIFIED/QUARANTINED"]
    Shard --> W["Bounded Queues + Worker Pool"]
    W --> T0["Tier 0: Deterministic FSM / LTL Engine (YAML)"]
    W --> T1["Tier 1: Normalized Matchers + Calibrated TF-IDF/LogReg"]
    T1 -->|Ambiguous Band Only| T2["Tier 2: JudgeAdapter / MockJudge (Off by Default)"]
    T0 --> Merge["Sequence Reorder + Idempotency"]
    T1 --> Merge
    T2 --> Merge
    Quar --> Merge
    Merge --> Log["Append-Only Hash-Chained JSONL (prev_hash -> record_hash)"]
    Merge --> Metrics["Prometheus metrics.prom + Sliding-Window Kill-Switch"]
```

## Commands

- `make run` / `python run.py run` — End-to-end sample audit, log verification, and held-out check.
- `make test` / `python run.py test` — Run all unit, Hypothesis property, and crash-recovery tests.
- `make bench` / `python run.py bench` — Run 1/2/4/8-worker scaling, memory, and held-out benchmarks (`results/benchmark_report.md`).
- `make lint` / `python run.py lint` — Run `ruff` and strict `mypy`.
- `make verify-log` / `python run.py verify-log results/audit_log.jsonl` — Verify hash-chain integrity.
- `python -m voiceaudit.cli watch --input <path> --policies policies/default_safety.yaml --out-dir results` — Continuous tailing mode.

## Repository Layout

- `policies/` — Declarative YAML policy packs (`default_safety.yaml`, `strict_apac.yaml`).
- `src/voiceaudit/` — Core modules (`models`, `policy`, `ingest`, `engine`, `detectors`, `judge`, `pipeline`, `auditlog`, `metrics`, `synth`, `bench`, `cli`).
- `tests/` — Phase 1–6 unit, golden-file, Hypothesis property, and crash-recovery tests.
- `benchmarks/` — Standalone scaling & accuracy benchmark runner.
- `data/sample/` — Seeded 2k sample, 2k train, and 1k disjoint held-out JSONL datasets.
- `docs/AI_AUDIT_LOG.md` — Chronological log of bugs caught, root causes, and fixes.

> **Docker note**: `Dockerfile` pins `python:3.12.8-slim-bookworm` and `requirements.lock`; container build/run has not yet been executed in this environment because `docker` is not installed on the local Windows host.
