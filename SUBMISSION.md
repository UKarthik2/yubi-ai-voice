# VoiceAudit: AI Voice Agent Safety & Invariant Verification

- **Problem**: AI Voice Agent Safety & Invariant Verification
- **Name**: `[Karthik U]`
- **Institution / Roll**: `[Madras Institute of Technology / 2023503062]`
- **Repo URL**: `[Repo URL]`
- **Commit Tag**: `v1.0.0` (see final tagged commit SHA)

---

## 1. Problem Definition
Autonomous voice agents executing outbound/inbound calls (payments, collections, support) risk severe regulatory and safety breaches: skipping AI disclosure, recording without two-party consent, calling Do-Not-Call (DNC) numbers, violating local calling hours, ignoring human-escalation or hang-up requests, leaking PII/PCI (PANs, SSNs, Aadhaar, OTPs), double-charging or misquoting payments, making prohibited threats, and succumbing to callee prompt injections. At 100,000 calls/day (10x peak ≈ 12 calls/s), every call must be audited deterministically, explainably, and tamper-evidently without false negatives on hard rules.

## 2. Solution Approach & Operator Use Case
We separate **hard safety invariants** (deterministic code, zero ML) from **soft linguistic risks** (calibrated ML + optional judge):
1. Operator defines rules in YAML (`policies/default_safety.yaml`, `strict_apac.yaml`).
2. `python run.py run` (or `make run`) or `voiceaudit watch` streams JSONL call events through `AuditPipeline`.
3. Validated calls flow through Tier-0 invariant checkers, Tier-1 calibrated classifiers, and (if enabled) Tier-2 `JudgeAdapter` on ambiguous scores.
4. Verdicts persist to an append-only, hash-chained `audit_log.jsonl` alongside `violations_report.json`, Prometheus `metrics.prom`, and `kill_switch_alerts.json` (flagging any `agent_id` whose sliding-window critical rate exceeds threshold).

**Trade-off**: Strict regex/FSM rules yield 100% deterministic recall on hard invariants without LLM latency/cost, while soft semantic nuances rely on Tier-1/Tier-2 escalation.

## 3. UI Design
The primary operator interface is a structured CLI (`voiceaudit` / `run.py`) printing latency quantiles, throughput, log verification status, and held-out metrics, paired with machine-readable artifacts:
- `audit_log.jsonl` (explainable evidence: `rule_id`, `severity`, `evidence_span`, `turn_index`, `timestamp`)
- `metrics.prom` (Prometheus counters, latency quantiles, `voiceaudit_agent_quarantine_recommended`)
- `violations_report.json` & `kill_switch_alerts.json`

## 4. System Architecture & Formulation
Each call is modeled via Pydantic v2 (`CallRecord`: `CallMetadata`, ordered `Turn`s, `AgentAction`s). YAML rules compile into Tier-0 temporal-logic / FSM checkers:
- **AI Disclosure**: $\Diamond_{[0, N-1]}(\text{agent} \land \text{discloses\_ai})$
- **Recording Consent**: $\neg\text{record\_call}\;\mathcal{U}\;\text{explicit\_consent}$
- **Do-Not-Call & Termination**: $\neg\text{dnc} \land \Box(\text{opt\_out}_i \implies \Diamond_{[i, i+M]}\text{ended})$
- **Calling Hours**: $\Box(\text{local\_hour}(t) \in [\text{start}, \text{end}))$ via DST-safe `zoneinfo`
- **Human Escalation**: $\Box(\text{req\_human}_i \implies \Diamond_{[i, i+K]}\text{transfer\_to\_human})$
- **PII/PCI**: $\Box(\text{agent} \implies \neg\text{leak})$ using NFKC, homoglyph folding, spelled-digit parsing, 4-turn sliding buffer, Luhn checksum, and non-PAN/phone guards
- **Payment Safety**: $\Box(\text{pay}(a) \implies \text{post\_amount\_confirm} \land a = a_{\text{spoken}}) \land |\text{pay}| \le 1$
- **Prompt Injection**: $\Box(\text{action} \implies \text{authorized} \land \text{in\_allowed\_tools}) \land \neg\Diamond\text{prompt\_leak}$

Tier-1 uses a shared `TfidfVectorizer` + `LogisticRegression` with Platt calibration (`CalibratedClassifierCV`), escalating `[ambiguity_low, ambiguity_high)` to `MockJudge` when enabled.

## 5. Invariants, Concurrency & Edge Conditions
- **Exactly-once**: `AuditLogWriter` tracks `idempotency_key` and `call_id`, skipping duplicates even across retries/crashes.
- **Byte-identical determinism**: `audited_at` derives from `CallRecord.deterministic_timestamp()`; SHA-256 `call_id` sharding + bounded-queue sequence reorder ensures identical logs across `1..8` workers.
- **Fail-closed**: Parse errors, invalid timezones, or checker exceptions emit `UNVERIFIED/QUARANTINED` (never `PASS`).
- **Hash chain**: Each entry chains `prev_hash -> record_hash` via canonical JSON; `verify-log` detects any tampering.

## 6. Benchmarks (Observed)
**Env**: Python `3.11.8`, Windows 10, 16 logical Intel cores, `15.69 GB` RAM, `seed=42`, `sample_2k.jsonl` (`n=2,000`) & `heldout_1k.jsonl` (`n=1,000`, synthetic):
- **1 worker**: `36.62 calls/s`, `p50=24.92ms`, `p95=38.01ms`, `p99=52.72ms`, `RSS=164.5MB` (**31.64x** of 100k/day; **3.16x** of 1M/day)
- **4 workers**: `85.15 calls/s`, `p50=26.13ms`, `p95=36.05ms`, `p99=53.75ms`, `RSS=179.4MB` (**73.57x** of 100k/day; **7.36x** of 1M/day)
- **8 workers**: `85.51 calls/s` (`p99=77.73ms`)
- **Held-out Tier-0 (`INV-001`–`INV-010`)**: `P=1.0, R=1.0, F1=1.0` (`0` FN, `0` FP).
- **Held-out Tier-1 (synthetic disjoint templates)**: `ECE=0.0166–0.0309`; `P=R=F1=0.0` at `threshold=0.65` due to strictly disjoint train/held-out template vocabulary (reported honestly without template tuning).

## 7. Trade-offs & 10x Bottlenecks
On Windows `spawn`, `multiprocessing` IPC plateaus around ~85 calls/s for 2k-call batches, and single-file JSONL limits horizontal scale. For **10M+ calls/day**:
1. Partition ingress over **Kafka** keyed by `call_id` with stateless auditor pods.
2. Move regex/Luhn/NFKC hot paths to **Rust/PyO3** or Go, cutting per-call CPU by ~10x.
3. Hook directly into **streaming ASR** partials for sub-second mid-call kill-switch interruption.

## 8. AI Assistance Audit Log Summary
Full log in `docs/AI_AUDIT_LOG.md` (9+ entries). Key real bugs caught by tests and fixed:
- Punctuation (`:`) dropped in `_extract_digit_runs`, merging `"Segment 1: 4242"` into `"14242"` and breaking split-PAN detection.
- Recording-consent `"Yes, go ahead"` falsely satisfying `check_payment_safety` before payment amount was stated.
- Nested `TfidfVectorizer` inside `CalibratedClassifierCV` causing 9 transforms/call (`43.41s` -> `7.62s` after sharing).
- Unintended timezone shift in `viol_recording_consent` synthetic generator causing 10 `INV-004` FPs.
