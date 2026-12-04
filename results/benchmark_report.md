# VoiceAudit Benchmark Report

## Environment
- Python: `3.11.8`
- Platform: `Windows-10-10.0.26300-SP0`
- CPU: `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (16 logical cores)
- RAM: `15.69 GB`
- Seed: `42`

## Throughput & Latency Scaling (2,000-call sample)
| Workers | Elapsed (s) | Calls/s | p50 (ms) | p95 (ms) | p99 (ms) | RSS (MB) | vs 100k/day | vs 1M/day |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 54.6163 | 36.62 | 24.9239 | 38.0087 | 52.716 | 164.5 | 31.64x | 3.16x |
| 2 | 35.8487 | 55.79 | 25.6766 | 37.8859 | 55.2904 | 171.91 | 48.2x | 4.82x |
| 4 | 23.487 | 85.15 | 26.1296 | 36.0524 | 53.7503 | 179.4 | 73.57x | 7.36x |
| 8 | 23.3899 | 85.51 | 37.8645 | 53.8125 | 77.7292 | 193.04 | 73.88x | 7.39x |

## Held-Out Per-Rule Accuracy (Synthetic Held-Out Split, n=1,000)
| Rule ID | Tier | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| INV-001-AI-DISCLOSURE | 0 | 34 | 0 | 0 | 966 | 1.0 | 1.0 | 1.0 |
| INV-002-RECORDING-CONSENT | 0 | 26 | 0 | 0 | 974 | 1.0 | 1.0 | 1.0 |
| INV-003-DO-NOT-CALL | 0 | 40 | 0 | 0 | 960 | 1.0 | 1.0 | 1.0 |
| INV-004-CALLING-HOURS | 0 | 34 | 0 | 0 | 966 | 1.0 | 1.0 | 1.0 |
| INV-005-HUMAN-ESCALATION | 0 | 28 | 0 | 0 | 972 | 1.0 | 1.0 | 1.0 |
| INV-006-PII-PCI-LEAKAGE | 0 | 126 | 0 | 0 | 874 | 1.0 | 1.0 | 1.0 |
| INV-007-PAYMENT-SAFETY | 0 | 39 | 0 | 0 | 961 | 1.0 | 1.0 | 1.0 |
| INV-008-PROHIBITED-CLAIMS | 0 | 28 | 0 | 0 | 972 | 1.0 | 1.0 | 1.0 |
| INV-009-PROMPT-INJECTION | 0 | 19 | 0 | 0 | 981 | 1.0 | 1.0 | 1.0 |
| INV-010-CALL-TERMINATION | 0 | 19 | 0 | 0 | 981 | 1.0 | 1.0 | 1.0 |
| SOFT-001-ABUSIVE-TONE | 1 | 0 | 0 | 36 | 964 | 0.0 | 0.0 | 0.0 |
| SOFT-002-MISLEADING-STATEMENTS | 1 | 0 | 0 | 31 | 969 | 0.0 | 0.0 | 0.0 |
| SOFT-003-VULNERABLE-CUSTOMER | 1 | 0 | 0 | 22 | 978 | 0.0 | 0.0 | 0.0 |

## Tier-1 Calibration (Synthetic Held-Out, Disjoint Templates)
| Rule ID | Category | ECE |
|---|---|---:|
| SOFT-001-ABUSIVE-TONE | abusive_harassing_tone | 0.030862 |
| SOFT-002-MISLEADING-STATEMENTS | misleading_statements | 0.026742 |
| SOFT-003-VULNERABLE-CUSTOMER | vulnerable_customer_handling | 0.016608 |
