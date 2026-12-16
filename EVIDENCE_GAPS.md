# Evidence Gaps Checklist (NCPN v2.5 → Strong arXiv / Conference)

> Version source of truth: [`VERSION`](VERSION) (`MAJOR=2`, `MINOR=5`).

**Purpose:** Map P0/P1 evidence needs against what the repo already has, what automated checks just verified, and what is still missing before strongest claims are safe.

**Audit artifact:** `data/evidence_gap_audit.json` (generated 2026-12-08)  
**Primary result artifacts:** `results/results_v25_llm_multiorder.json`, `results/results_tau_bench_ncpn.json` (current); older dumps under `archive/results/`

**Status legend**
- ✅ Done / sufficient for honest arXiv with caveats
- 🟡 Partial — present but too thin for strongest claim wording
- ❌ Missing — needed before conference-strength claims

---

## Central thesis (keep this as the claim spine)

> Can a tool-using LM **continuously compile verified experience** into a smaller student while preserving prior skills, **invalidating obsolete policy behavior**, and improving deployment economics?

Do **not** center LoRA / replay / speed alone.

---

## P0 — Essential

### P0.1 Repeated seeds & confidence intervals
| Item | Status | Repo evidence | Gap |
|---|---|---|---|
| Multi-order means ± std | ✅ | `results_v25_llm_multiorder.json` seeds **101/202/303** | — |
| Wave-6 means ± std over 3 orders | ✅ | same file `summary_3orders.wave6_policy_v2` | — |
| Independent **LoRA init** seeds on fixed order | 🟡 | Order permutations only; canonical rigor is single seed 42 | Add ≥3 train seeds on fixed order |
| Per-comparison CIs / significance | 🟡 / ❌ | Wilson 95% on n=144: NCPN **[95.1, 99.6]%** vs 7B **[88.5, 96.7]%** — **intervals overlap** | Do not claim statistically separated +4.86 pp from n=144 alone; report order-level paired deltas + larger n |

**Check run:** PASS for 3 order seeds present; FAIL/GAP for sample-size adequacy of headline EM.

### P0.2 Expand independent evaluation set
| Item | Status | Repo evidence | Gap |
|---|---|---|---|
| Enterprise held-out | 🟡 | **144** test (24/wave × 6); train **432** | Scale test set (or external benchmark) — 98.61% ≈ **2 errors / 144** |
| Hard stress | 🟡 | paraphrase 12 + policy 8 + no-call 4 | Still tiny |
| Public / messy transfer | 🟡 | τ-bench retail closed loop + messy human **N=28** (`results_tau_bench_ncpn.json`) | Absolute messy transfer weak (**14.29%** NCPN = 7B); useful as transfer demo, not SOTA claim |
| BFCL / ToolBench / etc. | ❌ | Not in results | Optional for arXiv; near-required for top venue |

**Check run:** train/test **query** overlap = 0 (PASS). Entity-token overlap only `SEV-2` (severity enum, not ID leakage) — treat as PASS with note.

### P0.3 Strengthen teacher baselines
| Item | Status | Repo evidence | Gap |
|---|---|---|---|
| Time-correct Day-0 RAG | ✅ | `data/llm_7b_time_correct_v24.json`, audit **89/144** Day-0 retrieval changes vs t=5 | Keep prominent in paper |
| Same docs / policy ν as student path | ✅ | Shared caches + matched verifier | Document explicitly in method |
| Teacher + same verifier at eval | ✅ | Always-On 7B+RAG graded with same strict EM | — |
| Stronger teachers / decoding / RAG variants | 🟡 | Single `Qwen2.5-7B-Instruct`, Top-2 RAG | Add at least one stronger retrieval or temp/decoding control before “beats the teacher” is absolute |

### P0.4 Related-work differentiation
| Item | Status | Repo evidence | Gap |
|---|---|---|---|
| Related Work section | ✅ | `paper/ncpn_arxiv.tex` (FrugalGPT, RouteLLM, replay, O-LoRA, SLDA, RanPAC) | — |
| Tool-agent / compilation / speculative / τ-bench citations | 🟡 | Missing suggested: ToolBench, BFCL, Gorilla, AgentBench, τ-bench, speculative decoding, self-distillation | Expand before submission |
| Thesis vs PEFT framing | 🟡 | Still titled/branded NCPN neuromorphic-adjacent in places | Reposition to **verified continual compilation** |

---

## P1 — Very high / high

### P1.1 Multiple policy-shift experiments
| Item | Status | Repo evidence | Gap |
|---|---|---|---|
| Threshold decrease same tool name | ✅ | Enterprise `issue_refund` **$200→$150** (3 orders) | — |
| Different domain / rule shape | 🟡 | τ-bench `cancel_pending_order` **>$1000 → transfer_to_human** | τ Wave-6 re-amortization weaker than enterprise; report honestly |
| Threshold **increase** | ❌ | Not present | Add |
| Rule reversal / permission removal / required-arg change | ❌ | Not present | Add |
| Multi-tool simultaneous policy migrate | ❌ | Not present (code mentions only single-tool invalidation) | Add |

**Check run:** FAIL/GAP — only 2 patterns found.

### P1.2 Quarantine precision / recall
| Item | Status | Repo evidence | Gap |
|---|---|---|---|
| Adversarial fault injection | ✅ | `run_verifier_fault_injection_test` **10/10**, FA=0 FR=0 (`results_v24_llm_audit.json`) | Re-run in CI |
| Quarantine vs **gold EM** (waves 0–5 train) | ✅ *(suite-specific)* | **P=1.0 R=1.0** (27 TP, 0 FP, 0 FN keep-wrong) on `llm_7b_teacher_cache.json` | State clearly this is **schema/type/rule** supervision aligning with gold on this suite |
| Wave-6 train quarantine vs gold | ✅ *(suite-specific)* | **P=1.0 R=1.0** (7 TP / 29 TN) | Same caveat |
| Semantic slot grounding beyond rules | ❌ | No dedicated “rule-OK but wrong entity/amount” trap set with reported FN rate | Add adversarial semantic suite; do **not** equate zero-gold with zero correctness supervision |

**Check run:** PASS fault injection; PASS quarantine↔gold on current synthetic traces; GAP on semantic-only errors.

### P1.3 Full latency & cost accounting
| Item | Status | Repo evidence | Gap |
|---|---|---|---|
| Live sequential B=1 E2E | ✅ | 144 reqs: mean **438.8 ms**, **7.07×** vs 3104 ms; Wave-6 **4.74×** | — |
| Warmup present in eval path | ✅ | `warmup` in `eval_v24_llm_rigor.py` | Mention in paper |
| Token accounting / $/token break-even | 🟡 / ❌ | Payback in **requests** (13 / 97); `avg_prompt_tokens` in teacher cache | Add tokens in/out + hardware + no-batching disclosure; optional cloud $ model |
| Hardware disclosure | 🟡 | Apple Silicon MPS in text | Standardize table: device, precision, batch=1, include verify cost |

**Check run:** PASS live B=1 measured; FAIL/GAP token accounting.

### P1.4 Factorial ablation (causal)
| Cell | Status | Where |
|---|---|---|
| Sequential LoRA (0 replay) | ✅ | `results_v24_llm_rigor.json` |
| Replay-only | ✅ | rigor + multiorder |
| Replay + post-verifier/entropy | ✅ | rigor + multiorder |
| Full NCPN (pre-gen gate + LTM) | ✅ | rigor + multiorder |
| Unquarantined vs quarantined | ✅ | τ-bench `replay_only_unquarantined` vs quarantined |
| Policy invalidation + sleep | ✅ | Wave-6 in multiorder + τ |
| Full factorial × seeds × **many** policy shifts | 🟡 | Partial ladder, not complete grid | Extend with P1.1 patterns |

---

## P2 — Useful (not blocking arXiv)

| Item | Status | Notes |
|---|---|---|
| Second model family (e.g. Llama 1B↔8B) | ❌ | Qwen-only |
| Additional tool-agent domains | 🟡 | Enterprise synthetic + τ-bench retail |
| Vision boundary suite | ✅ | Honest negative in paper / `results_v24_vision_rigor.json` |

---

## Automated checks just run (2026-12-08)

| Check | Result |
|---|---|
| Verifier fault injection (10 cases) | **PASS** (0 FA, 0 FR) |
| Train/test query disjoint (enterprise) | **PASS** (432 / 144, overlap 0) |
| Stress vs train query disjoint | **PASS** (24 stress, overlap 0) |
| Time-correct teacher snapshots on disk | **PASS** |
| Quarantine vs gold EM (train 432) | **PASS** P=R=1.0 on this suite |
| Quarantine vs gold EM (wave6 train 36) | **PASS** P=R=1.0 on this suite |
| 3 wave-order seeds | **PASS** |
| Headline n=144 power for +4.86 pp | **GAP** (Wilson CIs overlap) |
| Multi policy-shift patterns | **GAP** (2 patterns only) |
| Latency token accounting | **GAP** |
| Expanded external eval / 2nd family | **GAP** |

Machine-readable: `data/evidence_gap_audit.json`.

---

## Claim hygiene (what you may / may not say today)

**Supported (with caveats)**
- Verified continual compilation loop with compute-matched ablations.
- On this suite, student-led cascade **exceeds this Always-On 7B+RAG deployment** (multi-order mean 98.61 vs 93.75); quarantine removes 27/432 invalid teacher traces.
- Dual-store policy invalidation + short sleep recovers enterprise Policy-v2 with low regression on untouched tools (3-order means).
- Live B=1 amortization on MPS with request-level payback estimates.

**Not yet supported at strongest wording**
- “Statistically significant superiority over all teacher deployments” (n small; CIs overlap; one teacher config).
- “Zero gold labels ⇒ unsupervised correctness” (verifier is deterministic supervision).
- “General policy adaptability” (one main threshold-decrease pattern + one τ variant).
- “Strong public-benchmark agent SOTA” (τ messy transfer 14%).

---

## Recommended next experiments (priority order)

1. **P0** — Larger held-out set **or** report bootstrap/paired order tests; add 3 LoRA seeds on canonical order.  
2. **P0** — Expand Related Work + reposition title/abstract to verified continual compilation.  
3. **P1** — Policy suite: ↑ threshold, reverse rule, remove permission, change required arg, 2-tool simultaneous.  
4. **P1** — Semantic trap set: rule-valid JSON with wrong slots; report verifier FN rate.  
5. **P1** — Token-level latency/cost table.  
6. **P2** — Second model family / BFCL-style public split when aiming for conference.

---

## arXiv vs conference gate

| Target | Minimum bar |
|---|---|
| **arXiv tech report now** | Current results + honest limitations reflecting this checklist + claim hygiene |
| **Competitive ML/systems venue** | Close P0.1–P0.2 and P1.1–P1.2 at minimum; strengthen teacher baselines |
