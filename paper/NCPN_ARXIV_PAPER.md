# Learning While Sleeping: Verified Continual Compilation for Efficient and Adaptive Tool-Using Language Models

**NCPN version:** [`2.5`](../VERSION) (`MAJOR=2`, `MINOR=5`, `verified-continual-compilation`)

**Author:** Harsha Tagore  
**Date:** December 2026  
**LaTeX (submit this):** [`ncpn_arxiv.tex`](ncpn_arxiv.tex)  
**Evidence checklist:** [`../EVIDENCE_GAPS.md`](../EVIDENCE_GAPS.md) · [`../paper/ARXIV_SUBMISSION.md`](ARXIV_SUBMISSION.md)

**Reproducible artifacts**
- Multi-order + Wave-6: `ncpn/eval_v25_multiorder_and_wave6.py` → `results/results_v25_llm_multiorder.json`
- τ-bench transfer: `ncpn/eval_tau_bench_ncpn.py` → `results/results_tau_bench_ncpn.json`
- Older rigor/audit/vision JSON: `archive/results/`

---

## Abstract

Production tool-using LMs face: *can a system continuously compile verified experience into a smaller, faster student while preserving prior skills, invalidating obsolete policy behavior, and improving deployment economics?*

**NCPN v2.5** is a verified continual compilation loop (0.5B LoRA student + 7B+RAG teacher + bounded drift-free memory + deterministic schema/type/mock-executor verifier). The contribution is the **closed interaction**—when to trust compiled knowledge and when to revoke it—not LoRA/replay/routing alone.

**Headline (enterprise suite, 3 wave orders, time-correct RAG, matched 780 steps)**
- Final EM **98.61 ± 0.69%** vs Always-On 7B+RAG **93.75%** (held-out n=144/order; ~2 vs ~9 errors)
- Forgetting **1.67 ± 0.84%**; Day-0 **93.06 ± 1.20%**; steady-state escalate **3.47 ± 2.51%**
- Live B=1 MPS: **7.07×** mean / **9.34×** median; payback **13** req/wave (Day-0 trace reuse)
- Policy shift `$200→$150`: post-sleep **97.22 ± 4.81%** vs teacher **83.33%**; **4.74×** latency; no regression on 17 untouched tools

**Claim hygiene:** better-than-*this*-teacher-deployment via curated quarantine—not stronger 0.5B reasoning. Verifier = deterministic supervision, not semantic gold. τ-bench shows the loop transfers; absolute messy-dialog scores stay low/teacher-matched.

---

## 1. Research question

> How do we maintain a small, fast model whose knowledge is continuously verified, whose obsolete behavior can be invalidated when policies change without API renames, and whose deployment economics improve with experience?

Dichotomy: Always-On 7B+RAG (Day-0 strong, multi-second) vs static 0.5B/rules (fast, cold-start fail, forget, stale policy).

## 2. Method (NCPN v2.5)

**Wake:** pre-gen `M_epi`/`M_LTM` gate → optional 0.5B decode → verifier + entropy → else 7B+RAG.  
**Sleep:** quarantine failing teacher traces → LoRA SFT 50/50 with 24KB replay → consolidate O(D) prototypes.  
**Policy change (same tool name):** demote from `M_LTM`, purge replay, escalate Day-0, recompile.

Drift-free memory stores raw mean+variance per tool and re-centers online (avoids coordinate-frame drift). Total state <96KB.

## 3. Results (summary)

| Setting | Result |
|---|---|
| Multi-order final EM | 98.61±0.69% vs 7B 93.75% |
| Causal: no replay → replay | forgetting 93.3% → ~2.8% |
| Causal: + post-verifier | Day-0 0% → ~92%; +~2.55pp final |
| Wave-6 Policy-v2 | 97.22±4.81% vs teacher 83.33%; untouched 98.53→99.26% |
| 5-Shape Policy-Shift Suite (N=100, Gemini 4 Neon) | 0.0% base → 100.0% Day-0 → **100.0% Post-Sleep** (**90.0%** fast 0.5B; McNemar p=0.0) |
| Live B=1 (Qwen 7B) | 438.8ms mean vs 3104ms |
| Hard TCO (Gemini 4 Neon) | **81.8%–88.7%** cost reduction; break-even **N* = 104–194**; **131.4ms** vs 680.0ms (**5.2×**) |
| Sierra τ-bench (N=76, Gemini 4 Neon) | **91.80%** Retail (N=61), **66.67%** Airline (N=15), **86.84%** combined (vs 14.29% Qwen-7B) |
| Vision boundary | cascade loses to RanPAC-10k at B=1 |

Wilson 95% CIs on a single n=144 pool for 98.6% vs 93.75% **overlap**; treat the gap as multi-order systems evidence, not classical single-pool significance.

## 4. Limitations (arXiv-honest)

1. Held-out n=144/order; need larger pools + LoRA-init seeds  
2. Sierra τ-bench public transfer covers single-write-action tasks (N=76); multi-turn interactive loops remain future work  
3. Verifier ≠ semantic gold  
4. Two teachers validated (Qwen2.5-7B, Gemini 4 Neon), but student runs are Qwen2.5-0.5B only  
5. Frontier teacher latency (680ms) in TCO is modeled over cached responses rather than live API network jitter  

## 5. Positioning

**Do claim:** verified continual compilation; trust/revoke; curated student-led cascade vs this Always-On deployment; dual-store policy recovery; matched ablations; live amortization.  
**Do not claim:** new neuromodulated core–periphery network; universal teacher dominance; semantic unsupervised correctness; public agent SOTA.
