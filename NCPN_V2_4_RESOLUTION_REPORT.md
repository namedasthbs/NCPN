# NCPN v2.4 Resolution Report: Acting on the 10 Critical Findings

**Date:** 7 December 2026  
**Triggered by:** [NCPN_V2_3_CRITICAL_REVIEW.md](NCPN_V2_3_CRITICAL_REVIEW.md)  
**Reproducible Artifacts:**
- Vision Rigor & Causal Sleep Suite: [ncpn/eval_v24_vision_rigor.py](ncpn/eval_v24_vision_rigor.py) → [results_v24_vision_rigor.json](results_v24_vision_rigor.json)
- Strict Verifier, Complete-Output Baselines & Stress Suite: [ncpn/llm_skill_verifier.py](ncpn/llm_skill_verifier.py), [ncpn/eval_v24_llm_audit_and_baselines.py](ncpn/eval_v24_llm_audit_and_baselines.py) → [results_v24_llm_audit.json](results_v24_llm_audit.json)
- Time-Correct `7B+RAG` Snapshots: [ncpn/generate_7b_v24_snapshots.py](ncpn/generate_7b_v24_snapshots.py) → `data/llm_7b_time_correct_v24.json`
- Compute-Matched LLM Attribution & Live Serving Suite: [ncpn/eval_v24_llm_rigor.py](ncpn/eval_v24_llm_rigor.py) → [results_v24_llm_rigor.json](results_v24_llm_rigor.json)

---

## Executive Summary

We acted directly on all **10 critical findings** from the v2.3 review across both the Vision (`Split-CIFAR-100 CLIP ViT-B/32`) and Language (`Qwen2.5-0.5B <-> Qwen2.5-7B-Instruct+RAG`) tracks. The new experiments resolved the methodological confounds, caught and fixed three real code bugs (non-mergeable SLDA, coordinate-frame drift in bounded `M_LTM`, and lax JSON/type grading), and surfaced **four sharp scientific verdicts**:

1. **Strict Zero-Ground-Truth Verification Made NCPN-LLM Beat Its Own 7B Teacher (`95.83%` vs `93.75%`):**  
   Quarantining **27 invalid `7B+RAG` training traces** (100% caught via schema + deterministic mock-executor checks with zero ground-truth peeking) boosted Wave 5 student accuracy to `100.0%` (vs `79.17%` for Always-On `7B+RAG`) and raised overall strict exact match to **`95.83%` (`138/144`)**, with **`99.31%` Avg Incremental EM** and **`7.07×` real measured live B=1 speedup** (`438.8 ms` mean / `332.4 ms` p50 / `367.0 ms` p95 vs `3,104.2 ms` live `7B+RAG`).
2. **Causal Attribution Isolated What Replay Buys vs What NCPN's Gate Buys:**  
   At identical compute (`780` steps, `seed=42`, `23.7 KB` global replay cap, verified traces), plain **Replay-Only LoRA** already cuts forgetting from `93.33%` → **`7.50%`** (`93.05%` final EM). Adding **Post-Gen Verifier + Entropy** recovers Day-0 (`0%` → **`93.05%`** time-correct) and raises final EM to **`95.83%`** at `3.47%` escalation. Adding **Pre-Gen Bounded `M_LTM / M_epi`** eliminates wasted `0.5B` passes on Day-0 novel waves and enables **versioned policy invalidation** (`100.0%` EM, `0` stale errors on `$200 -> $150` policy shift).
3. **Practitioner Baseline Reality Check (`SLDA + 140 LOC Regex/Rules`):**  
   On the original template test set (`144` queries), `SLDA + Regex/Rules` scores **`100.00%` in `0.01 ms/query`**, disproving the earlier *"static methods provably get 0%"* claim for rigid templates. However, on the **Hard Stress Suite**, it collapses to **`16.7%`** on unseen paraphrases/boundaries, **`25.0%`** (`6/8` silent stale errors) on a `$200 -> $150` policy shift, and **`0.0%`** on out-of-scope no-call queries — whereas `NCPN-LLM v2.4` scores **`66.67%`**, **`100.0%` (`0` stale errors)**, and **`100.0%`** respectively.
4. **Vision Track Honest Verdict (Where NCPN Does *Not* Win):**  
   - **Mergeable Chan/Welford SLDA** is an unambiguous fix (`<1e-15` relative error vs one-pass; **`+13.74 pp`** recovered on a 5-chunk recurring shifted stream: `74.21%` vs v2.3's `60.47%`).
   - **Online budget-controlled standardized margin gating** fixes v2.3's `20% -> 66.9%` drift and beats `RanPAC-4096` (`78.39%` vs `77.88%`) at `25%` budget (`+2.65 pp` over Random Routing). However, Task-0-fitted Expected-Benefit routing *lost* to simple margin gating (`76.05%` vs `78.39%`) due to too few Task-0 error pairs.
   - **Zero-exemplar Gaussian Cholesky Sleep Distillation** beat all three controls (`74.53%` vs `74.35%` No-Sleep, `74.05%` Labels-Only, `54.50%` Shuffled-Teacher), but **`+0.18 pp` is too small to close the gap to RanPAC-10k (`79.81%`)** because unimodal Gaussian dreams erase multimodal CLIP structure.
   - **Interactive Vision Latency (`B=1`, `B=32`):** Python compaction overhead makes the 25% cascade *slower* than dense `RanPAC-10k` at `B=1` (`0.368 vs 0.245 ms`) and `B=32` (`1.146 vs 0.551 ms`); the `2.0×` speedup only materializes at large batch sizes (`B=2048`: `5.88 vs 11.72 ms`).

---

## Finding-by-Finding Resolution Matrix

### Vision Track (`Split-CIFAR-100 CLIP ViT-B/32`, 3 Seeds)

| # | Critical Finding (v2.3) | Action Taken (v2.4) | Empirical Outcome |
| :-: | :--- | :--- | :--- |
| **1** | Mixed-seed CIFAR comparison & test-set threshold sweeping | Evaluated identical SLDA, RanPAC-4096, RanPAC-10k, and dense-fused weights on the exact same 3 seeds with zero test-label calibration | Same-seed 3-seed means: `SLDA 74.35±0.03%`, `RanPAC-4096 77.88±0.16%`, `RanPAC-10k 79.81±0.12%`, `Dense Fused 79.59±0.16%`. Margin cascade: `78.39%` @25% (`-1.41 pp` vs 10k, `+0.51 pp` vs 4096), `79.19%` @35% (`-0.62 pp`), `79.48%` @50% (`-0.33 pp`). Honest trade-off, not strict dominance over 10k. |
| **2** | Unreliable gate budget (`20%` target drifted to `66.9% / 29.9% / 20.3%`) | Built unlabeled budget-controlled standardized margin gate & tested Task-0 Expected-Benefit logistic router vs Random Routing | Budget-controlled margin gate holds exact `15/25/35/50%` budgets across all 3 seeds and beats Random Routing by `+2.07` to `+2.88 pp`. **Negative result:** Expected-Benefit router fitted on 10-class Task 0 val overfit (`76.05%` vs `78.39%` @25%) due to scarce error pairs; keep parameter-free standardized margin. |
| **3** | Vision fast path never learned from slow path | Implemented exemplar-free Full-Cov Cholesky dreaming (`SLDA + Low-Rank Residual`, `0.63 MB`) distilling RanPAC-10k soft logits; ran 4 causal controls | `NCPN-v2.4 Distill` (`74.53±0.10%`) beat `No-Sleep` (`74.35%`), `Labels-Only` (`74.05%`), and `Shuffled-Teacher` (`54.50%`), confirming real causal signal. **Honest limit:** `+0.18 pp` is too small to justify the residual because Gaussian dreams cannot capture multimodal CLIP geometry. |
| **4** | Non-mergeable SLDA overwrote class means & dropped between-batch scatter | Implemented exact Chan/Welford `MergeableSLDA` + unit test + 5-chunk recurring shifted stream | Unit test passed to machine precision (`mean_err=9.9e-17`, `scatter_err=1.1e-15`, `W_err=0.0`). On recurring 5-chunk stream, v2.4 holds exact **`74.21%`** while v2.3 collapsed to **`60.47%`** (**`+13.74 pp`** recovered). |
| **10a** | Vision latency measured only on task-ordered `B=2048` prefix | Benchmarked shuffled `B=1`, `B=32`, and `B=2048` on CPU | `B=1`: `v24_cascade_25pct = 0.368 ms` vs `RanPAC-10k = 0.245 ms` (slower!). `B=32`: `1.146` vs `0.551 ms` (slower!). `B=2048`: `5.876` vs `11.719 ms` (`2.0×` faster). Confirms LLM serving—not embedding classification—is the real interactive domain for NCPN. |

### Language Track (`Qwen2.5-0.5B <-> Qwen2.5-7B-Instruct + RAG`, Apple Silicon MPS)

| # | Critical Finding (v2.3) | Action Taken (v2.4) | Empirical Outcome |
| :-: | :--- | :--- | :--- |
| **5** | Day-0 eval reused `t=5` teacher test answers (future-document access) | Audited all 144 queries (`89/144` changed Top-2 docs!) and generated true time-correct `0..t` `7B+RAG` snapshots in `data/llm_7b_time_correct_v24.json` | Wave 0 rose `95.83% -> 100.0%`; Wave 3 dropped `95.83% -> 87.50%`. True time-correct Day-0 `7B+RAG` Strict EM = **`93.05%`** (all 6 waves) / **`91.67%`** (waves 1–5). |
| **6** | Strawman `0%` static baselines & misnamed RouteLLM | Built real `SLDA + 140 LOC Regex/Rule Engine` complete-output baseline AND `Qwen2.5-0.5B + Top-2 RAG` (zero fine-tuning) | On original 144 templates: `SLDA+Regex = 100.00%` (`0.01 ms`), `0.5B+RAG = 57.64%`. On Hard Stress Suite: `SLDA+Regex` collapses to **`16.7%`** (paraphrases), **`25.0%`** (policy v2, 6/8 stale), **`0.0%`** (no-call). |
| **7** | Confounded forgetting comparison (660 vs 840 steps, different seeds, gold tool labels in `M_LTM`) | Ran compute-matched `780`-step (`130/wave`, `seed=42`) paired suite using **strictly teacher-predicted tool names** in `M_LTM` and identical `23.7 KB` global replay | `Seq-LoRA (780s)`: `16.67%` EM, `93.33%` forget. `Replay-Only (780s, 24KB)`: **`93.05%`** EM, **`7.50%`** forget, `0%` Day-0. `Replay + Post-Verifier/Ent`: **`95.83%`** EM, `5.0%` forget, `93.05%` Day-0. `Full NCPN-v2.4`: **`95.83%`** EM, `99.31%` AvgInc, `5.0%` forget, `93.05%` Day-0 (`3.47%` final esc). |
| **2b & 4b** | Blind e-commerce gate (`6/24` missed at `0%` esc), unbounded per-tool replay & raw cluster hoarding in `M_LTM` | Added Post-Gen Schema + Mock-Executor Gate, global `24 KB` byte-capped replay reservoir (`23.7 KB` actual), and drift-free `O(D)` raw-mean/var `M_LTM` (`71.8 KB` total; caught & fixed online-centering drift bug!) | Wave 0 ecom final EM rose `75.0% -> 79.17%` (with `8.33%` escalation catching rule-violating calls; 5 remaining errors are rule-consistent slot extractions). Total memory strictly bounded to **`95.5 KB`**. |
| **8** | Same templates/rules in train & test; no boundary, no-call, or policy-change tests | Authored Hard Stress Suite (`12` unseen paraphrases/boundaries, `8` Wave-0 `$200->$150` policy-v2 shift, `4` out-of-scope no-call) + versioned tool invalidation | **Paraphrase+Boundary:** `Replay-Only 0.0%`, `SLDA+Regex 16.7%`, **`NCPN-v2.4 66.67%`** (= `7B+RAG`). **Policy v2 (`$200->$150`):** `Replay-Only 25.0% (6 stale)`, `SLDA+Regex 25.0% (6 stale)`, **`NCPN-v2.4 100.0% (0 stale)`**. **No-Call:** `Replay-Only 0.0%`, `SLDA+Regex 0.0%`, **`NCPN-v2.4 100.0%`**. |
| **9** | Lax parser/grader (`1.0 == 1`, extra top-level keys, trailing 2nd call) & unverified teacher traces | Built `verify_and_grade_strict()` + 10-case fault-injection test; quarantined invalid teacher traces before training & retained RAW completions | Fault-injection test: **`10/10` passed (`0` false accepts, `0` false rejects)**. Quarantined **`27/432`** poisoned `7B+RAG` training traces (zero ground truth!), lifting clean Wave 5 student accuracy to `100.0%` and overall EM to **`95.83%`** (`+2.08 pp` above unverified `7B+RAG`). |
| **10b** | Simulated latency from isolated stage means & missing payback economics | Built real early-exit `serve_live_single_request()` timed sequentially over all `144` B=1 MPS queries + live end-to-end `7B+RAG+Verify` (`3,104.2 ms`) | **Real Live B=1 Latency:** Mean **`438.8 ms`** (**`7.07×`** speedup), p50 **`332.4 ms`** (**`9.34×`**), p95 **`367.0 ms`**. **Payback Break-Even/Wave:** **`13` reqs** (reusing Day-0 waking traces) or **`97` reqs** (offline trace collection). |

---

## Clean Headline Numbers (v2.4 Verified)

### Compute-Matched LLM Attribution (`780` Steps, `Seed=42`, Strict Verifier, Time-Correct Day-0)

| System | Final Strict EM | Avg Inc EM | Forgetting | True Day-0 (6w / 1–5) | Final Esc | Stress: Paraphrase / Policy-v2 / No-Call |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SLDA + 140 LOC Regex/Rules` | **`100.00%`** | — | `0.00%` | — (code deploy) | `0.00%` | `16.7%` / `25.0%` (`6` stale) / `0.0%` |
| `Qwen2.5-0.5B + Top-2 RAG` (0 train) | `57.64%` | — | `0.00%` | — | `0.00%` | — |
| `Always-On 7B+RAG` (Time-Correct) | `93.75%` | — | `0.00%` | `93.05%` / `91.67%` | `100.00%` | `66.7%` / `100.0%` / `100.0%` |
| `1. Sequential LoRA` (780s, 0 Rep) | `16.67%` | `36.62%` | `93.33%` | `0.00%` / `0.00%` | `0.00%` | — |
| `2. Replay-Only LoRA` (780s, 24 KB) | `93.05%` | `90.28%` | `7.50%` | `0.00%` / `0.00%` | `0.00%` | `0.0%` / `25.0%` (`6` stale) / `0.0%` |
| `3. Replay + Post-Verifier/Ent Gate` | **`95.83%`** | **`99.31%`** | `5.00%` | `93.05%` / `91.67%` | `3.47%` | — |
| **`4. NCPN-LLM v2.4 (Full Bounded)`** | **`95.83%`** | **`99.31%`** | **`5.00%`** | **`93.05%` / `91.67%`** | **`3.47%`** | **`66.7%` / `100.0%` (`0` stale) / `100.0%`** |

### Remaining Honest Open Items for v2.5 / Publication
1. **Multi-Seed / Multi-Order LLM Variance & External Public Benchmark:** The LLM suite is still 1 synthetic dataset seed + 1 wave order; next step is 3 random wave orders plus an externally authored benchmark (e.g., BFCL / ToolBench).
2. **Rule-Consistent Slot-Extraction Errors:** On Wave 0 e-commerce, `5/24` queries still produced schema-valid, rule-consistent JSON with a mis-extracted slot (`79.17%`), because a stateless business-rule verifier cannot verify whether `"damaged"` vs `"wrong_item"` matches the natural-language prompt. Lightweight input-argument grounding checks (e.g., checking that extracted IDs/numbers appear in the query) would catch part of that tail.
3. **Post-Shift Sleep Recompilation:** We verified Day-0 policy-v2 invalidation & recovery (`100.0%`, `0` stale errors); the next natural step is running a Wave-6 sleep cycle on verified v2 traces to confirm that `issue_refund` re-amortizes back to fast `0.5B` without regressing Waves 1–5.
