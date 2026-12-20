# arXiv Submission Package — NCPN v2.5

> Version source of truth: repo-root [`../VERSION`](../VERSION) (`MAJOR=2`, `MINOR=5`, release `verified-continual-compilation`).

## Submit these

| File | Role |
|---|---|
| [`ncpn_arxiv.tex`](ncpn_arxiv.tex) | **Primary manuscript** (single-file article) |
| [`NCPN_ARXIV_PAPER.md`](NCPN_ARXIV_PAPER.md) | Human-readable twin / README for the paper |
| [`../EVIDENCE_GAPS.md`](../EVIDENCE_GAPS.md) | Evidence / claim-hygiene checklist (optional ancillary) |

## Suggested arXiv metadata

- **Title:** Learning While Sleeping: Verified Continual Compilation for Efficient and Adaptive Tool-Using Language Models  
- **Primary category:** `cs.LG` (also consider `cs.AI`, `cs.CL`)  
- **Comments line (optional):** Systems preprint. Verified continual compilation for tool-using LMs; multi-order enterprise suite; 5-shape policy shifts; Sierra τ-bench transfer with Gemini teacher; hard token/dollar TCO.  
- **License:** Prefer **CC BY-NC-ND 4.0** (non-commercial, no derivatives) so others can read/cite the preprint without commercial reuse or silent rewrite of your text; keep code under the repo [`../LICENSE`](../LICENSE) (Research Non-Commercial + citation required).

## Abstract (paste-ready)

Production tool-using language models face a recurring operational question: can a system continuously compile verified experience into a smaller, faster student while preserving prior skills, invalidating obsolete policy behavior, and improving deployment economics? We study this with NCPN v2.5, a verified continual compilation loop pairing a sub-second LoRA student (Qwen2.5-0.5B) with a documentation-grounded teacher, a bounded drift-free skill memory gate, and a deterministic schema/type/mock-executor verifier. The contribution is the closed interaction—when to trust compiled knowledge and when to revoke it—not any single component. The loop is teacher-agnostic: we instantiate both a local Qwen2.5-7B-Instruct+RAG teacher and a blinded frontier teacher (gemini-4-neon). On a 6-wave enterprise suite across three random wave orders with time-correct Day-0 retrieval and compute-matched controls, the student-led cascade reaches 98.61±0.69% final exact match versus 93.75% for Always-On 7B+RAG, with 1.67±0.84% forgetting and 3.47±2.51% steady-state escalation. Live B=1 serving yields 7.07× mean latency reduction and a 13-request/wave compile payback. After a mid-stream policy shift under a stable tool name, dual-store invalidation plus a short sleep pass re-amortizes to 97.22±4.81% (vs 83.33% teacher) without regressing untouched tools. A broader 5-shape multi-domain policy-shift suite (N=100; threshold decrease/increase, rule reversal, schema change, multi-tool atomic migration) reaches 100.0% Day-0 and post-sleep accuracy with 90.0% fast 0.5B offload. Swapping only the teacher backend to blinded gemini-4-neon lifts official Sierra τ-bench single-write-action SHA-256 DB-hash transfer to 91.80% Retail (N=61), 66.67% Airline (N=15), and 86.84% combined (N=76; vs 14.29% under the local 7B teacher). Hard token and dollar accounting shows 81.8%–88.7% serving-cost reduction across three API pricing tiers, compile break-even at N*=104–194 requests, and 5.2× lower mean latency (131.4 ms vs 680.0 ms). We report honest negative boundaries and distinguish deterministic verifier supervision from semantic gold labels.

## Pre-upload checklist

- [x] Thesis repositioned to **verified continual compilation** (not PEFT / not original neuromorphic NCPN)
- [x] “Beats teacher” → **beats this Always-On teacher deployment** + data-quality disclaimer
- [x] Zero-gold clarified as **deterministic schema/rule supervision**
- [x] n=144 / Wilson-overlap honesty in results
- [x] τ-bench transfer + vision negatives included
- [x] 5-shape policy suite + Gemini public transfer + hard TCO folded into abstract/results
- [x] Related work expanded (Gorilla/ToolLLM/API-Bank/AgentBench/τ-bench/speculative/KD)
- [x] Limitations match `EVIDENCE_GAPS.md` P0/P1
- [x] Reproducibility pointers to JSON + scripts
- [ ] Compile PDF locally or via Overleaf (`pdflatex` ×2)
- [ ] Author email / affiliation finalized
- [ ] Ancillary files (optional): zip of `results_*.json` + `EVIDENCE_GAPS.md` if desired
- [ ] Confirm no secrets in upload (no `.env`, API keys, private paths)

## Compile (Overleaf recommended)

1. New Overleaf project → upload `ncpn_arxiv.tex`  
2. Compiler: pdfLaTeX  
3. Download PDF; spot-check tables/algorithm/refs  
4. arXiv upload: source `.tex` (and PDF if required by current arXiv UI)

Local (if TeX installed):

```bash
pdflatex ncpn_arxiv.tex && pdflatex ncpn_arxiv.tex
```

## What this preprint is / is not

| Is | Is not |
|---|---|
| Systems/ML preprint on verified continual compilation | Claim of NeurIPS-ready statistical completeness |
| Honest about n, verifier scope, policy diversity | Public tool-agent SOTA paper |
| Ready for community feedback on arXiv | Substitute for conference evidence expansion |

## After arXiv

Use community feedback + `EVIDENCE_GAPS.md` P0/P1 (larger eval, multi-policy suite, semantic traps, second model family) before conference submission.
