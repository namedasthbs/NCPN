# NCPN — Neural Complementary Plasticity Network

**Version:** [`2.5`](VERSION) · **Release:** verified continual compilation · **Date:** 2026-12

[![Version](https://img.shields.io/badge/version-2.5-1F6F6A)](VERSION)
[![Paper](https://img.shields.io/badge/paper-arXiv%20ready-5B7C99)](paper/ncpn_arxiv.pdf)
[![License](https://img.shields.io/badge/license-Research%20Non--Commercial-8B5E3C)](LICENSE)
[![Citation](https://img.shields.io/badge/cite-CITATION.cff-5B7C99)](CITATION.cff)

> Teach with an expensive documentation-grounded teacher → **verify & quarantine** → **sleep-compile** into a cheap specialist → serve fast → **revoke & recompile** when policy drifts.

Canonical version is always the repo-root [`VERSION`](VERSION) file (`MAJOR` / `MINOR`). Importable as `ncpn.__version__`.

---

## Why this repo exists

Production tool agents face a bad tradeoff:

| Approach | Day-0 / novelty | Cost at scale | Policy change under same API name |
|---|---|---|---|
| Always-on large RAG teacher | Strong | Expensive every call | Re-reads docs, still can emit bad traces |
| Static fine-tuned small model | Fails cold | Cheap | Silently keeps stale behavior |

**NCPN v2.5** is a **specialize-and-maintain** loop: turn a general tool-using teacher into a **verified, cost-efficient specialist** for one domain, and keep that specialist correct as business rules change—without renaming tools.

This is the foundation for **cost-efficient agent swarms**: many cheap specialists, a thin router between them, and teacher spend only on novelty or invalidated skills.

---

## Good use case

**Enterprise support / ops agent** with a fixed tool surface (refunds, tickets, order edits) and policies that change over time.

Example: a refund desk where `issue_refund` stays named `issue_refund`, but the max refund drops from **$200 → $150**. A static LoRA keeps approving $200. NCPN demotes the stale skill, escalates to the teacher, quarantines invalid traces, sleep-recompiles, then the fast student serves the new policy again.

---

## Lifecycle (current system)

![NCPN lifecycle](docs/assets/ncpn_lifecycle.png)

| Step | What happens |
|---|---|
| **1. Teacher handles novel requests** | `7B+RAG` generates candidate tool traces for Day-0 / OOD / invalidated skills |
| **2. Verification & quarantine** | Reject malformed, schema-invalid, unsafe, or policy-invalid traces (**no gold query labels**) |
| **3. Sleep / compilation** | Survivors mix with byte-capped **replay** → **LoRA** update on `0.5B` + memory consolidate |
| **4. Fast student becomes primary** | Familiar traffic hits the student; teacher escalation only when the gate/verifier says so |
| **5. Policy change / novelty** | Demote stale `M_LTM` → escalate → purge stale replay → recompile |

Vector twin (crisp in browsers that prefer SVG): [`docs/assets/ncpn_lifecycle.svg`](docs/assets/ncpn_lifecycle.svg)

---

## How one request is served

![Request flow](docs/assets/ncpn_request_flow.png)

```mermaid
flowchart TD
  Q[Query] --> G{Memory gate<br/>M_LTM / M_epi}
  G -->|novel / invalidated / OOD| T[Teacher 7B+RAG]
  G -->|familiar| S[Student 0.5B LoRA]
  S --> V{Verifier V<br/>JSON · types · mock executor}
  V -->|pass + low entropy| R[Return cheap answer]
  V -->|fail / high entropy| T
  T --> R
```

SVG: [`docs/assets/ncpn_request_flow.svg`](docs/assets/ncpn_request_flow.svg)

---

## One simple example

**Scene:** customer asks for a **$180 refund**. Tool name is still `issue_refund`.

### Before policy change (max = $200)
1. Gate sees a familiar refund skill in `M_LTM`.
2. Student emits `{"tool":"issue_refund","args":{...,"amount":180}}`.
3. Verifier checks schema + mock executor under policy **v1** → **pass**.
4. Answer returns on the **cheap path** (no teacher).

### Ops updates policy (max = $150), same tool name
1. NCPN **demotes** `issue_refund` from `M_LTM` → `M_epi`, **purges** stale v1 refund traces from replay.
2. Same $180 request now **escalates** to the teacher (Day-0 for the new policy).
3. Teacher may still hallucinate a $180 refund → verifier **quarantines** it under **v2**.
4. Valid teacher traces (e.g. refuse / capped behavior) enter **sleep**: LoRA + replay recompile (~tens of seconds in our runs).
5. Next familiar refunds hit the **student** again—under $150 rules—without retrain-everything and without regressing untouched tools.

That is the whole product idea: **compile verified experience; revoke trust when the world changes.**

---

## Headline results (v2.5)

![Results snapshot](docs/assets/ncpn_results_snapshot.svg)

- Student-led cascade **98.61 ± 0.69%** final EM vs Always-On **7B+RAG 93.75%** (same docs/policy/grader; 3 wave orders).
- Steady-state escalation ~**3.5%**; live B=1 ~**7×** mean latency reduction on workstation serving.
- Mid-stream `$200→$150` policy shift: dual-store invalidation + short sleep → re-amortize without regressing untouched tools.

Primary JSON: [`results/results_v25_llm_multiorder.json`](results/results_v25_llm_multiorder.json) · Paper: [`paper/ncpn_arxiv.pdf`](paper/ncpn_arxiv.pdf)

Claim hygiene / evidence checklist: [`EVIDENCE_GAPS.md`](EVIDENCE_GAPS.md)

---

## Repo map

```
VERSION                 # MAJOR / MINOR — source of truth
LICENSE                 # Research Non-Commercial + citation required
CITATION.cff            # GitHub "Cite this repository" metadata
README.md               # you are here
ncpn/                   # current code (version.py loads VERSION)
paper/                  # arXiv-ready manuscript + PDF
results/                # current v2.5 (+ τ-bench) result JSON
docs/assets/            # lifecycle / request / results figures
EVIDENCE_GAPS.md        # what is proven vs open
archive/                # older iterations, reviews, early results
```

Older design iterations and findings live under [`archive/`](archive/README.md)—not the headline story.

---

## Quick start (read-only)

```bash
# version
cat VERSION
python -c "from ncpn.version import version_string; print(version_string())"

# paper
open paper/ncpn_arxiv.pdf   # or any PDF viewer
```

Eval / teacher-cache regeneration scripts live under `ncpn/` (`eval_v25_multiorder_and_wave6.py`, `eval_tau_bench_ncpn.py`, …). Large caches and checkpoints are gitignored under `data/` / `checkpoints*`.

---

## Citation

If you use this repository, its findings, methods, or results, **you must cite** this work (see [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff)). GitHub also exposes a **Cite this repository** button from `CITATION.cff`.

```bibtex
@article{tagore2026ncpn,
  title   = {Learning While Sleeping: Verified Continual Compilation for Efficient and Adaptive Tool-Using Language Models},
  author  = {Tagore, Harsha},
  year    = {2026},
  note    = {NCPN v2.5 systems preprint. https://github.com/namedasthbs/NCPN},
}
```

Replace the `note` field with the arXiv ID once the preprint is posted.

---

## License

**Research Non-Commercial** — see [`LICENSE`](LICENSE).

- Free for non-commercial academic research and education.
- **Citation required** for any public use of the code, methods, results, or findings.
- Commercial use requires prior written permission from the copyright holder.

arXiv upload notes: [`paper/ARXIV_SUBMISSION.md`](paper/ARXIV_SUBMISSION.md) (prefer **CC BY-NC-ND 4.0** for the manuscript).
