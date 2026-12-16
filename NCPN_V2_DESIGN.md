# NCPN v2: Upgraded Architecture & Go/No-Go Verification Plan

**Core Thesis — Self-Amortizing Adaptive Compute:**  
Over a lifelong stream of tasks, novel or high-uncertainty inputs trigger **State 2 (Deep Inference)**—engaging the Depth-Recurrent Cortex and $\text{Softmax}_1$ Modern Hopfield Memory. During **State 3 (Offline Curated Dreaming)**, self-consistent deep reasoning is consolidated into the shallow Periphery alongside 1:1 balanced replay from long-term memory. On future encounters, those tasks **automatically migrate to State 1 (Fast Reflex)**, monotonically reducing average compute FLOPs over the system's lifetime without catastrophic forgetting.

---

## Summary of v1 → v2 Architectural Fixes

| Module / Objective | Vulnerability in NCPN v1 | Fix in NCPN v2 | Grounding Literature |
| :--- | :--- | :--- | :--- |
| **M1: Surprise $H(x)$** | Unnormalized $\|\mathbf{z}_t - \hat{\mathbf{z}}_t\|^2$ collapses ($\|\mathbf{z}\|\to 0$) under gate penalty; AE reconstruction & classifier entropy fail on OOD. | Stop-grad normalized cosine prediction error + predictive entropy + **$\text{Softmax}_1$ Hopfield null-attractor novelty** $p_{\text{null}}(\mathbf{z}_t; \mathbf{M}) \in (0,1)$. | Titans (NeurIPS 2025), BLT (ACL 2025), OutEffHop (ICML 2024), Resultant (2024) |
| **M2: Binding Matrix** | Outer product $\otimes$ expands $\mathbb{R}^d \to \mathbb{R}^{d^2}$; placed after Periphery so State 1 suffers "Feature Soup". | **Fixed-width ($D$), non-commutative, unitary Quaternion/GHRR binding** ($\mathbb{H}^{D/4} \cong SU(2)^{D/4}$), available before Periphery on multi-attribute inputs. | GHRR (2024), HLB (2024), Clifford-VAE (2026) |
| **M3: Gate & Topology** | $\lambda \sum g$ kills Cortex gradients (dead-gate collapse); continuous $g$ gives 0 GPU speedup; unbounded $1/\|\mathbf{p}_i-\mathbf{p}_j\|^2$ explodes to $\infty$. | Target-rate / straight-through binary gate with **active sub-batch compaction** (true 0-FLOP skip); **fixed 2D cortical grid** regularized by bounded $O(E)$ **TopoLoss** ($-\cos(C, \text{Blur}(C))$). | MoD (2024), MoR (2025), TopoNets (2025), TSA (2026) |
| **M4: Deep Cortex** | Cross-token SSM recurrence contradicts *"holds zero permanent context"* and corrupts decay when steps are skipped. | **Depth-recurrent pondering** ($r=1,\dots,R$ iterations per input) over bound state + Hopfield retrieval; strictly zero persistent state across inputs. | MoR (2025), Continuous Thought Machines (2025) |
| **M5: Hopfield Bank** | Standard `softmax` hallucinates mixtures on unmatched queries; strictly static $\mathbf{M}$ cannot learn new facts online. | **Two-tier $\text{Softmax}_1$ Hopfield Memory**: plastic Episodic Buffer (written on high surprise) + consolidated Long-Term Bank (updated only in Dreaming); `+1` denominator returns $\mathbf{0}$ on unmatched queries. | OutEffHop (ICML 2024), Memory Layers at Scale (2024), Semi-parametric Consolidation (2025) |
| **State 3: Dreaming** | Distilling only recent tasks overwrites old Periphery reflexes; unfiltered teacher noise poisons student; raw MSE mismatches hidden spaces. | **1:1 balanced replay** (old LTM prototypes + consistency-filtered new episodes) + **projected cosine latent alignment** + KL distillation + replay CE anchor. | Distilling S2→S1 (2024), VAE+MHN CLS (2025), FSC-Net (2025) |

---

## 3-Stage Go/No-Go Results (3 Seeds, `results_gonogo.json`)

| Stage | Component Tested | Verdict | Key Empirical Finding |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Self-Amortizing Continual Adaptive Compute | **GO** | Novel tasks wake at **98.62%** gate (**95.29%** zero-weight-update State 2 acc) while prior tasks stay asleep at **12.7%**. Post-Dream gate drops to **14.96%** (**85.0%** Cortex FLOP savings, **2.29×** wall-clock compaction speedup), **94.27%** final 5-task acc, **0.96%** forgetting (vs. 99.7% monolithic, 72.2% v1 naive, 72.7% no-replay). |
| **Stage 2** | Fixed-Width GHRR Unit-Quaternion Binding ($D=64$) | **GO** | **99.83%** Swap-ID, **99.06%** OOD compositional generalization (+59.1 pp over Concat+MLP's 39.94%, +49.2 pp over Sum's 49.89%), **100.00%** asymmetric `A→B vs B→A` (+50.1 pp over commutative HRR's 49.89%). |
| **Stage 3** | 2D Cortical Topography (`TopoLoss` + 2D Gaussian Patch) | **NO-GO (Drop)** | Confirmed v1 $\mathcal{L}_{\text{topology}}$ explodes (`max \|\|p_i\|\|`: `1.08 → 14.84`). While `TopoLoss` stays bounded and creates strong smoothness (`AdjCos 0.714 / FarCos -0.348`), it **loses** to unstructured Top-4 MoE on clean accuracy (`98.56%` vs `98.96%`), weight noise (`96.30%` vs `98.22%`), and input noise (`56.75%` vs `57.58%`) with no real kernel speedup (identical gather op). **Recommendation:** Drop 2D topography from NCPN v2; keep lean Top-$k$ routing or direct gating. |

### Critical Discoveries Made During Stage 1 Stress-Testing (Incorporated in v2.1)

1. **OOD Feature-Collapse Trap in Discriminative Periphery:** Computing Hopfield novelty in the trained discriminative Periphery latent `z` caused gate failure (`Pre-g% = 21.8%`) because CE training collapsed unseen orthogonal task subspaces onto Task 0. **Fix:** Compute novelty in a frozen orthonormal distance-preserving projection `u_ood = Norm(x W_ood)` (SNGP principle) and use a distance-preserving orthonormal residual stem in the Deep Cortex.
2. **$O(\log M)$ Null-Attractor Dilution in Raw `Softmax_1`:** With a fixed `+1` null term, $\sum_{m=1}^M e^{\beta(s_m - \mu)}$ grows linearly with LTM size $M$ and drowns out novelty detection. **Fix:** Scale-invariant Top-$k$ $\text{Softmax}_1$ with null logit $\log k$, making novelty strictly invariant to total LTM size $M$.
3. **Task-Balanced Jitter Sleep Replay:** Plain 1:1 replay under-weighted earlier tasks as task count grew (`4.04%` forgetting); task-proportional sleep replay with Gaussian prototype jitter (`σ=0.25`) cut forgetting to **`0.96%`** and raised final accuracy to **`94.27%`**.

---

## Real-World Continual Benchmark: Split-CIFAR-100 (10 Tasks × 10 Classes, Frozen CLIP ViT-B/32, `results_cifar100_real.json`)

Protocol: **10 sequential class-incremental tasks (100 real natural image classes, 50,000 train / 10,000 test)** on frozen `openai/clip-vit-base-patch32` visual embeddings (`D=512`, zero text zero-shot leakage, **ZERO task-ID oracle at test time**), **3 random class-order seeds (`0, 1, 2`)**, strictly matched **20 vectors/class** memory budget across all replay/memory methods. 2D Topography is dropped per Stage 3 NO-GO.

### Three Real-World Foundation-Feature Discoveries (v2.1 → v2.2)

1. **ViT/CLIP Anisotropy Cone Collapse (`w/o Cone Centering`: Pre-Acc `67.6% → 22.8%`):** Raw CLIP embeddings sit in a narrow cone (inter-class cosine sim `0.773` vs intra-class `0.845`). Online **Task-0 centering** ($\tilde{x} = \text{Norm}(x - \boldsymbol{\mu}_0)$, computed strictly on Task 0 with zero leakage) collapses inter-class similarity to `0.024` (13.5× intra/inter SNR gain).
2. **Unbounded Residual Drift in Task-0 Cortex Meta-Training (`Core Acc`: `2.06% → 65.4%`):** Unnormalized residual MLPs (`||LN(z)|| ≈ √512 ≈ 22.6`) overwhelmed the unit-norm orthonormal lift `W_lift`, collapsing unseen Tasks 1–9 onto Task 0. **Fix:** Unit-normalized, `tanh`-bounded Modern Hopfield Energy-Descent pondering (`|α_in| ≤ 0.10`, `|α_p| ≤ 0.08`) guarantees zero OOD collapse across all 90 unseen classes.
3. **Hippocampal-Neocortical CLS Competition Gate + Generative Sleep Dreaming:** Combining class-radius standardized LTM novelty ($z_{\min} = \min_c (\mu_c - \text{sim})/\sigma_c$) with unconsolidated-vs-consolidated competition ($p_{\text{epi}} = \sigma(\beta(\max_{M_{\text{epi}}} \text{sim} - \max_{M_{\text{LTM}}} \text{sim}))$) raises Novel-vs-Prior Gate AUROC from `73.6% → 94.1%` across all 9 novel tasks. Within the exact 20 vectors/class budget (`18 herded + 1 centroid + 1 diag-std`), **Generative Sleep Dreaming** ($\hat{x}_c \sim \mathcal{N}(\boldsymbol{\mu}_c, \boldsymbol{\sigma}_c^2)$) + frozen Cortex distillation yields the highest accuracy and lowest forgetting of any tested method.

### Track A: Head-to-Head Split-CIFAR-100 Results (3 Seeds, 100 Classes, Zero Task-ID Oracle)

| Method (20 vectors/class budget) | Final Acc ($A_{10}$) | Avg Inc ($\bar{A}$) | Forgetting | Cortex FLOPs | Gate (`Pre→Post`) | Pre-Dream Acc (0 updates) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Joint-Oracle (IID Upper Bound) | `75.44 ± 1.62%` | `75.44%` | `0.00%` | `100.0%` | always-on | — |
| Sequential-Core (Monolithic) | `10.06 ± 1.14%` | `28.07%` | `92.80%` | `100.0%` | always-on | — |
| EWC-Core (Kirkpatrick 2017) | `11.89 ± 1.70%` | `28.45%` | `91.10%` | `100.0%` | always-on | — |
| Titans-MAC (Behrouz 2025) | `48.93 ± 0.52%` | `63.21%` | `43.27%` | `100.0%` | `100%` fixed | `0.0%` |
| FSC-Net EMA+DER (2025) | `56.90 ± 0.48%` | `69.99%` | `29.21%` | `100.0%` | always-on | — |
| DualNet CLS (Pham 2021) | `59.36 ± 1.52%` | `72.62%` | `36.74%` | `100.0%` | always-on | — |
| MoD-Gate $c=25\%$ (Raposo 2024) | `64.68 ± 0.56%` | `75.71%` | `30.04%` | `25.0%` | `25%` fixed | `0.0%` |
| **NCPN-v2.2 (Ours, Lean 4-Mod)** | **`67.19 ± 0.47%`** | **`76.45%`** | **`20.82%`** | **`3.5%`** | **`84.2% → 4.5%`** | **`67.6%`** (`94.1%` AUROC) |
| *Ablation: w/o Sleep Replay* | `34.07 ± 1.36%` | `49.83%` | `62.67%` | `4.7%` | `85.3% → 4.4%` | `68.3%` |
| *Ablation: w/o SNGP Proj* | `66.86 ± 0.05%` | `76.40%` | `20.55%` | `14.0%` | `68.3% → 6.2%` | `53.1%` (`85.7%` AUROC) |
| *Ablation: w/o Cone Centering* | `64.44 ± 0.41%` | `74.99%` | `22.68%` | `2.4%` | `96.8% → 2.0%` | `22.8%` |

- **Real Wall-Clock Compaction Latency (`B=2048` Real CIFAR-100 Test Images, `4.6%` active):** `NCPN-v2.2 Sparse = 13.12 ms` — **`5.74×` faster** than Dense Cortex (`75.35 ms`), **`2.12×` faster** than FSC-Net (`27.82 ms`), **`1.21×` faster** than DualNet (`15.92 ms`), and **`1.19×` faster** than Titans-MAC (`15.60 ms`).

### Track B: Real CIFAR-100 CLIP Compositional Role-Filler Binding (`D=512`, 25 Held-Out Unseen Classes, 3 Seeds)

| Binding Operator (Real CLIP `D=512`) | Width | 2A Swap-ID | 2A Zero-Shot (25 Unseen Classes) | 2B Directed `A→B vs B→A` (Unseen) |
| :--- | :---: | :---: | :---: | :---: |
| Bag-of-Features Sum | `D (512)` | `51.04%` | `50.33%` | `49.75%` |
| Concat + MLP | `(K+2)D` | `48.37%` | `50.38%` | `99.92%` |
| HRR (Circular Conv, Commutative) | `D (512)` | `98.21%` | `97.29%` | `49.58%` |
| **GHRR (`SU(2)^128`, NCPN v2.2)** | **`D (512)`** | **`99.58%`** | **`99.25%`** | **`99.96%`** |
