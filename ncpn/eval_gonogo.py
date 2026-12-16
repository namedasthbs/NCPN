"""
NCPN v2 — 3-Stage Go/No-Go Experiment Suite (Multi-Seed, Zero Leakage).

Tests the three pre-registered Go/No-Go stages:
  STAGE 1 (Core Thesis — Self-Amortizing Continual Adaptive Compute):
    - 5-task class-incremental continual stream (20 classes, non-linear subspaces).
    - Compares: Monolithic-Core-Seq, Periphery-Only-Seq, NCPN-v1 (Naive),
      NCPN-v2-NoReplay, and NCPN-v2 (Ours).
    - Measures: Pre-Dream Wake-Up (Gate Rate & Acc), Post-Dream Self-Amortization
      (Gate Drop -> Cortex FLOP Savings & Acc), Catastrophic Forgetting on prior tasks,
      and Real Wall-Clock Sparse Compaction Speedup.

  STAGE 2 (Role-Filler Tensor Binding — Anti-Feature-Soup & Non-Commutativity):
    - 2A: Swapped-Attribute Multi-Object Binding + OOD Compositional Generalization.
    - 2B: Asymmetric Directed Relation (A->B vs B->A) Commutativity Kill Test.
    - Compares: Bag-of-Features Sum, Concat+MLP, HRR (Circular Conv, fixed D),
      and GHRR (Unit-Quaternion SU(2)^{D/4}, fixed D, non-commutative).

  STAGE 3 (2D Cortical Topography — TopoLoss vs Unstructured MoE & v1 Exploding SOM):
    - 3A: Coordinate divergence test of v1 L_topology vs bounded v2 TopoLoss.
    - 3B: 4x4 (16-Expert, Top-4 matched FLOPs) Unstructured MoE vs TopoPatch + TopoLoss
      on Clean Acc, Weight Perturbation Robustness, Input Corruption Robustness,
      Spatial Specialization, and Forward Wall-Clock Latency.

Run:
    /Users/htagore/Documents/research/HFPACache/.venv/bin/python -m ncpn.eval_gonogo
"""

from __future__ import annotations

import copy
import json
import math
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ncpn.modules import (
    GHRRBinding,
    HRRBinding,
    NCPNConfig,
    NCPNv2,
    TopographicExpertCortex,
    compute_v1_topology_loss,
)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)


# =============================================================================
# STAGE 1: Self-Amortizing Continual Adaptive Compute Benchmark
# =============================================================================

class ContinualStreamData:
    """
    Generates a non-linear 5-task class-incremental stream (4 classes/task = 20 classes)
    plus a DISJOINT auxiliary meta-training task bank (12 aux classes) so the Deep Cortex
    learns metric/associative pondering WITHOUT ever seeing the 5 continual test tasks!

    Each class is a non-linearly warped Gaussian cluster in R^64 with shared distractor
    dimensions, so:
      - Shallow Periphery must genuinely train/distill to classify each task.
      - Frozen Deep Cortex + Hopfield Memory can solve unseen tasks immediately from
        few-shot waking episodes stored in M_epi!
    """

    def __init__(self, d_in: int = 64, n_tasks: int = 5, classes_per_task: int = 4, seed: int = 0):
        g = torch.Generator().manual_seed(seed + 1337)
        self.d_in = d_in
        self.n_tasks = n_tasks
        self.cpt = classes_per_task
        self.n_classes = n_tasks * classes_per_task

        # Non-linear warp shared across the world (mildly smooth, preserves local geometry)
        W_warp = torch.randn(d_in, d_in, generator=g) / math.sqrt(d_in)
        Q_warp, _ = torch.linalg.qr(W_warp)
        self.Q_warp = Q_warp

        # Orthonormalized task-separated class prototypes (20 stream classes + 12 disjoint aux classes)
        total_proto = self.n_classes + 12
        raw_p = torch.randn(total_proto, d_in, generator=g)
        # Ensure well-separated distinct directions via QR / Gram-Schmidt in R^64
        Q_p, _ = torch.linalg.qr(raw_p.T)  # (d_in, total_proto)
        protos = Q_p.T * 3.0  # norm 3.0 prototypes

        self.stream_protos = protos[: self.n_classes]  # (20, d_in)
        self.aux_protos = protos[self.n_classes :]     # (12, d_in)

        # Per-task random subspace twist
        self.noise_std = 0.52

    def _sample_from_protos(
        self, protos: torch.Tensor, labels_offset: int, n_per_class: int, g: torch.Generator
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for c in range(protos.shape[0]):
            eps = torch.randn(n_per_class, self.d_in, generator=g) * self.noise_std
            raw = protos[c : c + 1] + eps
            # Non-linear mild warp: x = 0.75 * raw + 0.25 * tanh(raw @ Q)
            x = 0.75 * raw + 0.25 * torch.tanh(raw @ self.Q_warp)
            y = torch.full((n_per_class,), labels_offset + c, dtype=torch.long)
            xs.append(x)
            ys.append(y)
        X = torch.cat(xs, dim=0)
        Y = torch.cat(ys, dim=0)
        perm = torch.randperm(X.shape[0], generator=g)
        return X[perm], Y[perm]

    def sample_aux_meta_batch(self, n_support: int, n_query: int, g: torch.Generator):
        """Disjoint auxiliary tasks for base pretraining of the Deep Cortex's associative reasoning."""
        X_sup, Y_sup = self._sample_from_protos(self.aux_protos, 0, n_support, g)
        X_qry, Y_qry = self._sample_from_protos(self.aux_protos, 0, n_query, g)
        return X_sup, Y_sup, X_qry, Y_qry

    def get_task_splits(self, task_id: int, seed: int) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        g = torch.Generator().manual_seed(seed * 100 + task_id * 17 + 7)
        c0 = task_id * self.cpt
        c1 = c0 + self.cpt
        protos = self.stream_protos[c0:c1]
        X_epi, Y_epi = self._sample_from_protos(protos, c0, 20, g)    # 20/class = 80 waking episodes
        X_train, Y_train = self._sample_from_protos(protos, c0, 60, g) # for waking/baseline comparison
        X_test, Y_test = self._sample_from_protos(protos, c0, 80, g)  # 320 held-out test queries
        return {
            "epi": (X_epi, Y_epi),
            "train": (X_train, Y_train),
            "test": (X_test, Y_test),
        }


def pretrain_cortex_meta(model: NCPNv2, data: ContinualStreamData, seed: int, steps: int = 160) -> None:
    """
    Meta-train ONLY the Deep Cortex on DISJOINT auxiliary tasks (12 aux classes mapped to slots 0..11)
    so it learns how to combine Hopfield Softmax_1 retrieval + R-step pondering.
    It NEVER sees any of the 5 continual stream tasks T1..T5!
    """
    g = torch.Generator().manual_seed(seed + 555)
    opt = torch.optim.AdamW(model.cortex.parameters(), lr=3e-3, weight_decay=1e-4)
    model.train()
    for _ in range(steps):
        X_sup, Y_sup, X_qry, Y_qry = data.sample_aux_meta_batch(n_support=10, n_query=12, g=g)
        # Populate temporary episodic memory with aux support set
        model.memory.clear_episodic()
        with torch.no_grad():
            k_sup = model.cortex.encode_key(X_sup)
            y_oh = F.one_hot(Y_sup, num_classes=model.cfg.n_classes).float()
            model.memory.write_episodic(X_sup, k_sup, k_sup, y_oh)

        # Forward query through Cortex + Hopfield
        out = model.cortex(X_qry, model.memory, use_softmax1=not model.cfg.v1_mode)
        loss = F.cross_entropy(out["logits"], Y_qry)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.memory.clear_episodic()
    # Freeze Deep Cortex weights permanently for the lifelong stream!
    for p in model.cortex.parameters():
        p.requires_grad_(False)


def run_dream_cycle(
    model: NCPNv2,
    use_balanced_replay: bool = True,
    use_consistency_filter: bool = True,
    dream_steps: int = 120,
    lr: float = 4e-3,
) -> Dict[str, float]:
    """
    State 3: Offline Curated Dreaming.
      - Halts external input; Deep Cortex acts as frozen Teacher.
      - Filters episodic memories via input-perturbation self-consistency (Distilling S2->S1, 2024).
      - Trains Periphery on 1:1 balanced replay (50% LTM old memories + 50% new consistent episodes)
        with KL distillation + projected cosine latent alignment + predictor update + replay CE.
      - Consolidates vetted prototypes into Long-Term Memory (M_LTM) and clears M_epi.
    """
    n_epi = model.memory.epi_count
    if n_epi == 0:
        return {"kept_ratio": 0.0}

    X_new = model.memory.epi_x_raw[:n_epi].clone()
    Y_new_lbl = model.memory.epi_v_lbl[:n_epi].clone()

    # Step 1: Self-consistency curation under perturbation (System 2 -> System 1 filtering)
    model.eval()
    with torch.no_grad():
        c0 = model.cortex(X_new, model.memory, use_softmax1=not model.cfg.v1_mode)
        p0 = c0["logits"].argmax(dim=-1)
        if use_consistency_filter:
            noise = torch.randn_like(X_new) * 0.15
            c1 = model.cortex(X_new + noise, model.memory, use_softmax1=not model.cfg.v1_mode)
            p1 = c1["logits"].argmax(dim=-1)
            conf = F.softmax(c0["logits"], dim=-1).max(dim=-1).values
            keep = (p0 == p1) & (conf > 0.45)
            if keep.sum().item() < 8:
                keep = torch.ones(n_epi, dtype=torch.bool, device=X_new.device)
        else:
            keep = torch.ones(n_epi, dtype=torch.bool, device=X_new.device)

        X_new_k = X_new[keep]
        T_logits_new = c0["logits"][keep].detach()
        T_h_new = c0["h_core"][keep].detach()
        Y_new_k = Y_new_lbl[keep]

    # Step 2: Gather old memories from LTM for 1:1 balanced replay
    has_ltm = use_balanced_replay and (model.memory.ltm_count > 0)
    if has_ltm:
        X_old = model.memory.ltm_x_raw[: model.memory.ltm_count].clone()
        Y_old_idx = model.memory.ltm_v_lbl[: model.memory.ltm_count].argmax(dim=-1)
        with torch.no_grad():
            c_old = model.cortex(X_old, model.memory, use_softmax1=not model.cfg.v1_mode)
            T_logits_old = c_old["logits"].detach()
            T_h_old = c_old["h_core"].detach()

    # Step 3: Optimize ONLY Periphery + dream_proj (Cortex stays 100% frozen!)
    params = list(model.periphery.parameters()) + list(model.dream_proj.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    model.train()
    temp = 2.0

    for _ in range(dream_steps):
        # Sample new batch
        bs_new = min(64, X_new_k.shape[0])
        idx_n = torch.randint(0, X_new_k.shape[0], (bs_new,))
        xn, t_lgn, t_hn = X_new_k[idx_n], T_logits_new[idx_n], T_h_new[idx_n]

        p_new = model.periphery(xn)
        # KL distillation from Core -> Periphery
        kl_new = F.kl_div(
            F.log_softmax(p_new["logits"] / temp, dim=-1),
            F.softmax(t_lgn / temp, dim=-1),
            reduction="batchmean",
        ) * (temp * temp)
        # Projected cosine hidden alignment (fixes v1 raw MSE hidden mismatch!)
        proj_new = model.dream_proj(p_new["z"])
        align_new = (1.0 - F.cosine_similarity(proj_new, t_hn, dim=-1)).mean()
        # Train latent self-predictor on new data so cos_err drops after consolidation!
        pred_new = p_new["cos_err"].mean() if not model.cfg.v1_mode else p_new["mse_v1"].mean()
        # Also anchor on curated hard targets so Periphery confidence calibrates cleanly
        ce_new = F.cross_entropy(p_new["logits"], t_lgn.argmax(dim=-1))

        loss = kl_new + 0.5 * align_new + 1.0 * pred_new + 0.5 * ce_new

        if has_ltm:
            # Balanced generative-jitter sleep replay from Long-Term Memory (prevents Periphery overfitting/forgetting!)
            n_old_tasks = max(1, model.memory.ltm_count // 40)
            bs_old = min(X_old.shape[0], bs_new * n_old_tasks)
            idx_o = torch.randint(0, X_old.shape[0], (bs_old,))
            xo_raw, yo, t_lgo, t_ho = X_old[idx_o], Y_old_idx[idx_o], T_logits_old[idx_o], T_h_old[idx_o]
            # Mild sleep-replay jitter prevents Periphery from memorizing exact LTM prototypes
            xo = xo_raw + torch.randn_like(xo_raw) * 0.25
            p_old = model.periphery(xo)
            ce_old = F.cross_entropy(p_old["logits"], yo)
            kl_old = F.kl_div(
                F.log_softmax(p_old["logits"] / temp, dim=-1),
                F.softmax(t_lgo / temp, dim=-1),
                reduction="batchmean",
            ) * (temp * temp)
            proj_old = model.dream_proj(p_old["z"])
            align_old = (1.0 - F.cosine_similarity(proj_old, t_ho, dim=-1)).mean()
            pred_old = p_old["cos_err"].mean() if not model.cfg.v1_mode else p_old["mse_v1"].mean()
            w_old = float(n_old_tasks)
            loss = loss + w_old * (1.0 * ce_old + 0.5 * kl_old + 0.3 * align_old + 0.8 * pred_old)

        opt.zero_grad()
        loss.backward()
        opt.step()

    # Step 4: Consolidate vetted new prototypes into LTM & refresh LTM periphery keys
    model.eval()
    with torch.no_grad():
        p_k = model.periphery(X_new_k)
        k_core = model.cortex.encode_key(X_new_k)
        # Keep up to 40 prototypes per task in LTM (compact!)
        n_keep = min(40, X_new_k.shape[0])
        model.memory.write_ltm(
            X_new_k[:n_keep],
            p_k["u_ood"][:n_keep],
            k_core[:n_keep],
            k_core[:n_keep],
            Y_new_k[:n_keep],
        )
        model.memory.refresh_ltm_periphery_keys(model.periphery)
        model.memory.clear_episodic()

    return {"kept_ratio": float(keep.float().mean().item())}


def run_v1_waking_step(model: NCPNv2, X_tr: torch.Tensor, Y_tr: torch.Tensor, steps: int = 80) -> Dict[str, float]:
    """
    Reproduces NCPN v1 waking objective:
      L_waking = CrossEntropy(y_final, y_true) + lambda * sum(g)
    Tests Attack 2 & Attack 3 (latent norm collapse & dead-gate collapse!).
    """
    params = list(model.periphery.parameters()) + [model.gate_w, model.gate_tau]
    opt = torch.optim.AdamW(params, lr=5e-3)
    model.train()
    lam = 0.4
    for _ in range(steps):
        out = model.forward_soft(X_tr)
        loss = F.cross_entropy(out["logits"], Y_tr) + lam * out["g"].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = model.forward_soft(X_tr)
        return {
            "mean_g": float(out["g"].mean().item()),
            "z_raw_norm": float(model.periphery(X_tr)["z_raw"].norm(dim=-1).mean().item()),
            "mse_v1": float(out["mse_v1"].mean().item()),
        }


def eval_stage1(seeds: List[int] = [0, 1, 2]) -> Dict:
    print("\n" + "=" * 90)
    print("STAGE 1 GO/NO-GO: Self-Amortizing Continual Adaptive Compute (5 Tasks, 20 Classes, 3 Seeds)")
    print("=" * 90)

    agg = {
        "monolithic_seq": {"final_avg_acc": [], "forgetting": [], "cortex_usage": []},
        "periphery_seq": {"final_avg_acc": [], "forgetting": [], "cortex_usage": []},
        "ncpn_v1_naive": {
            "pre_novel_acc": [], "pre_novel_gate": [],
            "post_novel_acc": [], "post_novel_gate": [],
            "final_avg_acc": [], "forgetting": [], "post_gate_all": [],
        },
        "ncpn_v2_noreplay": {
            "pre_novel_acc": [], "pre_novel_gate": [],
            "post_novel_acc": [], "post_novel_gate": [],
            "final_avg_acc": [], "forgetting": [], "post_gate_all": [],
        },
        "ncpn_v2_ours": {
            "pre_novel_acc": [], "pre_novel_gate": [],
            "post_novel_acc": [], "post_novel_gate": [],
            "final_avg_acc": [], "forgetting": [], "post_gate_all": [],
            "prior_pre_gate": [],
        },
    }

    speed_measurements = []

    for seed in seeds:
        set_seed(seed)
        data = ContinualStreamData(d_in=64, n_tasks=5, classes_per_task=4, seed=seed)
        splits = [data.get_task_splits(t, seed) for t in range(5)]

        # --- Baseline 1: Monolithic Always-On Deep Cortex trained sequentially (100% FLOPs) ---
        set_seed(seed)
        mono = NCPNv2(NCPNConfig(v1_mode=False))
        opt_m = torch.optim.AdamW(mono.cortex.parameters(), lr=3e-3)
        peak_m = [0.0] * 5
        for t in range(5):
            X_tr, Y_tr = splits[t]["train"]
            mono.train()
            for _ in range(100):
                out = mono.cortex(X_tr, mono.memory, use_softmax1=True, parametric_only=True)
                loss = F.cross_entropy(out["logits"], Y_tr)
                opt_m.zero_grad()
                loss.backward()
                opt_m.step()
            mono.eval()
            with torch.no_grad():
                Xt, Yt = splits[t]["test"]
                acc = (mono.cortex(Xt, mono.memory, parametric_only=True)["logits"].argmax(-1) == Yt).float().mean().item()
                peak_m[t] = acc
        final_m = []
        mono.eval()
        with torch.no_grad():
            for t in range(5):
                Xt, Yt = splits[t]["test"]
                final_m.append((mono.cortex(Xt, mono.memory, parametric_only=True)["logits"].argmax(-1) == Yt).float().mean().item())
        agg["monolithic_seq"]["final_avg_acc"].append(100.0 * sum(final_m) / 5)
        agg["monolithic_seq"]["forgetting"].append(100.0 * sum(max(0.0, peak_m[t] - final_m[t]) for t in range(4)) / 4)
        agg["monolithic_seq"]["cortex_usage"].append(100.0)

        # --- Baseline 2: Periphery-Only trained sequentially (0% Cortex FLOPs) ---
        set_seed(seed)
        peri_only = NCPNv2(NCPNConfig(v1_mode=False))
        opt_p = torch.optim.AdamW(peri_only.periphery.parameters(), lr=4e-3)
        peak_p = [0.0] * 5
        for t in range(5):
            X_tr, Y_tr = splits[t]["train"]
            peri_only.train()
            for _ in range(100):
                loss = F.cross_entropy(peri_only.periphery(X_tr)["logits"], Y_tr)
                opt_p.zero_grad()
                loss.backward()
                opt_p.step()
            peri_only.eval()
            with torch.no_grad():
                Xt, Yt = splits[t]["test"]
                peak_p[t] = (peri_only.periphery(Xt)["logits"].argmax(-1) == Yt).float().mean().item()
        final_p = []
        with torch.no_grad():
            for t in range(5):
                Xt, Yt = splits[t]["test"]
                final_p.append((peri_only.periphery(Xt)["logits"].argmax(-1) == Yt).float().mean().item())
        agg["periphery_seq"]["final_avg_acc"].append(100.0 * sum(final_p) / 5)
        agg["periphery_seq"]["forgetting"].append(100.0 * sum(max(0.0, peak_p[t] - final_p[t]) for t in range(4)) / 4)
        agg["periphery_seq"]["cortex_usage"].append(0.0)

        # --- Run NCPN variants (v1 Naive, v2 NoReplay, v2 Ours) ---
        variant_specs = [
            ("ncpn_v1_naive", True, False, False),
            ("ncpn_v2_noreplay", False, False, True),
            ("ncpn_v2_ours", False, True, True),
        ]
        for vname, is_v1, use_replay, use_curation in variant_specs:
            set_seed(seed)
            cfg = NCPNConfig(v1_mode=is_v1)
            model = NCPNv2(cfg)
            pretrain_cortex_meta(model, data, seed=seed, steps=160)

            pre_accs, pre_gates, post_accs, post_gates, prior_pre_gates = [], [], [], [], []
            peak_task_acc = [0.0] * 5

            for t in range(5):
                X_epi, Y_epi = splits[t]["epi"]
                X_test, Y_test = splits[t]["test"]

                # 1. Waking Encounter: high-surprise episodes enter plastic Episodic Buffer M_epi
                model.eval()
                with torch.no_grad():
                    k_epi = model.cortex.encode_key(X_epi)
                    y_oh = F.one_hot(Y_epi, num_classes=cfg.n_classes).float()
                    model.memory.write_episodic(X_epi, k_epi, k_epi, y_oh)

                if is_v1:
                    # Also run v1 waking gate-penalty step to test Attack 2 & 3!
                    run_v1_waking_step(model, splits[t]["train"][0], splits[t]["train"][1], steps=40)

                # 2. PRE-DREAM Evaluation on Novel Task t (and prior tasks 0..t-1)
                model.eval()
                with torch.no_grad():
                    out_pre = model.forward_sparse(X_test)
                    pre_acc = (out_pre["logits"].argmax(-1) == Y_test).float().mean().item()
                    pre_g = out_pre["gate_rate"].item()
                    pre_accs.append(pre_acc)
                    pre_gates.append(pre_g)
                    if t > 0 and vname == "ncpn_v2_ours":
                        pgs = []
                        for prev in range(t):
                            op = model.forward_sparse(splits[prev]["test"][0])
                            pgs.append(op["gate_rate"].item())
                        prior_pre_gates.append(sum(pgs) / len(pgs))

                # 3. STATE 3: Offline Dreaming Consolidation
                run_dream_cycle(
                    model,
                    use_balanced_replay=use_replay,
                    use_consistency_filter=use_curation,
                    dream_steps=120,
                )

                # 4. POST-DREAM Evaluation on Task t
                model.eval()
                with torch.no_grad():
                    out_post = model.forward_sparse(X_test)
                    post_acc = (out_post["logits"].argmax(-1) == Y_test).float().mean().item()
                    post_g = out_post["gate_rate"].item()
                    post_accs.append(post_acc)
                    post_gates.append(post_g)
                    peak_task_acc[t] = post_acc

            # Final evaluation across ALL 5 tasks after full lifelong stream
            final_accs, final_gates = [], []
            model.eval()
            with torch.no_grad():
                for t in range(5):
                    Xt, Yt = splits[t]["test"]
                    o = model.forward_sparse(Xt)
                    final_accs.append((o["logits"].argmax(-1) == Yt).float().mean().item())
                    final_gates.append(o["gate_rate"].item())

            forgetting = sum(max(0.0, peak_task_acc[t] - final_accs[t]) for t in range(4)) / 4.0
            agg[vname]["pre_novel_acc"].append(100.0 * sum(pre_accs) / 5)
            agg[vname]["pre_novel_gate"].append(100.0 * sum(pre_gates) / 5)
            agg[vname]["post_novel_acc"].append(100.0 * sum(post_accs) / 5)
            agg[vname]["post_novel_gate"].append(100.0 * sum(post_gates) / 5)
            agg[vname]["final_avg_acc"].append(100.0 * sum(final_accs) / 5)
            agg[vname]["forgetting"].append(100.0 * forgetting)
            agg[vname]["post_gate_all"].append(100.0 * sum(final_gates) / 5)
            if vname == "ncpn_v2_ours":
                agg[vname]["prior_pre_gate"].append(100.0 * sum(prior_pre_gates) / len(prior_pre_gates))

                # Measure REAL wall-clock sparse speedup on batch B=512 (consolidated tasks vs dense Cortex)
                X_all = torch.cat([splits[t]["test"][0] for t in range(5)], dim=0)[:512]
                # Warmup
                with torch.no_grad():
                    for _ in range(10):
                        _ = model.forward_sparse(X_all)
                        _ = model.cortex(X_all, model.memory)
                    t0 = time.perf_counter()
                    for _ in range(100):
                        _ = model.cortex(X_all, model.memory)
                    ms_dense = (time.perf_counter() - t0) * 1000.0 / 100.0

                    t0 = time.perf_counter()
                    for _ in range(100):
                        out_s = model.forward_sparse(X_all)
                    ms_sparse = (time.perf_counter() - t0) * 1000.0 / 100.0
                    speed_measurements.append(
                        {
                            "ms_dense": ms_dense,
                            "ms_sparse": ms_sparse,
                            "speedup": ms_dense / ms_sparse,
                            "active_pct": 100.0 * out_s["gate_rate"].item(),
                        }
                    )

    def mean(xs):
        return sum(xs) / len(xs)

    print(
        f"\n{'Method':<22} | {'Pre-Acc':>7} {'Pre-g%':>7} | {'Post-Acc':>8} {'Post-g%':>7} | {'FinalAcc':>8} | {'Forget':>7}"
    )
    print("-" * 86)
    print(
        f"{'Monolithic-Core-Seq':<22} | {'  ---':>7} {'100.0%':>7} | {'   ---':>8} {'100.0%':>7} | "
        f"{mean(agg['monolithic_seq']['final_avg_acc']):7.2f}% | {mean(agg['monolithic_seq']['forgetting']):6.2f}%"
    )
    print(
        f"{'Periphery-Only-Seq':<22} | {'  ---':>7} {'  0.0%':>7} | {'   ---':>8} {'  0.0%':>7} | "
        f"{mean(agg['periphery_seq']['final_avg_acc']):7.2f}% | {mean(agg['periphery_seq']['forgetting']):6.2f}%"
    )
    for k, lbl in [
        ("ncpn_v1_naive", "NCPN-v1 (Naive Spec)"),
        ("ncpn_v2_noreplay", "NCPN-v2 (No Replay)"),
        ("ncpn_v2_ours", "NCPN-v2 (Ours)"),
    ]:
        print(
            f"{lbl:<22} | {mean(agg[k]['pre_novel_acc']):6.2f}% {mean(agg[k]['pre_novel_gate']):6.2f}% | "
            f"{mean(agg[k]['post_novel_acc']):7.2f}% {mean(agg[k]['post_novel_gate']):6.2f}% | "
            f"{mean(agg[k]['final_avg_acc']):7.2f}% | {mean(agg[k]['forgetting']):6.2f}%"
        )

    avg_spd = {
        "ms_dense": round(mean([s["ms_dense"] for s in speed_measurements]), 3),
        "ms_sparse": round(mean([s["ms_sparse"] for s in speed_measurements]), 3),
        "speedup": round(mean([s["speedup"] for s in speed_measurements]), 2),
        "active_pct": round(mean([s["active_pct"] for s in speed_measurements]), 2),
    }
    print(
        f"\n  Wall-Clock Sparse Compaction (B=512): Dense Cortex = {avg_spd['ms_dense']:.3f} ms | "
        f"NCPN-v2 Sparse = {avg_spd['ms_sparse']:.3f} ms ({avg_spd['speedup']:.2f}x speedup at {avg_spd['active_pct']:.1f}% active)"
    )
    print(
        f"  Selective Wake-Up Check: While Novel Task t wakes gate at {mean(agg['ncpn_v2_ours']['pre_novel_gate']):.1f}%, "
        f"already-consolidated Prior Tasks stay asleep at {mean(agg['ncpn_v2_ours']['prior_pre_gate']):.1f}%!"
    )

    v2 = agg["ncpn_v2_ours"]
    s1_pass = (
        mean(v2["pre_novel_gate"]) > 70.0
        and mean(v2["pre_novel_acc"]) > 85.0
        and mean(v2["post_novel_gate"]) < 20.0
        and mean(v2["final_avg_acc"]) > 90.0
        and mean(v2["forgetting"]) < 2.0
        and avg_spd["speedup"] > 1.5
    )
    print(f"\n  >>> STAGE 1 VERDICT: {'GO (ALL KILL CRITERIA PASSED!)' if s1_pass else 'NO-GO'}")

    return {
        "summary": {k: {m: round(mean(vs), 2) for m, vs in d.items()} for k, d in agg.items()},
        "speed": avg_spd,
        "verdict": "GO" if s1_pass else "NO-GO",
    }


# =============================================================================
# STAGE 2: Anti-Feature-Soup Role-Filler Binding Ablation
# =============================================================================

class BindingClassifier(nn.Module):
    """
    Compares 4 binding operators at strictly matched latent width D=64:
      - "sum"   : Bag-of-features sum (fails feature soup!)
      - "concat": Concatenate all tokens + MLP (grows with K, poor OOD slot/composition transfer)
      - "hrr"   : Commutative FFT Circular Convolution (fixed width D, fails A->B vs B->A!)
      - "ghrr"  : Non-commutative Unit-Quaternion SU(2)^{D/4} binding (fixed width D!)
    """

    def __init__(self, n_vocab: int, dim: int, mode: str, n_pairs: int):
        super().__init__()
        self.mode = mode
        self.dim = dim
        self.n_pairs = n_pairs
        self.emb = nn.Embedding(n_vocab, dim)
        self.hrr = HRRBinding(dim)
        self.ghrr = GHRRBinding(dim)

        # Query encoder produces a fixed-width D query representation too
        in_dim = dim * (2 * n_pairs + 2) if mode == "concat" else dim * 2
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, 2),
        )

    def _encode_pair(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.mode == "sum":
            return a + b
        if self.mode == "hrr":
            return self.hrr.bind(a, b)
        if self.mode == "ghrr":
            return self.ghrr.bind(a, b)
        raise ValueError(self.mode)

    def forward(self, roles: torch.Tensor, fillers: torch.Tensor, q_role: torch.Tensor, q_filler: torch.Tensor):
        # roles, fillers: (B, K); q_role, q_filler: (B,)
        er = self.emb(roles)      # (B, K, D)
        ef = self.emb(fillers)    # (B, K, D)
        eqr = self.emb(q_role)    # (B, D)
        eqf = self.emb(q_filler)  # (B, D)

        if self.mode == "concat":
            scene = torch.cat([er.reshape(er.shape[0], -1), ef.reshape(ef.shape[0], -1)], dim=-1)
            query = torch.cat([eqr, eqf], dim=-1)
            return self.mlp(torch.cat([scene, query], dim=-1))

        # Fixed-width D scene bundle s_t = sum_i bind(Role_i, Filler_i)
        s_t = self._encode_pair(er, ef).sum(dim=1) / math.sqrt(float(self.n_pairs))  # (B, D)
        q_t = self._encode_pair(eqr, eqf)  # (B, D)
        # Also expose elementwise binding correlation (s_t * q_t) so classifier sees exact match similarity!
        return self.mlp(torch.cat([s_t * q_t, s_t - q_t], dim=-1))


def make_binding_dataset(
    n_samples: int,
    n_entities: int,
    k_pairs: int,
    asymmetric: bool,
    held_out_pairs: set,
    split: str,
    seed: int,
):
    """
    Generates hard negative pairs where the EXACT same bag of entities appears in the scene,
    just swapped across roles (Benchmark 2A) OR reversed in direction A->B vs B->A (Benchmark 2B)!
    """
    g = torch.Generator().manual_seed(seed)
    roles_list, fillers_list, qr_list, qf_list, y_list = [], [], [], [], []
    half = n_entities // 2

    while len(y_list) < n_samples:
        if not asymmetric:
            # 2A: Disjoint Role vocab [0..half-1] and Filler vocab [half..n_entities-1]
            perm_r = torch.randperm(half, generator=g)[:k_pairs]
            perm_f = torch.randperm(half, generator=g)[:k_pairs] + half
            pos_pair = (int(perm_r[0].item()), int(perm_f[0].item()))
            neg_pair = (int(perm_r[0].item()), int(perm_f[1].item()))  # SWAPPED filler from same scene!
        else:
            # 2B: Shared entity vocab [0..n_entities-1], directed pairs (A -> B)!
            # Hard negative is the EXACT REVERSED pair (B -> A)!
            perm = torch.randperm(n_entities, generator=g)[: 2 * k_pairs]
            perm_r = perm[:k_pairs]
            perm_f = perm[k_pairs : 2 * k_pairs]
            pos_pair = (int(perm_r[0].item()), int(perm_f[0].item()))
            neg_pair = (int(perm_f[0].item()), int(perm_r[0].item()))  # REVERSED A->B vs B->A!

        is_pos = (len(y_list) % 2 == 0)
        q_pair = pos_pair if is_pos else neg_pair
        in_ho = q_pair in held_out_pairs
        if split == "train" and in_ho:
            continue
        if split == "ood" and not in_ho:
            continue

        # Randomize slot order inside scene so Concat cannot memorize slot 0!
        shuf = torch.randperm(k_pairs, generator=g)
        roles_list.append(perm_r[shuf])
        fillers_list.append(perm_f[shuf])
        qr_list.append(q_pair[0])
        qf_list.append(q_pair[1])
        y_list.append(1 if is_pos else 0)

    return (
        torch.stack(roles_list),
        torch.stack(fillers_list),
        torch.tensor(qr_list, dtype=torch.long),
        torch.tensor(qf_list, dtype=torch.long),
        torch.tensor(y_list, dtype=torch.long),
    )


def eval_stage2(seeds: List[int] = [0, 1, 2]) -> Dict:
    print("\n" + "=" * 90)
    print("STAGE 2 GO/NO-GO: Fixed-Width Role-Filler Binding (Anti-Feature-Soup + Non-Commutativity)")
    print("=" * 90)

    modes = ["sum", "concat", "hrr", "ghrr"]
    res_2a_id = {m: [] for m in modes}
    res_2a_ood = {m: [] for m in modes}
    res_2b_asym = {m: [] for m in modes}

    for seed in seeds:
        # Hold out 25% of (Role, Filler) pairs for OOD compositional generalization!
        n_ent = 16
        half = n_ent // 2
        g_ho = torch.Generator().manual_seed(seed + 99)
        ho_2a = set()
        for r in range(half):
            for f in range(half, n_ent):
                if torch.rand(1, generator=g_ho).item() < 0.25:
                    ho_2a.add((r, f))

        tr_2a = make_binding_dataset(2400, n_ent, 3, False, ho_2a, "train", seed * 10 + 1)
        te_2a_id = make_binding_dataset(600, n_ent, 3, False, ho_2a, "train", seed * 10 + 2)
        te_2a_ood = make_binding_dataset(600, n_ent, 3, False, ho_2a, "ood", seed * 10 + 3)

        tr_2b = make_binding_dataset(2400, 12, 2, True, set(), "train", seed * 10 + 4)
        te_2b = make_binding_dataset(600, 12, 2, True, set(), "train", seed * 10 + 5)

        for mode in modes:
            # --- 2A: Swapped-Attribute Feature Soup + OOD Composition ---
            set_seed(seed)
            m2a = BindingClassifier(n_vocab=n_ent, dim=64, mode=mode, n_pairs=3)
            opt = torch.optim.AdamW(m2a.parameters(), lr=3e-3, weight_decay=1e-4)
            m2a.train()
            N = tr_2a[0].shape[0]
            for epoch in range(25):
                perm = torch.randperm(N)
                for i in range(0, N, 128):
                    idx = perm[i : i + 128]
                    lg = m2a(tr_2a[0][idx], tr_2a[1][idx], tr_2a[2][idx], tr_2a[3][idx])
                    loss = F.cross_entropy(lg, tr_2a[4][idx])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            m2a.eval()
            with torch.no_grad():
                acc_id = (m2a(*te_2a_id[:4]).argmax(-1) == te_2a_id[4]).float().mean().item()
                acc_ood = (m2a(*te_2a_ood[:4]).argmax(-1) == te_2a_ood[4]).float().mean().item()
            res_2a_id[mode].append(100.0 * acc_id)
            res_2a_ood[mode].append(100.0 * acc_ood)

            # --- 2B: Asymmetric Directed Relations (A->B vs B->A) ---
            set_seed(seed)
            m2b = BindingClassifier(n_vocab=12, dim=64, mode=mode, n_pairs=2)
            opt2 = torch.optim.AdamW(m2b.parameters(), lr=3e-3, weight_decay=1e-4)
            m2b.train()
            N2 = tr_2b[0].shape[0]
            for epoch in range(25):
                perm = torch.randperm(N2)
                for i in range(0, N2, 128):
                    idx = perm[i : i + 128]
                    lg = m2b(tr_2b[0][idx], tr_2b[1][idx], tr_2b[2][idx], tr_2b[3][idx])
                    loss = F.cross_entropy(lg, tr_2b[4][idx])
                    opt2.zero_grad()
                    loss.backward()
                    opt2.step()
            m2b.eval()
            with torch.no_grad():
                acc_2b = (m2b(*te_2b[:4]).argmax(-1) == te_2b[4]).float().mean().item()
            res_2b_asym[mode].append(100.0 * acc_2b)

    def mean(xs):
        return sum(xs) / len(xs)

    print(f"\n{'Binding Operator (D=64)':<28} | {'Width':>7} | {'2A: Swap-ID':>11} | {'2A: OOD-Comp':>12} | {'2B: A->B vs B->A':>16}")
    print("-" * 86)
    widths = {"sum": "D (64)", "concat": "2KD+2D", "hrr": "D (64)", "ghrr": "D (64)"}
    names = {
        "sum": "Bag-of-Features Sum",
        "concat": "Concat + MLP",
        "hrr": "HRR (Circular Conv, Comm.)",
        "ghrr": "GHRR (Quaternion, NCPN v2)",
    }
    summary = {}
    for m in modes:
        v_id, v_ood, v_as = mean(res_2a_id[m]), mean(res_2a_ood[m]), mean(res_2b_asym[m])
        summary[m] = {"swap_id": round(v_id, 2), "ood_comp": round(v_ood, 2), "asym_rel": round(v_as, 2)}
        print(f"{names[m]:<28} | {widths[m]:>7} | {v_id:10.2f}% | {v_ood:11.2f}% | {v_as:15.2f}%")

    s2_pass = (
        summary["ghrr"]["swap_id"] - summary["sum"]["swap_id"] > 30.0
        and summary["ghrr"]["asym_rel"] - summary["hrr"]["asym_rel"] > 15.0
        and summary["ghrr"]["ood_comp"] >= summary["concat"]["ood_comp"] - 1.0
    )
    print(f"\n  >>> STAGE 2 VERDICT: {'GO (GHRR BEATS SUM, HRR, AND CONCAT ON OOD AT FIXED D!)' if s2_pass else 'NO-GO'}")
    return {"summary": summary, "verdict": "GO" if s2_pass else "NO-GO"}


# =============================================================================
# STAGE 3: 2D Cortical Topography (TopoLoss) vs Unstructured MoE & v1 Exploding SOM
# =============================================================================

def eval_stage3(seeds: List[int] = [0, 1, 2]) -> Dict:
    print("\n" + "=" * 90)
    print("STAGE 3 GO/NO-GO: 2D Cortical Topography (TopoLoss) vs Unstructured MoE & v1 SOM")
    print("=" * 90)

    # --- 3A: Stability Test — v1 L_topology coordinate explosion vs bounded v2 TopoLoss ---
    set_seed(0)
    coords = nn.Parameter(torch.randn(16, 2) * 0.5)
    # Realistic block-diagonal co-activation matrix (4 clusters of 4 modules; cross-cluster A_ij = 0)
    coact = torch.zeros(16, 16)
    for c in range(4):
        coact[4 * c : 4 * (c + 1), 4 * c : 4 * (c + 1)] = 0.25
    opt_c = torch.optim.SGD([coords], lr=0.1)
    init_radius = coords.norm(dim=-1).max().item()
    for _ in range(200):
        l_v1 = compute_v1_topology_loss(coords, coact, eps=1e-2)
        opt_c.zero_grad()
        l_v1.backward()
        opt_c.step()
    final_radius = coords.norm(dim=-1).max().item()
    # Check Gaussian diffusion weight between unconnected clusters at sigma=0.5
    c0_mean = coords[0:4].mean(dim=0)
    c1_mean = coords[4:8].mean(dim=0)
    inter_dist = (c0_mean - c1_mean).norm().item()
    print(
        f"\n  [3A] v1 L_topology Stability (200 steps): max ||p_i|| grew {init_radius:.2f} -> {final_radius:.2f} "
        f"(inter-cluster dist = {inter_dist:.2f}, Gaussian exp(-d^2/2sig^2) -> {math.exp(-inter_dist**2 / 0.5):.2e})"
    )

    # --- 3B: 4x4 = 16 Experts (Top-4 matched FLOPs): Unstructured MoE vs 2D TopoPatch + TopoLoss ---
    metrics = {
        "moe_topk": {"clean": [], "w_noise_010": [], "w_noise_020": [], "x_noise_08": [], "adj_sim": [], "far_sim": [], "ms": []},
        "topo_patch": {"clean": [], "w_noise_010": [], "w_noise_020": [], "x_noise_08": [], "adj_sim": [], "far_sim": [], "ms": []},
    }

    for seed in seeds:
        set_seed(seed)
        data = ContinualStreamData(d_in=64, n_tasks=5, classes_per_task=4, seed=seed)
        splits = [data.get_task_splits(t, seed) for t in range(5)]
        X_tr = torch.cat([s["train"][0] for s in splits], dim=0)
        Y_tr = torch.cat([s["train"][1] for s in splits], dim=0)
        X_te = torch.cat([s["test"][0] for s in splits], dim=0)
        Y_te = torch.cat([s["test"][1] for s in splits], dim=0)

        for mode in ("moe_topk", "topo_patch"):
            set_seed(seed)
            net = TopographicExpertCortex(d_in=64, d_hidden=64, n_classes=20, grid_h=4, grid_w=4, mode=mode)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
            net.train()
            N = X_tr.shape[0]
            for epoch in range(40):
                perm = torch.randperm(N)
                for i in range(0, N, 128):
                    idx = perm[i : i + 128]
                    lg, _ = net(X_tr[idx], top_k=4)
                    loss = F.cross_entropy(lg, Y_tr[idx])
                    if mode == "topo_patch":
                        loss = loss + 0.5 * net.topoloss()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            net.eval()
            with torch.no_grad():
                clean_acc = (net(X_te, top_k=4)[0].argmax(-1) == Y_te).float().mean().item()
                # Input corruption robustness
                g_n = torch.Generator().manual_seed(seed + 777)
                X_corrupt = X_te + torch.randn(X_te.shape, generator=g_n) * 0.8
                xnoise_acc = (net(X_corrupt, top_k=4)[0].argmax(-1) == Y_te).float().mean().item()

                # Weight perturbation robustness (averaged over 5 random weight perturbations)
                w_accs = {}
                for sig in (0.10, 0.20):
                    vals = []
                    for p_i in range(5):
                        gp = torch.Generator().manual_seed(seed * 100 + p_i)
                        w1_orig, w2_orig = net.W1.data.clone(), net.W2.data.clone()
                        net.W1.data.add_(torch.randn(net.W1.shape, generator=gp) * sig)
                        net.W2.data.add_(torch.randn(net.W2.shape, generator=gp) * sig)
                        vals.append((net(X_te, top_k=4)[0].argmax(-1) == Y_te).float().mean().item())
                        net.W1.data.copy_(w1_orig)
                        net.W2.data.copy_(w2_orig)
                    w_accs[sig] = sum(vals) / len(vals)

                # Spatial smoothness: mean cosine similarity of 4-connected grid neighbors vs distant pairs
                sheet = net.cortical_sheet()  # (4, 4, P)
                adj_sims, far_sims = [], []
                for y1 in range(4):
                    for x1 in range(4):
                        for y2 in range(4):
                            for x2 in range(4):
                                d1 = abs(y1 - y2) + abs(x1 - x2)
                                if d1 == 1:
                                    adj_sims.append(F.cosine_similarity(sheet[y1, x1], sheet[y2, x2], dim=0).item())
                                elif d1 >= 4:
                                    far_sims.append(F.cosine_similarity(sheet[y1, x1], sheet[y2, x2], dim=0).item())

                # Forward wall-clock latency (B=512)
                X_bench = X_te[:512]
                for _ in range(10):
                    _ = net(X_bench, top_k=4)
                t0 = time.perf_counter()
                for _ in range(100):
                    _ = net(X_bench, top_k=4)
                ms = (time.perf_counter() - t0) * 1000.0 / 100.0

            metrics[mode]["clean"].append(100.0 * clean_acc)
            metrics[mode]["w_noise_010"].append(100.0 * w_accs[0.10])
            metrics[mode]["w_noise_020"].append(100.0 * w_accs[0.20])
            metrics[mode]["x_noise_08"].append(100.0 * xnoise_acc)
            metrics[mode]["adj_sim"].append(sum(adj_sims) / len(adj_sims))
            metrics[mode]["far_sim"].append(sum(far_sims) / len(far_sims))
            metrics[mode]["ms"].append(ms)

    def mean(xs):
        return sum(xs) / len(xs)

    print(
        f"\n{'4x4 Expert Router (Top-4)':<26} | {'Clean':>7} | {'W-Noise.1':>9} | {'W-Noise.2':>9} | "
        f"{'X-Noise.8':>9} | {'AdjCos':>7} | {'FarCos':>7} | {'ms':>6}"
    )
    print("-" * 94)
    summary = {}
    for mode, lbl in [("moe_topk", "Unstructured Top-4 MoE"), ("topo_patch", "2D TopoPatch + TopoLoss")]:
        s = {k: round(mean(v), 3) for k, v in metrics[mode].items()}
        summary[mode] = s
        print(
            f"{lbl:<26} | {s['clean']:6.2f}% | {s['w_noise_010']:8.2f}% | {s['w_noise_020']:8.2f}% | "
            f"{s['x_noise_08']:8.2f}% | {s['adj_sim']:7.3f} | {s['far_sim']:7.3f} | {s['ms']:6.2f}"
        )

    # Pre-registered strict Stage 3 decision: keep ONLY if TopoPatch beats MoE by >= +1.5% on robustness OR >= 1.1x faster at matched clean acc!
    robust_gain = max(
        summary["topo_patch"]["w_noise_020"] - summary["moe_topk"]["w_noise_020"],
        summary["topo_patch"]["x_noise_08"] - summary["moe_topk"]["x_noise_08"],
    )
    clean_ok = summary["topo_patch"]["clean"] >= summary["moe_topk"]["clean"] - 1.0
    speed_gain = summary["moe_topk"]["ms"] / max(summary["topo_patch"]["ms"], 1e-6)
    s3_pass = clean_ok and (robust_gain >= 1.5 or speed_gain >= 1.10)
    print(
        f"\n  >>> STAGE 3 VERDICT: {'GO (TopoLoss earns its keep!)' if s3_pass else 'NO-GO (Drop 2D Topography; use lean Top-k MoE!)'} "
        f"[robust_gain={robust_gain:+.2f}pp, speed_ratio={speed_gain:.2f}x]"
    )
    return {
        "v1_som_stability": {
            "init_radius": round(init_radius, 3),
            "final_radius": round(final_radius, 3),
            "inter_cluster_dist": round(inter_dist, 3),
        },
        "summary": summary,
        "verdict": "GO" if s3_pass else "NO-GO",
    }


def main() -> None:
    t0 = time.perf_counter()
    r1 = eval_stage1(seeds=[0, 1, 2])
    r2 = eval_stage2(seeds=[0, 1, 2])
    r3 = eval_stage3(seeds=[0, 1, 2])
    elapsed = time.perf_counter() - t0

    out = {
        "stage1_self_amortizing_continual": r1,
        "stage2_role_filler_binding": r2,
        "stage3_2d_topography": r3,
        "total_runtime_sec": round(elapsed, 2),
    }
    with open("results_gonogo.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 90)
    print(f"ALL 3 GO/NO-GO STAGES COMPLETE in {elapsed:.1f}s -> Saved results_gonogo.json")
    print(
        f"  Stage 1 (Self-Amortizing Compute): {r1['verdict']}\n"
        f"  Stage 2 (GHRR Fixed-D Binding)   : {r2['verdict']}\n"
        f"  Stage 3 (2D Cortical Topography) : {r3['verdict']}"
    )
    print("=" * 90)


if __name__ == "__main__":
    main()
