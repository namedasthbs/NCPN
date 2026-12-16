"""
Real-World Continual Learning & Adaptive Compute Benchmark for Lean NCPN v2.1
==============================================================================
Track A: Split-CIFAR-100 (10 Tasks x 10 Classes = 100 Real Natural Image Classes,
         50,000 train / 10,000 test, Frozen CLIP ViT-B/32 stem, ZERO Task-ID Oracle,
         3 Random Class-Order Seeds, Strict 20 Exemplars/Class Memory Budget).

Head-to-Head Published Baselines:
  1. Joint-Oracle        : IID multi-task upper bound on all 100 classes simultaneously
  2. Sequential-Core     : Monolithic always-on Deep Cortex (100% Cortex FLOPs)
  3. EWC-Core            : Elastic Weight Consolidation (Kirkpatrick et al., PNAS 2017)
  4. MoD-Gate (c=25%)    : Mixture-of-Depths fixed-capacity routing (Raposo et al., 2024)
  5. Titans-MAC          : Online gradient-surprise neural memory-as-context (Behrouz et al., NeurIPS 2025)
  6. DualNet             : Fast-Slow CLS w/ FiLM coupling + replay (Pham et al., NeurIPS 2021)
  7. FSC-Net             : Fast-Slow Continual Network w/ EMA Slow + DER distillation (2025)
  8. NCPN-v2.1 (Ours)    : Lean 4-module NCPN v2.1 (SNGP + Scale-Inv Softmax_1 + Compaction + Curated Dreaming)
  9. Ablations           : NCPN-NoReplay, NCPN-NoSNGP, NCPN-NoCentering

Track A-Pareto  : Accuracy vs. Cortex FLOPs curve (NCPN-v2.1 tau sweep vs MoD-Gate capacity sweep)
Track A-Latency : Real wall-clock inference latency & compaction speedup on B=512 real CIFAR-100 test images
Track B         : Real CIFAR-100 CLIP Compositional Role-Filler Binding (D=512, 25 held-out unseen classes)
                  GHRR SU(2)^{128} vs HRR vs Concat+MLP vs Bag-of-Features Sum

Supports incremental JSON checkpointing & resume after every (method, seed) unit!

Run:
  /Users/htagore/Documents/research/HFPACache/.venv/bin/python -u -m ncpn.eval_cifar100_benchmark
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ncpn.models_real import (
    DualNetModel,
    FSCNetModel,
    LeanNCPNConfig,
    LeanNCPNv21,
    MoDGateModel,
    MonolithicCoreClassifier,
    TitansMACModel,
    select_herded_exemplars,
    spherical_jitter,
)
from ncpn.modules import GHRRBinding, HRRBinding


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "cifar100_clip_vitb32.pt"
CKPT_PATH = ROOT / "results_cifar100_real.json"
RESUME_MD = ROOT / "RESUME_STATE.md"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)


def compute_auroc(scores_pos: torch.Tensor, scores_neg: torch.Tensor) -> float:
    """Exact Mann-Whitney U AUROC (no sklearn dependency required!)."""
    s_pos = scores_pos.detach().cpu().float()
    s_neg = scores_neg.detach().cpu().float()
    scores = torch.cat([s_pos, s_neg], dim=0)
    labels = torch.cat([torch.ones_like(s_pos), torch.zeros_like(s_neg)], dim=0)
    order = torch.argsort(scores, descending=True)
    y = labels[order]
    n_pos = float(s_pos.numel())
    n_neg = float(s_neg.numel())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    tp = torch.cumsum(y, dim=0)
    fp = torch.cumsum(1.0 - y, dim=0)
    tpr = torch.cat([torch.zeros(1), tp / n_pos])
    fpr = torch.cat([torch.zeros(1), fp / n_neg])
    return float(torch.trapz(tpr, fpr).item())


def load_split_cifar100(seed: int, n_tasks: int = 10) -> List[Dict[str, torch.Tensor]]:
    """
    Loads cached CLIP ViT-B/32 CIFAR-100 embeddings and partitions the 100 fine classes
    into 10 disjoint tasks (10 classes/task) using a reproducible seed-dependent class order.
    Labels are remapped to 0..99 in task arrival order for clean reporting (zero task-ID oracle at test!).
    """
    d = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
    X_tr, Y_tr = d["train_embeds"].float(), d["train_fine"].long()
    X_te, Y_te = d["test_embeds"].float(), d["test_fine"].long()

    g = torch.Generator().manual_seed(seed * 997 + 42)
    class_order = torch.randperm(100, generator=g)
    remap = torch.empty(100, dtype=torch.long)
    remap[class_order] = torch.arange(100, dtype=torch.long)

    Y_tr_r = remap[Y_tr]
    Y_te_r = remap[Y_te]

    tasks = []
    cpt = 100 // n_tasks
    for t in range(n_tasks):
        c0, c1 = t * cpt, (t + 1) * cpt
        m_tr = (Y_tr_r >= c0) & (Y_tr_r < c1)
        m_te = (Y_te_r >= c0) & (Y_te_r < c1)
        tasks.append(
            {
                "X_tr": X_tr[m_tr],
                "Y_tr": Y_tr_r[m_tr],
                "X_te": X_te[m_te],
                "Y_te": Y_te_r[m_te],
                "classes": list(range(c0, c1)),
            }
        )
    return tasks


def build_task_exemplars(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    classes: List[int],
    ex_per_class: int = 20,
    include_mean_proto: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select strictly <= ex_per_class exemplars per class via iCaRL herding."""
    xs, ys, ics = [], [], []
    for c in classes:
        xc = X_tr[Y_tr == c]
        ex = select_herded_exemplars(xc, ex_per_class, include_mean_proto=include_mean_proto)
        xs.append(ex)
        ys.append(torch.full((ex.shape[0],), c, dtype=torch.long))
        ic = torch.zeros(ex.shape[0], dtype=torch.bool)
        if include_mean_proto and ex.shape[0] > 0:
            ic[0] = True
        ics.append(ic)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(ics, dim=0)


# =============================================================================
# NCPN v2.1 Training & Self-Calibration Helpers (STRICTLY Zero Leakage from T1..T9!)
# =============================================================================

@torch.no_grad()
def build_ncpn_class_packets(
    X_c: torch.Tensor,
    Y: torch.Tensor,
    classes: List[int],
    ex_per_class: int = 20,
) -> Dict[str, torch.Tensor]:
    """
    Strictly <= ex_per_class (20) vectors/class total budget:
      - 18 herded real exemplars/class
      - 1 normalized class centroid/class
      - 1 diagonal feature std vector/class (for Generative Sleep Dreaming N(mu_c, sigma_c^2 I)!)
    Total = 18 + 1 + 1 = 20 vectors/class (EXACTLY matched to all replay baselines!).
    """
    n_ex = max(1, ex_per_class - 2)
    ex_xs, ex_ys = [], []
    c_xs, c_stds, c_ys = [], [], []
    for c in classes:
        xc = X_c[Y == c]
        ex = select_herded_exemplars(xc, n_ex, include_mean_proto=False)
        ex_xs.append(ex)
        ex_ys.append(torch.full((ex.shape[0],), c, dtype=torch.long))

        mu = F.normalize(xc.mean(dim=0, keepdim=True), dim=-1)
        sd = xc.std(dim=0, keepdim=True).clamp(min=0.01, max=0.25)
        c_xs.append(mu)
        c_stds.append(sd)
        c_ys.append(torch.tensor([c], dtype=torch.long))

    return {
        "ex_x": torch.cat(ex_xs, dim=0),
        "ex_y": torch.cat(ex_ys, dim=0),
        "c_x": torch.cat(c_xs, dim=0),
        "c_std_x": torch.cat(c_stds, dim=0),
        "c_y": torch.cat(c_ys, dim=0),
    }


def calibrate_and_init_ncpn_on_task0(
    model: LeanNCPNv21, X_t0: torch.Tensor, Y_t0: torch.Tensor, seed: int
) -> Dict[str, float]:
    """
    Uses ONLY Task 0's training split (classes 0..9):
      1. Fits Task-0 anisotropy cone centering (if enabled).
      2. Auto-calibrates gate_tau via an internal 5-known vs 5-pseudo-novel split inside Task 0
         (ZERO peeking at Tasks 1..9 or ANY test data!).
      3. Meta-trains Deep Cortex ONCE on Task 0 (norm-bounded Hopfield energy-descent pondering),
         then FREEZES Deep Cortex permanently for Tasks 1..9!
    """
    model.fit_task0_centering(X_t0)
    X0_c = model.preprocess(X_t0)

    # --- 1. Zero-Leakage Internal 5-Known vs 5-Pseudo-Novel Calibration on Task 0 ---
    m_known = Y_t0 < 5
    m_novel = Y_t0 >= 5
    Xk_all, Yk_all = X0_c[m_known], Y_t0[m_known]
    Xn_all = X0_c[m_novel]

    n_k = Xk_all.shape[0]
    g = torch.Generator().manual_seed(seed + 101)
    perm_k = torch.randperm(n_k, generator=g)
    cut = int(0.8 * n_k)
    Xk_tr, Yk_tr = Xk_all[perm_k[:cut]], Yk_all[perm_k[:cut]]
    Xk_va = Xk_all[perm_k[cut:]]

    cal_model = copy.deepcopy(model)
    opt_cal = torch.optim.AdamW(cal_model.periphery.parameters(), lr=3e-3, weight_decay=1e-4)
    cal_model.train()
    for _ in range(10):
        p = torch.randperm(Xk_tr.shape[0])
        for i in range(0, Xk_tr.shape[0], 128):
            idx = p[i : i + 128]
            out = cal_model.periphery(Xk_tr[idx])
            loss = F.cross_entropy(out["logits"], Yk_tr[idx]) + 1.0 * out["cos_err"].mean()
            opt_cal.zero_grad()
            loss.backward()
            opt_cal.step()

    cal_model.eval()
    with torch.no_grad():
        pkt = build_ncpn_class_packets(Xk_tr, Yk_tr, list(range(5)), ex_per_class=model.cfg.ex_per_class)
        p_ex = cal_model.periphery(pkt["ex_x"])
        p_c = cal_model.periphery(pkt["c_x"])
        # Compute per-class similarity radial stats in u_ood space
        sim_means, sim_stds = [], []
        for idx_c, c in enumerate(range(5)):
            uc = cal_model.periphery(Xk_tr[Yk_tr == c])["u_ood"]
            cc = p_c["u_ood"][idx_c : idx_c + 1]
            s = (uc @ cc.T).squeeze(-1)
            sim_means.append(s.mean())
            sim_stds.append(s.std().clamp_min(0.05))
        cal_model.memory.write_ltm(
            pkt["ex_x"],
            p_ex["u_ood"],
            cal_model.cortex.encode_key(pkt["ex_x"]),
            pkt["ex_y"],
            pkt["c_x"],
            pkt["c_std_x"],
            p_c["u_ood"],
            cal_model.cortex.encode_key(pkt["c_x"]),
            pkt["c_y"],
            torch.stack(sim_means),
            torch.stack(sim_stds),
        )
        # Calibrate gate_tau targeting ~12% ID false-wake rate on consolidated tasks (M_epi empty)
        H_id, _ = cal_model.compute_surprise(cal_model.periphery(Xk_va))
        H_od, _ = cal_model.compute_surprise(cal_model.periphery(Xn_all[:500]))
        auto_tau = float(torch.quantile(H_id, 0.88).item())
        auto_tau = max(0.32, min(0.55, auto_tau))
        model.gate_tau = auto_tau

    # --- 2. Meta-Train Deep Cortex ONCE on Task 0 (Norm-Bounded Energy-Descent Pondering) ---
    opt_c = torch.optim.AdamW(model.cortex.parameters(), lr=1.5e-3, weight_decay=1e-4)
    pkt0 = build_ncpn_class_packets(X0_c, Y_t0, list(range(10)), ex_per_class=model.cfg.ex_per_class)
    model.train()
    for _ in range(5):
        perm = torch.randperm(X0_c.shape[0])
        for i in range(0, X0_c.shape[0], 256):
            idx = perm[i : i + 256]
            xq, yq = X0_c[idx], Y_t0[idx]
            model.memory.clear_episodic()
            with torch.no_grad():
                model.memory.write_episodic(
                    pkt0["ex_x"],
                    model.cortex.encode_key(pkt0["ex_x"]),
                    pkt0["ex_y"],
                    model.periphery(pkt0["c_x"])["u_ood"],
                    model.cortex.encode_key(pkt0["c_x"]),
                    pkt0["c_y"],
                )
            out = model.cortex(xq, model.memory, top_k=model.cfg.top_k_retrieve)
            loss = F.cross_entropy(out["logits"], yq)
            opt_c.zero_grad()
            loss.backward()
            opt_c.step()

    model.memory.clear_episodic()
    for p in model.cortex.parameters():
        p.requires_grad_(False)

    return {
        "auto_tau": round(model.gate_tau, 4),
        "cal_H_id_med": round(float(H_id.median().item()), 4),
        "cal_H_ood_med": round(float(H_od.median().item()), 4),
    }


def ncpn_dream_consolidate(
    model: LeanNCPNv21,
    X_task_raw: torch.Tensor,
    Y_task: torch.Tensor,
    task_classes: List[int],
    task_id: int,
    dream_steps: int = 220,
    lr: float = 3e-3,
) -> Dict[str, float]:
    """
    State 3: Offline Generative Curated Dreaming (NCPN v2.2).
      - Deep Cortex stays 100% FROZEN and serves as ~70%-accurate associative Teacher over M_LTM union M_epi!
      - Synthesizes Class-Balanced Sleep Dreams combining:
          * Current task waking stream (curated under frozen Cortex teacher)
          * 50% Real Herded LTM Exemplars (w/ spherical jitter) + 50% Generative Gaussian Sleep Dreams
            sampled from stored per-class (centroid, diag_std) — strictly within 20 vectors/class!
      - Consolidates strictly 20 vectors/class (18 herded + 1 centroid + 1 diag_std) into M_LTM & clears M_epi.
    """
    X_new_c = model.preprocess(X_task_raw)

    # Step 1: Frozen Deep Cortex teacher targets
    model.eval()
    with torch.no_grad():
        c0 = model.cortex(X_new_c, model.memory, top_k=model.cfg.top_k_retrieve)
        T_logits_new = c0["logits"].detach()
        T_h_new = c0["h_core"].detach()

    # Step 2: Gather LTM replay bank & generative stats (if task_id > 0 and replay enabled)
    has_ltm = model.cfg.use_replay and (model.memory.ltm_count > 0)
    if has_ltm:
        X_old_ex = model.memory.ltm_x[: model.memory.ltm_count].clone()
        Y_old_ex = model.memory.ltm_y[: model.memory.ltm_count].clone()
        C_old_mu = model.memory.ltm_c_x[: model.memory.ltm_cls_count].clone()
        C_old_sd = model.memory.ltm_c_std_x[: model.memory.ltm_cls_count].clone()
        C_old_y = model.memory.ltm_c_y[: model.memory.ltm_cls_count].clone()
        with torch.no_grad():
            c_old_ex = model.cortex(X_old_ex, model.memory, top_k=model.cfg.top_k_retrieve)
            T_lg_old_ex = c_old_ex["logits"].detach()
            T_h_old_ex = c_old_ex["h_core"].detach()

    # Step 3: Optimize ONLY Periphery + dream_proj
    params = list(model.periphery.parameters()) + list(model.dream_proj.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    model.train()
    temp = 2.0
    n_new = X_new_c.shape[0]

    for _ in range(dream_steps):
        # Strictly class-balanced dreaming: new task batch + proportional old-task real + generative dream batch!
        bs_new = 96
        idx_n = torch.randint(0, n_new, (bs_new,))
        xn = spherical_jitter(X_new_c[idx_n], model.cfg.jitter_sigma * 0.4)
        yn = Y_task[idx_n]
        t_lgn = T_logits_new[idx_n]
        t_hn = T_h_new[idx_n]

        p_new = model.periphery(xn)
        ce_new = F.cross_entropy(p_new["logits"], yn)
        kl_new = F.kl_div(
            F.log_softmax(p_new["logits"] / temp, dim=-1),
            F.softmax(t_lgn / temp, dim=-1),
            reduction="batchmean",
        ) * (temp * temp)
        align_new = (1.0 - F.cosine_similarity(model.dream_proj(p_new["z"]), t_hn, dim=-1)).mean()
        pred_new = p_new["cos_err"].mean()
        loss_new = ce_new + 0.30 * kl_new + 0.20 * align_new + 0.8 * pred_new

        if has_ltm:
            # Half real spherical-jittered LTM exemplars + half Generative Gaussian Sleep Dreams!
            bs_old = min(512, max(96, 80 * task_id))
            bs_ex = bs_old // 2
            bs_gen = bs_old - bs_ex

            idx_o = torch.randint(0, X_old_ex.shape[0], (bs_ex,))
            xo_ex = spherical_jitter(X_old_ex[idx_o], model.cfg.jitter_sigma * 0.75)
            yo_ex = Y_old_ex[idx_o]
            t_lgo = T_lg_old_ex[idx_o]
            t_ho = T_h_old_ex[idx_o]

            # Generative Sleep Dreams from stored (centroid_c, diag_std_c): N(mu_c, (0.9 * sigma_c)^2)
            idx_c = torch.randint(0, C_old_mu.shape[0], (bs_gen,))
            xo_gen = F.normalize(C_old_mu[idx_c] + 0.90 * C_old_sd[idx_c] * torch.randn_like(C_old_mu[idx_c]), dim=-1)
            yo_gen = C_old_y[idx_c]

            xo_all = torch.cat([xo_ex, xo_gen], dim=0)
            yo_all = torch.cat([yo_ex, yo_gen], dim=0)
            p_old = model.periphery(xo_all)
            ce_old = F.cross_entropy(p_old["logits"], yo_all)
            kl_old = F.kl_div(
                F.log_softmax(p_old["logits"][:bs_ex] / temp, dim=-1),
                F.softmax(t_lgo / temp, dim=-1),
                reduction="batchmean",
            ) * (temp * temp)
            align_old = (1.0 - F.cosine_similarity(model.dream_proj(p_old["z"][:bs_ex]), t_ho, dim=-1)).mean()
            pred_old = p_old["cos_err"].mean()

            # Exact task-count weighting (1:t ratio) ensures EVERY class across 0..t gets EQUAL gradient mass!
            w_old = float(task_id)
            loss = (loss_new + w_old * (ce_old + 0.30 * kl_old + 0.15 * align_old + 0.8 * pred_old)) / (1.0 + w_old)
        else:
            loss = loss_new

        opt.zero_grad()
        loss.backward()
        opt.step()

    # Step 4: Consolidate strictly 20 vectors/class (18 herded + 1 centroid + 1 diag_std) into M_LTM & clear M_epi
    model.eval()
    with torch.no_grad():
        pkt = build_ncpn_class_packets(X_new_c, Y_task, task_classes, ex_per_class=model.cfg.ex_per_class)
        p_ex = model.periphery(pkt["ex_x"])
        p_c = model.periphery(pkt["c_x"])
        sim_means, sim_stds = [], []
        for idx_c, c in enumerate(task_classes):
            uc = model.periphery(X_new_c[Y_task == c])["u_ood"]
            cc = p_c["u_ood"][idx_c : idx_c + 1]
            s = (uc @ cc.T).squeeze(-1)
            sim_means.append(s.mean())
            sim_stds.append(s.std().clamp_min(0.05))
        model.memory.write_ltm(
            pkt["ex_x"],
            p_ex["u_ood"],
            model.cortex.encode_key(pkt["ex_x"]),
            pkt["ex_y"],
            pkt["c_x"],
            pkt["c_std_x"],
            p_c["u_ood"],
            model.cortex.encode_key(pkt["c_x"]),
            pkt["c_y"],
            torch.stack(sim_means),
            torch.stack(sim_stds),
        )
        model.memory.refresh_ltm_ood_keys(model.periphery)
        model.memory.clear_episodic()

    return {"ltm_classes": model.memory.ltm_cls_count, "ltm_exemplars": model.memory.ltm_count}


# =============================================================================
# Individual Method Runners (Identical 10-Task Split-CIFAR-100 Stream!)
# =============================================================================

def eval_all_seen(predict_fn, tasks: List[Dict], up_to_t: int) -> Tuple[List[float], List[float]]:
    """Evaluate accuracy and gate_rate on each task 0..up_to_t with ZERO task-ID oracle."""
    accs, gates = [], []
    with torch.no_grad():
        for k in range(up_to_t + 1):
            lg, g_rate = predict_fn(tasks[k]["X_te"])
            acc = float((lg.argmax(-1) == tasks[k]["Y_te"]).float().mean().item())
            accs.append(acc)
            gates.append(float(g_rate))
    return accs, gates


def run_joint_oracle(tasks: List[Dict], seed: int) -> Dict:
    set_seed(seed)
    X_all = torch.cat([t["X_tr"] for t in tasks], dim=0)
    Y_all = torch.cat([t["Y_tr"] for t in tasks], dim=0)
    model = MonolithicCoreClassifier()
    model.fit_task0_centering(tasks[0]["X_tr"])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    model.train()
    for _ in range(18):
        perm = torch.randperm(X_all.shape[0])
        for i in range(0, X_all.shape[0], 256):
            idx = perm[i : i + 256]
            loss = F.cross_entropy(model(X_all[idx]), Y_all[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    accs, _ = eval_all_seen(lambda x: (model(x), 1.0), tasks, 9)
    final_acc = 100.0 * sum(accs) / 10.0
    return {
        "final_acc": round(final_acc, 2),
        "avg_inc_acc": round(final_acc, 2),
        "forgetting": 0.0,
        "cortex_flops_pct": 100.0,
    }


def run_sequential_or_ewc(tasks: List[Dict], seed: int, use_ewc: bool = False) -> Dict:
    set_seed(seed)
    model = MonolithicCoreClassifier()
    model.fit_task0_centering(tasks[0]["X_tr"])
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

    fisher_acc: Dict[str, torch.Tensor] = {}
    star_params: Dict[str, torch.Tensor] = {}
    lam_ewc = 500.0

    inc_accs, peak_accs = [], [0.0] * 10
    for t in range(10):
        X_tr, Y_tr = tasks[t]["X_tr"], tasks[t]["Y_tr"]
        model.train()
        for _ in range(12):
            perm = torch.randperm(X_tr.shape[0])
            for i in range(0, X_tr.shape[0], 256):
                idx = perm[i : i + 256]
                loss = F.cross_entropy(model(X_tr[idx]), Y_tr[idx])
                if use_ewc and fisher_acc:
                    ewc_pen = 0.0
                    for name, p in model.named_parameters():
                        if p.requires_grad and name in fisher_acc:
                            ewc_pen = ewc_pen + (fisher_acc[name] * (p - star_params[name]).pow(2)).sum()
                    loss = loss + 0.5 * lam_ewc * ewc_pen
                opt.zero_grad()
                loss.backward()
                opt.step()

        if use_ewc:
            # Estimate diagonal Fisher on task t
            model.eval()
            cur_f = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
            n_sub = min(1024, X_tr.shape[0])
            for i in range(0, n_sub, 128):
                model.zero_grad()
                lg = model(X_tr[i : i + 128])
                loss_f = F.cross_entropy(lg, Y_tr[i : i + 128])
                loss_f.backward()
                for n, p in model.named_parameters():
                    if p.requires_grad and p.grad is not None:
                        cur_f[n] += p.grad.detach().pow(2) * (128.0 / n_sub)
            for n, p in model.named_parameters():
                if p.requires_grad:
                    fisher_acc[n] = fisher_acc.get(n, 0.0) + cur_f[n]
                    star_params[n] = p.detach().clone()

        model.eval()
        accs, _ = eval_all_seen(lambda x: (model(x), 1.0), tasks, t)
        peak_accs[t] = accs[t]
        inc_accs.append(sum(accs) / len(accs))

    final_accs, _ = eval_all_seen(lambda x: (model(x), 1.0), tasks, 9)
    forgetting = sum(max(0.0, peak_accs[t] - final_accs[t]) for t in range(9)) / 9.0
    return {
        "final_acc": round(100.0 * sum(final_accs) / 10.0, 2),
        "avg_inc_acc": round(100.0 * sum(inc_accs) / 10.0, 2),
        "forgetting": round(100.0 * forgetting, 2),
        "cortex_flops_pct": 100.0,
    }


def run_mod_gate(tasks: List[Dict], seed: int, capacity: float = 0.25, ex_per_class: int = 20) -> Tuple[Dict, MoDGateModel]:
    """Mixture-of-Depths fixed-capacity conditional compute + 20/class replay."""
    set_seed(seed)
    model = MoDGateModel(capacity=capacity)
    model.fit_task0_centering(tasks[0]["X_tr"])
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)

    buf_x, buf_y = [], []
    inc_accs, peak_accs, pre_novel_accs, pre_novel_gates = [], [0.0] * 10, [], []

    for t in range(10):
        # Measure Pre-Training Novel Wake-Up (MoD cannot wake up on novel tasks: fixed capacity!)
        if t > 0:
            model.eval()
            with torch.no_grad():
                o_pre = model(tasks[t]["X_te"])
                pre_novel_accs.append(float((o_pre["logits"].argmax(-1) == tasks[t]["Y_te"]).float().mean().item()))
                pre_novel_gates.append(float(o_pre["gate_rate"].item()))

        X_tr, Y_tr = tasks[t]["X_tr"], tasks[t]["Y_tr"]
        X_old = torch.cat(buf_x, dim=0) if buf_x else None
        Y_old = torch.cat(buf_y, dim=0) if buf_y else None

        model.train()
        for _ in range(140):
            idx_n = torch.randint(0, X_tr.shape[0], (128,))
            xn, yn = X_tr[idx_n], Y_tr[idx_n]
            out_n = model(xn)
            loss_n = F.cross_entropy(out_n["logits"], yn) + 0.5 * F.cross_entropy(out_n["peri_logits"], yn)
            if X_old is not None:
                bs_o = min(512, max(128, 64 * t))
                idx_o = torch.randint(0, X_old.shape[0], (bs_o,))
                xo, yo = X_old[idx_o], Y_old[idx_o]
                out_o = model(xo)
                loss_o = F.cross_entropy(out_o["logits"], yo) + 0.5 * F.cross_entropy(out_o["peri_logits"], yo)
                w = min(float(t), 5.0)
                loss = (loss_n + w * loss_o) / (1.0 + w)
            else:
                loss = loss_n
            opt.zero_grad()
            loss.backward()
            opt.step()

        ex_x, ex_y, _ = build_task_exemplars(X_tr, Y_tr, tasks[t]["classes"], ex_per_class=ex_per_class)
        buf_x.append(ex_x)
        buf_y.append(ex_y)

        model.eval()
        accs, _ = eval_all_seen(lambda x: (model(x)["logits"], model(x)["gate_rate"].item()), tasks, t)
        peak_accs[t] = accs[t]
        inc_accs.append(sum(accs) / len(accs))

    final_accs, final_gates = eval_all_seen(lambda x: (model(x)["logits"], model(x)["gate_rate"].item()), tasks, 9)
    forgetting = sum(max(0.0, peak_accs[t] - final_accs[t]) for t in range(9)) / 9.0
    res = {
        "final_acc": round(100.0 * sum(final_accs) / 10.0, 2),
        "avg_inc_acc": round(100.0 * sum(inc_accs) / 10.0, 2),
        "forgetting": round(100.0 * forgetting, 2),
        "pre_novel_acc": round(100.0 * sum(pre_novel_accs) / len(pre_novel_accs), 2),
        "pre_novel_gate": round(100.0 * sum(pre_novel_gates) / len(pre_novel_gates), 2),
        "cortex_flops_pct": round(100.0 * sum(final_gates) / len(final_gates), 2),
    }
    return res, model


def run_titans_mac(tasks: List[Dict], seed: int, ex_per_class: int = 20) -> Tuple[Dict, TitansMACModel]:
    """Titans Memory-as-Context (Behrouz et al., NeurIPS 2025) + 20/class replay."""
    set_seed(seed)
    model = TitansMACModel()
    model.fit_task0_centering(tasks[0]["X_tr"])
    slow_params = [
        p for n, p in model.named_parameters() if not n.startswith("mem_w") and not n.startswith("mem_b")
    ]
    opt_slow = torch.optim.AdamW(slow_params, lr=2e-3, weight_decay=1e-4)

    buf_x, buf_y = [], []
    inc_accs, peak_accs, pre_novel_accs = [], [0.0] * 10, []

    for t in range(10):
        X_tr, Y_tr = tasks[t]["X_tr"], tasks[t]["Y_tr"]
        ex_x, ex_y, _ = build_task_exemplars(X_tr, Y_tr, tasks[t]["classes"], ex_per_class=ex_per_class)

        # Online test-time gradient-surprise memory update on waking episodes (before slow backbone training!)
        for _ in range(10):
            model.surprise_memory_update(ex_x, ex_y, lr_theta=0.12, eta_mom=0.65, alpha_forget=0.001)

        if t > 0:
            model.eval()
            with torch.no_grad():
                pre_novel_accs.append(float((model(tasks[t]["X_te"]).argmax(-1) == tasks[t]["Y_te"]).float().mean().item()))

        X_old = torch.cat(buf_x, dim=0) if buf_x else None
        Y_old = torch.cat(buf_y, dim=0) if buf_y else None

        # Train slow MAC backbone + replay-stabilized neural memory
        model.train()
        for step in range(140):
            idx_n = torch.randint(0, X_tr.shape[0], (128,))
            xn, yn = X_tr[idx_n], Y_tr[idx_n]
            if X_old is not None:
                bs_o = min(512, max(128, 64 * t))
                idx_o = torch.randint(0, X_old.shape[0], (bs_o,))
                xo, yo = X_old[idx_o], Y_old[idx_o]
                if step % 3 == 0:
                    model.surprise_memory_update(
                        torch.cat([xn, xo], dim=0),
                        torch.cat([yn, yo], dim=0),
                        lr_theta=0.06,
                        eta_mom=0.70,
                        alpha_forget=0.0005,
                    )
                w = min(float(t), 5.0)
                loss = (F.cross_entropy(model(xn), yn) + w * F.cross_entropy(model(xo), yo)) / (1.0 + w)
            else:
                if step % 3 == 0:
                    model.surprise_memory_update(xn, yn, lr_theta=0.08, eta_mom=0.70, alpha_forget=0.0005)
                loss = F.cross_entropy(model(xn), yn)
            opt_slow.zero_grad()
            loss.backward()
            opt_slow.step()

        buf_x.append(ex_x)
        buf_y.append(ex_y)

        model.eval()
        accs, _ = eval_all_seen(lambda x: (model(x), 1.0), tasks, t)
        peak_accs[t] = accs[t]
        inc_accs.append(sum(accs) / len(accs))

    final_accs, _ = eval_all_seen(lambda x: (model(x), 1.0), tasks, 9)
    forgetting = sum(max(0.0, peak_accs[t] - final_accs[t]) for t in range(9)) / 9.0
    res = {
        "final_acc": round(100.0 * sum(final_accs) / 10.0, 2),
        "avg_inc_acc": round(100.0 * sum(inc_accs) / 10.0, 2),
        "forgetting": round(100.0 * forgetting, 2),
        "pre_novel_acc": round(100.0 * sum(pre_novel_accs) / len(pre_novel_accs), 2),
        "pre_novel_gate": 100.0,
        "cortex_flops_pct": 100.0,
    }
    return res, model


def run_dualnet(tasks: List[Dict], seed: int, ex_per_class: int = 20) -> Tuple[Dict, DualNetModel]:
    """DualNet Fast-Slow CLS with FiLM modulation + 20/class replay (Pham et al., NeurIPS 2021)."""
    set_seed(seed)
    model = DualNetModel()
    model.fit_task0_centering(tasks[0]["X_tr"])
    opt_slow = torch.optim.AdamW(model.slow.parameters(), lr=8e-4, weight_decay=1e-4)
    fast_params = [p for n, p in model.named_parameters() if not n.startswith("slow.")]
    opt_fast = torch.optim.AdamW(fast_params, lr=3e-3, weight_decay=1e-4)

    buf_x, buf_y = [], []
    inc_accs, peak_accs = [], [0.0] * 10

    for t in range(10):
        X_tr, Y_tr = tasks[t]["X_tr"], tasks[t]["Y_tr"]
        X_old = torch.cat(buf_x, dim=0) if buf_x else None
        Y_old = torch.cat(buf_y, dim=0) if buf_y else None

        model.train()
        for _ in range(150):
            idx_n = torch.randint(0, X_tr.shape[0], (128,))
            xn, yn = X_tr[idx_n], Y_tr[idx_n]
            on = model(xn)
            loss_n = F.cross_entropy(on["logits"], yn) + 0.5 * F.cross_entropy(on["slow_logits"], yn)
            if X_old is not None:
                bs_o = min(512, max(128, 64 * t))
                idx_o = torch.randint(0, X_old.shape[0], (bs_o,))
                xo, yo = X_old[idx_o], Y_old[idx_o]
                oo = model(xo)
                loss_o = F.cross_entropy(oo["logits"], yo) + 0.5 * F.cross_entropy(oo["slow_logits"], yo)
                w = min(float(t), 5.0)
                loss = (loss_n + w * loss_o) / (1.0 + w)
            else:
                loss = loss_n
            opt_slow.zero_grad()
            opt_fast.zero_grad()
            loss.backward()
            opt_slow.step()
            opt_fast.step()

        ex_x, ex_y, _ = build_task_exemplars(X_tr, Y_tr, tasks[t]["classes"], ex_per_class=ex_per_class)
        buf_x.append(ex_x)
        buf_y.append(ex_y)

        model.eval()
        accs, _ = eval_all_seen(lambda x: (model(x)["logits"], 1.0), tasks, t)
        peak_accs[t] = accs[t]
        inc_accs.append(sum(accs) / len(accs))

    final_accs, _ = eval_all_seen(lambda x: (model(x)["logits"], 1.0), tasks, 9)
    forgetting = sum(max(0.0, peak_accs[t] - final_accs[t]) for t in range(9)) / 9.0
    res = {
        "final_acc": round(100.0 * sum(final_accs) / 10.0, 2),
        "avg_inc_acc": round(100.0 * sum(inc_accs) / 10.0, 2),
        "forgetting": round(100.0 * forgetting, 2),
        "cortex_flops_pct": 100.0,
    }
    return res, model


def run_fscnet(tasks: List[Dict], seed: int, ex_per_class: int = 20) -> Tuple[Dict, FSCNetModel]:
    """FSC-Net: Fast Working Cortex + Slow EMA Semantic Cortex + Dark Experience Replay (2025)."""
    set_seed(seed)
    model = FSCNetModel()
    model.fit_task0_centering(tasks[0]["X_tr"])
    opt = torch.optim.AdamW(model.fast_cortex.parameters(), lr=2e-3, weight_decay=1e-4)

    buf_x, buf_y, buf_lg = [], [], []
    inc_accs, peak_accs = [], [0.0] * 10
    temp = 2.0

    for t in range(10):
        X_tr, Y_tr = tasks[t]["X_tr"], tasks[t]["Y_tr"]
        X_old = torch.cat(buf_x, dim=0) if buf_x else None
        Y_old = torch.cat(buf_y, dim=0) if buf_y else None
        L_old = torch.cat(buf_lg, dim=0) if buf_lg else None

        model.train()
        for step in range(150):
            idx_n = torch.randint(0, X_tr.shape[0], (128,))
            xn, yn = X_tr[idx_n], Y_tr[idx_n]
            loss_n = F.cross_entropy(model.forward_fast(xn), yn)
            if X_old is not None:
                bs_o = min(512, max(128, 64 * t))
                idx_o = torch.randint(0, X_old.shape[0], (bs_o,))
                xo, yo, lo = X_old[idx_o], Y_old[idx_o], L_old[idx_o]
                lg_o = model.forward_fast(xo)
                ce_o = F.cross_entropy(lg_o, yo)
                kl_o = F.kl_div(
                    F.log_softmax(lg_o / temp, dim=-1),
                    F.softmax(lo / temp, dim=-1),
                    reduction="batchmean",
                ) * (temp * temp)
                w = min(float(t), 5.0)
                loss = (loss_n + w * (ce_o + 0.5 * kl_o)) / (1.0 + w)
            else:
                loss = loss_n
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (step + 1) % 10 == 0:
                model.ema_update_slow(momentum=0.92 if t > 0 else 0.50)

        model.eval()
        ex_x, ex_y, _ = build_task_exemplars(X_tr, Y_tr, tasks[t]["classes"], ex_per_class=ex_per_class)
        with torch.no_grad():
            ex_lg = model(ex_x).detach()
        buf_x.append(ex_x)
        buf_y.append(ex_y)
        buf_lg.append(ex_lg)

        accs, _ = eval_all_seen(lambda x: (model(x), 1.0), tasks, t)
        peak_accs[t] = accs[t]
        inc_accs.append(sum(accs) / len(accs))

    final_accs, _ = eval_all_seen(lambda x: (model(x), 1.0), tasks, 9)
    forgetting = sum(max(0.0, peak_accs[t] - final_accs[t]) for t in range(9)) / 9.0
    res = {
        "final_acc": round(100.0 * sum(final_accs) / 10.0, 2),
        "avg_inc_acc": round(100.0 * sum(inc_accs) / 10.0, 2),
        "forgetting": round(100.0 * forgetting, 2),
        "cortex_flops_pct": 100.0,
    }
    return res, model


def run_ncpn_v21(
    tasks: List[Dict],
    seed: int,
    use_centering: bool = True,
    use_sngp: bool = True,
    use_replay: bool = True,
    ex_per_class: int = 20,
) -> Tuple[Dict, LeanNCPNv21]:
    set_seed(seed)
    cfg = LeanNCPNConfig(
        ex_per_class=ex_per_class,
        use_centering=use_centering,
        use_sngp=use_sngp,
        use_replay=use_replay,
    )
    model = LeanNCPNv21(cfg)
    cal_info = calibrate_and_init_ncpn_on_task0(model, tasks[0]["X_tr"], tasks[0]["Y_tr"], seed=seed)

    pre_novel_accs, pre_novel_gates, prior_pre_gates, gate_aurocs = [], [], [], []
    post_novel_accs, post_novel_gates = [], []
    inc_accs, peak_accs = [], [0.0] * 10
    per_task_trace = []

    for t in range(10):
        X_tr, Y_tr = tasks[t]["X_tr"], tasks[t]["Y_tr"]
        X_te, Y_te = tasks[t]["X_te"], tasks[t]["Y_te"]

        # 1. Waking Encounter: 18 herded episodes + 1 centroid/class enter plastic Episodic Buffer M_epi (0 weight updates!)
        model.eval()
        with torch.no_grad():
            X_tr_c = model.preprocess(X_tr)
            pkt_w = build_ncpn_class_packets(X_tr_c, Y_tr, tasks[t]["classes"], ex_per_class=ex_per_class)
            model.memory.write_episodic(
                pkt_w["ex_x"],
                model.cortex.encode_key(pkt_w["ex_x"]),
                pkt_w["ex_y"],
                model.periphery(pkt_w["c_x"])["u_ood"],
                model.cortex.encode_key(pkt_w["c_x"]),
                pkt_w["c_y"],
            )

        # 2. PRE-DREAM Evaluation (Zero Weight Updates to Periphery or Cortex on Brand-New Task t!)
        if t > 0:
            with torch.no_grad():
                o_pre = model.forward_sparse(X_te)
                pre_acc = float((o_pre["logits"].argmax(-1) == Y_te).float().mean().item())
                pre_g = float(o_pre["gate_rate"].item())
                pre_novel_accs.append(pre_acc)
                pre_novel_gates.append(pre_g)

                # Prior tasks should stay asleep in State 1!
                prior_H_list, prior_g_list = [], []
                for p_t in range(t):
                    op = model.forward_sparse(tasks[p_t]["X_te"])
                    prior_g_list.append(float(op["gate_rate"].item()))
                    prior_H_list.append(op["H"])
                prior_pre_gates.append(sum(prior_g_list) / len(prior_g_list))
                gate_aurocs.append(compute_auroc(o_pre["H"], torch.cat(prior_H_list, dim=0)))

        # 3. STATE 3: Offline Curated Dreaming (Cortex 100% Frozen!)
        ncpn_dream_consolidate(model, X_tr, Y_tr, tasks[t]["classes"], task_id=t, dream_steps=180, lr=3e-3)

        # 4. POST-DREAM Evaluation on Task t & All Seen Tasks 0..t
        model.eval()
        accs, gates = eval_all_seen(
            lambda x: (lambda o: (o["logits"], o["gate_rate"].item()))(model.forward_sparse(x)), tasks, t
        )
        peak_accs[t] = accs[t]
        inc_accs.append(sum(accs) / len(accs))
        if t > 0:
            post_novel_accs.append(accs[t])
            post_novel_gates.append(gates[t])
        per_task_trace.append(
            {
                "task": t,
                "inc_acc": round(100.0 * sum(accs) / len(accs), 2),
                "post_task_acc": round(100.0 * accs[t], 2),
                "post_task_gate": round(100.0 * gates[t], 2),
                "avg_seen_gate": round(100.0 * sum(gates) / len(gates), 2),
            }
        )

    final_accs, final_gates = eval_all_seen(
        lambda x: (lambda o: (o["logits"], o["gate_rate"].item()))(model.forward_sparse(x)), tasks, 9
    )
    forgetting = sum(max(0.0, peak_accs[t] - final_accs[t]) for t in range(9)) / 9.0
    # Also report pure-Periphery (0% Cortex) and pure-Core (100% Cortex) final accuracy for diagnostic clarity
    with torch.no_grad():
        X_te_all = torch.cat([t["X_te"] for t in tasks], dim=0)
        Y_te_all = torch.cat([t["Y_te"] for t in tasks], dim=0)
        peri_only_acc = float((model.periphery(model.preprocess(X_te_all))["logits"].argmax(-1) == Y_te_all).float().mean().item())
        core_only_acc = float((model.forward_core_dense(X_te_all)["logits"].argmax(-1) == Y_te_all).float().mean().item())

    res = {
        "final_acc": round(100.0 * sum(final_accs) / 10.0, 2),
        "avg_inc_acc": round(100.0 * sum(inc_accs) / 10.0, 2),
        "forgetting": round(100.0 * forgetting, 2),
        "pre_novel_acc": round(100.0 * sum(pre_novel_accs) / len(pre_novel_accs), 2),
        "pre_novel_gate": round(100.0 * sum(pre_novel_gates) / len(pre_novel_gates), 2),
        "prior_pre_gate": round(100.0 * sum(prior_pre_gates) / len(prior_pre_gates), 2),
        "novel_gate_auroc": round(100.0 * sum(gate_aurocs) / len(gate_aurocs), 2),
        "post_novel_acc": round(100.0 * sum(post_novel_accs) / len(post_novel_accs), 2),
        "post_novel_gate": round(100.0 * sum(post_novel_gates) / len(post_novel_gates), 2),
        "cortex_flops_pct": round(100.0 * sum(final_gates) / len(final_gates), 2),
        "peri_only_final_acc": round(100.0 * peri_only_acc, 2),
        "core_only_final_acc": round(100.0 * core_only_acc, 2),
        "cal_info": cal_info,
        "trace": per_task_trace,
    }
    return res, model


# =============================================================================
# Track A-Pareto & Track A-Latency
# =============================================================================

def eval_pareto_and_latency(
    ncpn_model: LeanNCPNv21,
    mod_model: MoDGateModel,
    titans_model: TitansMACModel,
    dualnet_model: DualNetModel,
    fsc_model: FSCNetModel,
    tasks: List[Dict],
) -> Dict:
    X_all = torch.cat([t["X_te"] for t in tasks], dim=0)
    Y_all = torch.cat([t["Y_te"] for t in tasks], dim=0)

    # 1. Pareto Curve: NCPN-v2.1 gate_tau sweep vs MoD-Gate capacity sweep on ALL 10,000 real test images!
    ncpn_pareto = []
    with torch.no_grad():
        for tau in [1.10, 0.72, 0.62, 0.55, 0.48, 0.42, 0.35, 0.25, 0.00]:
            o = ncpn_model.forward_sparse(X_all, tau_override=tau)
            acc = 100.0 * float((o["logits"].argmax(-1) == Y_all).float().mean().item())
            g = 100.0 * float(o["gate_rate"].item())
            ncpn_pareto.append({"tau": tau, "cortex_pct": round(g, 2), "acc": round(acc, 2)})

    mod_pareto = []
    with torch.no_grad():
        for cap in [0.0, 0.10, 0.25, 0.50, 0.75, 1.0]:
            o = mod_model(X_all, capacity_override=cap)
            acc = 100.0 * float((o["logits"].argmax(-1) == Y_all).float().mean().item())
            mod_pareto.append({"cap": cap, "cortex_pct": round(100.0 * cap, 2), "acc": round(acc, 2)})

    # 2. Real Wall-Clock Latency (B=512 real CIFAR-100 test images, 60 timed runs)
    X_b = X_all[:512]
    def bench(fn, reps: int = 60) -> float:
        with torch.no_grad():
            for _ in range(8):
                _ = fn(X_b)
            t0 = time.perf_counter()
            for _ in range(reps):
                _ = fn(X_b)
            return (time.perf_counter() - t0) * 1000.0 / reps

    ms_ncpn_sparse = bench(lambda x: ncpn_model.forward_sparse(x))
    ms_ncpn_dense = bench(lambda x: ncpn_model.forward_core_dense(x))
    ms_titans = bench(lambda x: titans_model(x))
    ms_dualnet = bench(lambda x: dualnet_model(x))
    ms_fsc = bench(lambda x: fsc_model(x))
    ms_mod = bench(lambda x: mod_model(x))
    with torch.no_grad():
        active_pct = 100.0 * float(ncpn_model.forward_sparse(X_b)["gate_rate"].item())

    return {
        "ncpn_pareto": ncpn_pareto,
        "mod_pareto": mod_pareto,
        "latency_b512_ms": {
            "ncpn_v21_sparse": round(ms_ncpn_sparse, 3),
            "ncpn_v21_active_pct": round(active_pct, 2),
            "ncpn_dense_cortex": round(ms_ncpn_dense, 3),
            "mod_gate_25pct": round(ms_mod, 3),
            "titans_mac": round(ms_titans, 3),
            "dualnet": round(ms_dualnet, 3),
            "fsc_net": round(ms_fsc, 3),
            "speedup_vs_dense_cortex": round(ms_ncpn_dense / ms_ncpn_sparse, 2),
            "speedup_vs_fscnet": round(ms_fsc / ms_ncpn_sparse, 2),
            "speedup_vs_dualnet": round(ms_dualnet / ms_ncpn_sparse, 2),
            "speedup_vs_titans": round(ms_titans / ms_ncpn_sparse, 2),
        },
    }


# =============================================================================
# Track B: Real CIFAR-100 CLIP Compositional Role-Filler Binding (D=512)
# =============================================================================

class RealVisualBindingNet(nn.Module):
    """
    Tests fixed-width D=512 role-filler binding on REAL noisy CIFAR-100 CLIP ViT-B/32 visual embeddings!
    Scene = K real images bound to spatial/relational roles:
      - 2A (Spatial Multi-Object Scene): 3 real CIFAR-100 images bound to {LEFT, CENTER, RIGHT}.
        Hard negative queries the EXACT same images with a SWAPPED spatial slot!
        OOD test uses 25 HELD-OUT CIFAR-100 visual classes NEVER SEEN during training!
      - 2B (Directed Visual Relation): 2 real CIFAR-100 images in directed relation ABOVE(A, B).
        Hard negative is the EXACT REVERSED relation ABOVE(B, A)!
    """

    def __init__(self, d_clip: int = 512, n_roles: int = 3, mode: str = "ghrr", k_slots: int = 3):
        super().__init__()
        self.mode = mode
        self.d_clip = d_clip
        self.k_slots = k_slots
        # Learnable role embeddings (for 2A) + light visual projector (shared across all fillers!)
        self.role_emb = nn.Embedding(n_roles, d_clip)
        self.vis_proj = nn.Sequential(nn.Linear(d_clip, d_clip), nn.LayerNorm(d_clip))
        self.hrr = HRRBinding(d_clip)
        self.ghrr = GHRRBinding(d_clip)

        in_dim = d_clip * (k_slots + 2) if mode == "concat" else d_clip * 2
        self.head = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 2),
        )

    def _bind(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.mode == "sum":
            return a + b
        if self.mode == "hrr":
            return self.hrr.bind(a, b)
        if self.mode == "ghrr":
            return self.ghrr.bind(a, b)
        raise ValueError(self.mode)

    def forward_spatial(
        self, imgs: torch.Tensor, roles: torch.Tensor, q_img: torch.Tensor, q_role: torch.Tensor
    ) -> torch.Tensor:
        # imgs: (B, K, D), roles: (B, K), q_img: (B, D), q_role: (B,)
        vf = self.vis_proj(imgs)
        vr = self.role_emb(roles)
        qf = self.vis_proj(q_img)
        qr = self.role_emb(q_role)

        if self.mode == "concat":
            scene = vf.reshape(vf.shape[0], -1)  # (B, K*D)
            return self.head(torch.cat([scene, qf, qr], dim=-1))

        s_t = self._bind(vr, vf).sum(dim=1) / math.sqrt(float(self.k_slots))
        q_t = self._bind(qr, qf)
        return self.head(torch.cat([s_t * q_t, s_t - q_t], dim=-1))

    def forward_directed(
        self, img_a: torch.Tensor, img_b: torch.Tensor, q_a: torch.Tensor, q_b: torch.Tensor
    ) -> torch.Tensor:
        # Directed pair ABOVE(A, B) vs reversed ABOVE(B, A)
        va, vb = self.vis_proj(img_a), self.vis_proj(img_b)
        qa, qb = self.vis_proj(q_a), self.vis_proj(q_b)

        if self.mode == "concat":
            return self.head(torch.cat([va, vb, qa, qb], dim=-1))

        s_t = self._bind(va, vb)
        q_t = self._bind(qa, qb)
        return self.head(torch.cat([s_t * q_t, s_t - q_t], dim=-1))


def eval_track_b_real_binding(seeds: List[int] = [0, 1, 2]) -> Dict:
    print("\n" + "=" * 92, flush=True)
    print("TRACK B: Real CIFAR-100 CLIP Compositional Role-Filler Binding (D=512, 25 Held-Out Classes)", flush=True)
    print("=" * 92, flush=True)

    d = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
    mu = d["train_embeds"].mean(dim=0, keepdim=True)
    X_tr = F.normalize(d["train_embeds"].float() - mu, dim=-1)
    Y_tr = d["train_fine"].long()
    X_te = F.normalize(d["test_embeds"].float() - mu, dim=-1)
    Y_te = d["test_fine"].long()

    modes = ["sum", "concat", "hrr", "ghrr"]
    res_2a_id = {m: [] for m in modes}
    res_2a_ood = {m: [] for m in modes}
    res_2b_asym = {m: [] for m in modes}

    def sample_spatial_scenes(X_pool: torch.Tensor, n: int, g: torch.Generator):
        B, K = n, 3
        idx = torch.randint(0, X_pool.shape[0], (B, K), generator=g)
        imgs = X_pool[idx]  # (B, 3, 512)
        # Random slot assignment permutation per scene so Concat cannot memorize slot 0!
        roles = torch.zeros(B, K, dtype=torch.long)
        for i in range(B):
            roles[i] = torch.randperm(K, generator=g)
        y = torch.arange(B) % 2  # 0 or 1 balanced
        q_img = imgs[:, 0]  # always query image 0
        # Positive: true role of image 0; Hard negative: role of image 1 (SWAPPED in same scene!)
        q_role = torch.where(y == 1, roles[:, 0], roles[:, 1])
        return imgs, roles, q_img, q_role, y

    def sample_directed_scenes(X_pool: torch.Tensor, n: int, g: torch.Generator):
        idx = torch.randint(0, X_pool.shape[0], (n, 2), generator=g)
        ia, ib = X_pool[idx[:, 0]], X_pool[idx[:, 1]]
        y = torch.arange(n) % 2
        # Positive: (A, B); Hard negative: REVERSED (B, A)!
        qa = torch.where(y.unsqueeze(-1) == 1, ia, ib)
        qb = torch.where(y.unsqueeze(-1) == 1, ib, ia)
        return ia, ib, qa, qb, y

    for seed in seeds:
        # Hold out 25% (25 real CIFAR-100 visual classes!) for ZERO-SHOT OOD compositional binding!
        g_sp = torch.Generator().manual_seed(seed + 77)
        perm_c = torch.randperm(100, generator=g_sp)
        id_classes = set(perm_c[:75].tolist())
        m_tr_id = torch.tensor([int(y.item()) in id_classes for y in Y_tr])
        m_te_id = torch.tensor([int(y.item()) in id_classes for y in Y_te])
        m_te_ood = ~m_te_id

        X_tr_id = X_tr[m_tr_id]
        X_te_id = X_te[m_te_id]
        X_te_ood = X_te[m_te_ood]

        g_data = torch.Generator().manual_seed(seed * 31 + 5)
        tr_2a = sample_spatial_scenes(X_tr_id, 3000, g_data)
        te_2a_id = sample_spatial_scenes(X_te_id, 800, g_data)
        te_2a_ood = sample_spatial_scenes(X_te_ood, 800, g_data)

        tr_2b = sample_directed_scenes(X_tr_id, 3000, g_data)
        te_2b_ood = sample_directed_scenes(X_te_ood, 800, g_data)

        for mode in modes:
            # --- 2A Spatial Swap + Zero-Shot Unseen Classes ---
            set_seed(seed)
            m2a = RealVisualBindingNet(d_clip=512, n_roles=3, mode=mode, k_slots=3)
            opt = torch.optim.AdamW(m2a.parameters(), lr=2e-3, weight_decay=1e-4)
            m2a.train()
            for _ in range(18):
                perm = torch.randperm(tr_2a[0].shape[0])
                for i in range(0, tr_2a[0].shape[0], 128):
                    idx = perm[i : i + 128]
                    lg = m2a.forward_spatial(tr_2a[0][idx], tr_2a[1][idx], tr_2a[2][idx], tr_2a[3][idx])
                    loss = F.cross_entropy(lg, tr_2a[4][idx])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            m2a.eval()
            with torch.no_grad():
                acc_id = float((m2a.forward_spatial(*te_2a_id[:4]).argmax(-1) == te_2a_id[4]).float().mean().item())
                acc_ood = float((m2a.forward_spatial(*te_2a_ood[:4]).argmax(-1) == te_2a_ood[4]).float().mean().item())
            res_2a_id[mode].append(100.0 * acc_id)
            res_2a_ood[mode].append(100.0 * acc_ood)

            # --- 2B Directed Visual Relation ABOVE(A,B) vs ABOVE(B,A) on Unseen Classes ---
            set_seed(seed)
            m2b = RealVisualBindingNet(d_clip=512, n_roles=2, mode=mode, k_slots=2)
            opt2 = torch.optim.AdamW(m2b.parameters(), lr=2e-3, weight_decay=1e-4)
            m2b.train()
            for _ in range(18):
                perm = torch.randperm(tr_2b[0].shape[0])
                for i in range(0, tr_2b[0].shape[0], 128):
                    idx = perm[i : i + 128]
                    lg = m2b.forward_directed(tr_2b[0][idx], tr_2b[1][idx], tr_2b[2][idx], tr_2b[3][idx])
                    loss = F.cross_entropy(lg, tr_2b[4][idx])
                    opt2.zero_grad()
                    loss.backward()
                    opt2.step()
            m2b.eval()
            with torch.no_grad():
                acc_2b = float((m2b.forward_directed(*te_2b_ood[:4]).argmax(-1) == te_2b_ood[4]).float().mean().item())
            res_2b_asym[mode].append(100.0 * acc_2b)

    def mean(xs):
        return sum(xs) / len(xs)

    print(f"\n{'Binding Operator (Real CLIP D=512)':<34} | {'Width':>7} | {'2A Swap-ID':>10} | {'2A 25-Unseen':>12} | {'2B A->B Unseen':>14}", flush=True)
    print("-" * 88, flush=True)
    widths = {"sum": "D (512)", "concat": "(K+2)D", "hrr": "D (512)", "ghrr": "D (512)"}
    names = {
        "sum": "Bag-of-Features Sum",
        "concat": "Concat + MLP",
        "hrr": "HRR (Circular Conv, Comm.)",
        "ghrr": "GHRR (SU(2)^128, NCPN v2.1)",
    }
    summary = {}
    for m in modes:
        v_id, v_ood, v_as = mean(res_2a_id[m]), mean(res_2a_ood[m]), mean(res_2b_asym[m])
        summary[m] = {"swap_id": round(v_id, 2), "ood_unseen25": round(v_ood, 2), "asym_unseen25": round(v_as, 2)}
        print(f"{names[m]:<34} | {widths[m]:>7} | {v_id:9.2f}% | {v_ood:11.2f}% | {v_as:13.2f}%", flush=True)

    return summary


# =============================================================================
# Checkpointed Main Runner (Strict 10-Min Cap & Resume Compliance)
# =============================================================================

def load_checkpoint() -> Dict:
    if CKPT_PATH.exists():
        with open(CKPT_PATH, "r") as f:
            return json.load(f)
    return {"track_a_runs": {}, "track_a_summary": {}, "pareto_latency": None, "track_b_real_binding": None}


def save_checkpoint(state: Dict) -> None:
    with open(CKPT_PATH, "w") as f:
        json.dump(state, f, indent=2)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--methods", type=str, default="all")
    parser.add_argument("--force-rerun-ncpn", action="store_true")
    parser.add_argument("--skip-pareto", action="store_true")
    parser.add_argument("--skip-track-b", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    state = load_checkpoint()

    all_methods = [
        "joint_oracle",
        "sequential_core",
        "ewc_core",
        "mod_gate_25",
        "titans_mac",
        "dualnet",
        "fsc_net",
        "ncpn_v21_ours",
        "ncpn_abl_noreplay",
        "ncpn_abl_nosngp",
        "ncpn_abl_nocenter",
    ]
    if args.methods == "all":
        methods = all_methods
    elif args.methods == "ncpn":
        methods = ["ncpn_v21_ours", "ncpn_abl_noreplay", "ncpn_abl_nosngp", "ncpn_abl_nocenter"]
    else:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    if args.force_rerun_ncpn:
        for s in seeds:
            for nm in ["ncpn_v21_ours", "ncpn_abl_noreplay", "ncpn_abl_nosngp", "ncpn_abl_nocenter"]:
                state["track_a_runs"].pop(f"{nm}_seed{s}", None)
        state["pareto_latency"] = None
        save_checkpoint(state)

    print("=" * 96, flush=True)
    print(f"TRACK A: Split-CIFAR-100 (10 Tasks x 10 Classes = 100 Classes, Frozen CLIP ViT-B/32, Seeds={seeds})", flush=True)
    print("         Strict 20 Vectors/Class Budget | ZERO Task-ID Oracle | Incremental Checkpointing", flush=True)
    print("=" * 96, flush=True)

    # Keep seed-0 trained models for Track A-Pareto & Latency benchmark
    seed0_models = {}

    for seed in seeds:
        tasks = load_split_cifar100(seed=seed, n_tasks=10)
        for m in methods:
            key = f"{m}_seed{seed}"
            need_for_pareto = (
                not args.skip_pareto
                and seed == 0
                and m in ("ncpn_v21_ours", "mod_gate_25", "titans_mac", "dualnet", "fsc_net")
                and state["pareto_latency"] is None
            )
            if key in state["track_a_runs"] and not need_for_pareto:
                r = state["track_a_runs"][key]
                extra = ""
                if "pre_novel_gate" in r and "post_novel_gate" in r:
                    extra = f" | PreG={r['pre_novel_gate']:5.1f}%->PostG={r['post_novel_gate']:5.1f}% | PreAcc={r['pre_novel_acc']:5.1f}% | AUROC={r['novel_gate_auroc']:5.1f}%"
                print(
                    f"  [Cached] {key:<26} -> FinalAcc={r['final_acc']:6.2f}% | AvgInc={r['avg_inc_acc']:6.2f}% | "
                    f"Forget={r['forgetting']:5.2f}% | Cortex={r['cortex_flops_pct']:5.1f}%{extra}",
                    flush=True,
                )
                continue

            t0 = time.perf_counter()
            if m == "joint_oracle":
                r = run_joint_oracle(tasks, seed)
            elif m == "sequential_core":
                r = run_sequential_or_ewc(tasks, seed, use_ewc=False)
            elif m == "ewc_core":
                r = run_sequential_or_ewc(tasks, seed, use_ewc=True)
            elif m == "mod_gate_25":
                r, mdl = run_mod_gate(tasks, seed, capacity=0.25)
                if seed == 0:
                    seed0_models["mod"] = mdl
            elif m == "titans_mac":
                r, mdl = run_titans_mac(tasks, seed)
                if seed == 0:
                    seed0_models["titans"] = mdl
            elif m == "dualnet":
                r, mdl = run_dualnet(tasks, seed)
                if seed == 0:
                    seed0_models["dualnet"] = mdl
            elif m == "fsc_net":
                r, mdl = run_fscnet(tasks, seed)
                if seed == 0:
                    seed0_models["fsc"] = mdl
            elif m == "ncpn_v21_ours":
                r, mdl = run_ncpn_v21(tasks, seed, use_centering=True, use_sngp=True, use_replay=True)
                if seed == 0:
                    seed0_models["ncpn"] = mdl
            elif m == "ncpn_abl_noreplay":
                r, _ = run_ncpn_v21(tasks, seed, use_centering=True, use_sngp=True, use_replay=False)
            elif m == "ncpn_abl_nosngp":
                r, _ = run_ncpn_v21(tasks, seed, use_centering=True, use_sngp=False, use_replay=True)
            elif m == "ncpn_abl_nocenter":
                r, _ = run_ncpn_v21(tasks, seed, use_centering=False, use_sngp=True, use_replay=True)
            else:
                raise ValueError(m)

            dt = time.perf_counter() - t0
            state["track_a_runs"][key] = r
            save_checkpoint(state)
            extra = ""
            if "pre_novel_gate" in r and "post_novel_gate" in r:
                extra = (
                    f" | PreG={r['pre_novel_gate']:5.1f}%->PostG={r['post_novel_gate']:5.1f}% "
                    f"| PreAcc={r['pre_novel_acc']:5.1f}% | AUROC={r['novel_gate_auroc']:5.1f}% "
                    f"| Core={r['core_only_final_acc']:5.1f}%"
                )
            print(
                f"  [{dt:4.1f}s] {key:<26} -> FinalAcc={r['final_acc']:6.2f}% | AvgInc={r['avg_inc_acc']:6.2f}% | "
                f"Forget={r['forgetting']:5.2f}% | Cortex={r['cortex_flops_pct']:5.1f}%{extra}",
                flush=True,
            )

        # Compute Pareto + Latency immediately after Seed 0 finishes
        if not args.skip_pareto and seed == 0 and state["pareto_latency"] is None and len(seed0_models) == 5:
            print("\n[Track A-Pareto & Latency] Sweeping Pareto Frontier & Timing B=512 Real CIFAR-100...", flush=True)
            state["pareto_latency"] = eval_pareto_and_latency(
                seed0_models["ncpn"],
                seed0_models["mod"],
                seed0_models["titans"],
                seed0_models["dualnet"],
                seed0_models["fsc"],
                tasks,
            )
            save_checkpoint(state)

    # Aggregate summary table across all seeds that have completed all methods
    def mean(xs):
        return sum(xs) / len(xs)

    def std(xs):
        m = mean(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs)))

    complete_seeds = [s for s in [0, 1, 2] if all(f"{m}_seed{s}" in state["track_a_runs"] for m in all_methods)]
    if complete_seeds:
        summary = {}
        print("\n" + "=" * 112, flush=True)
        print(f"{'Method (Split-CIFAR-100, 10 Tasks, Seeds=' + str(complete_seeds) + ')':<34} | {'FinalAcc':>11} | {'AvgInc':>7} | {'Forget':>7} | {'Cortex%':>7} | {'PreG%->PostG%':>14} | {'PreAcc':>6}", flush=True)
        print("-" * 112, flush=True)
        pretty = {
            "joint_oracle": "Joint-Oracle (IID Upper Bound)",
            "sequential_core": "Sequential-Core (Monolithic)",
            "ewc_core": "EWC-Core (Kirkpatrick 2017)",
            "mod_gate_25": "MoD-Gate c=25% (Raposo 2024)",
            "titans_mac": "Titans-MAC (Behrouz 2025)",
            "dualnet": "DualNet CLS (Pham 2021)",
            "fsc_net": "FSC-Net EMA+DER (2025)",
            "ncpn_v21_ours": "NCPN-v2.2 (Ours, Lean 4-Mod)",
            "ncpn_abl_noreplay": "  Ablation: w/o Sleep Replay",
            "ncpn_abl_nosngp": "  Ablation: w/o SNGP Proj",
            "ncpn_abl_nocenter": "  Ablation: w/o Cone Centering",
        }
        for m in all_methods:
            runs = [state["track_a_runs"][f"{m}_seed{s}"] for s in complete_seeds]
            fa = [r["final_acc"] for r in runs]
            ia = [r["avg_inc_acc"] for r in runs]
            fg = [r["forgetting"] for r in runs]
            cx = [r["cortex_flops_pct"] for r in runs]
            entry = {
                "final_acc_mean": round(mean(fa), 2),
                "final_acc_std": round(std(fa), 2),
                "avg_inc_mean": round(mean(ia), 2),
                "forgetting_mean": round(mean(fg), 2),
                "cortex_flops_pct": round(mean(cx), 2),
            }
            if "pre_novel_acc" in runs[0]:
                entry["pre_novel_acc"] = round(mean([r["pre_novel_acc"] for r in runs]), 2)
                entry["pre_novel_gate"] = round(mean([r["pre_novel_gate"] for r in runs]), 2)
            if "post_novel_gate" in runs[0]:
                entry["post_novel_gate"] = round(mean([r["post_novel_gate"] for r in runs]), 2)
                entry["post_novel_acc"] = round(mean([r["post_novel_acc"] for r in runs]), 2)
                entry["prior_pre_gate"] = round(mean([r["prior_pre_gate"] for r in runs]), 2)
                entry["novel_gate_auroc"] = round(mean([r["novel_gate_auroc"] for r in runs]), 2)
                entry["peri_only_final_acc"] = round(mean([r["peri_only_final_acc"] for r in runs]), 2)
                entry["core_only_final_acc"] = round(mean([r["core_only_final_acc"] for r in runs]), 2)
            summary[m] = entry

            if "post_novel_gate" in entry:
                g_str = f"{entry['pre_novel_gate']:5.1f}%->{entry['post_novel_gate']:5.1f}%"
                pa_str = f"{entry['pre_novel_acc']:5.1f}%"
            elif "pre_novel_gate" in entry:
                g_str = f"{entry['pre_novel_gate']:5.1f}%-> fixed"
                pa_str = f"{entry['pre_novel_acc']:5.1f}%"
            else:
                g_str = "   always-on  "
                pa_str = "  --- "

            print(
                f"{pretty[m]:<34} | {entry['final_acc_mean']:5.2f}±{entry['final_acc_std']:4.2f}% | "
                f"{entry['avg_inc_mean']:6.2f}% | {entry['forgetting_mean']:6.2f}% | {entry['cortex_flops_pct']:6.1f}% | "
                f"{g_str:>14} | {pa_str:>6}",
                flush=True,
            )

        state["track_a_summary"] = summary
        state["complete_seeds"] = complete_seeds
        save_checkpoint(state)

    # Print Latency & Pareto summary
    pl = state["pareto_latency"]
    if pl:
        lat = pl["latency_b512_ms"]
        print("\n" + "-" * 92, flush=True)
        print(
            f"Wall-Clock Inference Latency (B=512 Real CIFAR-100 Test Images):\n"
            f"  NCPN-v2.2 Sparse ({lat['ncpn_v21_active_pct']:.1f}% active): {lat['ncpn_v21_sparse']:.3f} ms\n"
            f"  MoD-Gate (25% fixed)         : {lat['mod_gate_25pct']:.3f} ms\n"
            f"  Dense Cortex (100%)          : {lat['ncpn_dense_cortex']:.3f} ms  -> NCPN Speedup: {lat['speedup_vs_dense_cortex']:.2f}x\n"
            f"  Titans-MAC (100%)            : {lat['titans_mac']:.3f} ms  -> NCPN Speedup: {lat['speedup_vs_titans']:.2f}x\n"
            f"  DualNet CLS (100%)           : {lat['dualnet']:.3f} ms  -> NCPN Speedup: {lat['speedup_vs_dualnet']:.2f}x\n"
            f"  FSC-Net EMA+DER (100%)       : {lat['fsc_net']:.3f} ms  -> NCPN Speedup: {lat['speedup_vs_fscnet']:.2f}x",
            flush=True,
        )

    # Run Track B: Real CIFAR-100 CLIP Compositional Role-Filler Binding
    if not args.skip_track_b:
        if state["track_b_real_binding"] is None:
            state["track_b_real_binding"] = eval_track_b_real_binding(seeds=[0, 1, 2])
            save_checkpoint(state)
        else:
            print("\n[Cached] Track B Real Binding already complete:", state["track_b_real_binding"], flush=True)

    elapsed = time.perf_counter() - t_start
    state["total_runtime_sec"] = round(elapsed, 2)
    save_checkpoint(state)
    print(f"\nSLICE COMPLETE in {elapsed:.1f}s -> Saved {CKPT_PATH.name}", flush=True)


if __name__ == "__main__":
    main()
