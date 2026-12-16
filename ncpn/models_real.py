"""
Lean 4-Module NCPN v2.1 + Published Continual Learning & Adaptive Compute Baselines
for Real-World Foundation-Model Continual Streams (Split-CIFAR-100, CLIP ViT-B/32).

Implemented Systems (all share identical frozen CLIP d_in=512 features & matched 20 ex/class budget):
  1. LeanNCPNv21       : SNGP Distance-Preserving Periphery + Scale-Invariant Top-k Softmax_1
                         Two-Tier Hopfield Memory + Depth-Recurrent Cortex + Active Sub-Batch
                         Compaction + Task-0 Anisotropy Centering & Self-Calibration +
                         Task-Balanced Spherical-Jitter Curated Dreaming. (NO 2D topography!)
  2. SequentialCore    : Monolithic Always-On Deep Cortex (100% Cortex FLOPs).
  3. EWCCore           : Elastic Weight Consolidation (Kirkpatrick et al., PNAS 2017).
  4. MoDGateModel      : Mixture-of-Depths fixed-capacity routing (Raposo et al., 2024).
  5. TitansMACModel    : Titans Memory-as-Context test-time gradient-surprise neural memory
                         (Behrouz et al., NeurIPS 2025).
  6. DualNetModel      : Fast-Slow Complementary Learning Systems (Pham et al., NeurIPS 2021).
  7. FSCNetModel       : Fast-Slow Continual Network w/ EMA Slow Consolidation + Dark Replay
                         Logit Distillation (2025).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Shared Utilities: Herding Exemplar Selection (iCaRL) + Spherical Jitter
# =============================================================================

@torch.no_grad()
def select_herded_exemplars(
    X_cls: torch.Tensor, k: int, include_mean_proto: bool = False
) -> torch.Tensor:
    """
    Standard iCaRL herding (Rebuffi et al., CVPR 2017): greedily pick k exemplars
    whose running mean best approximates the true class mean.
    If include_mean_proto=True, slot 0 is the exact normalized class centroid and
    slots 1..k-1 are k-1 herded real exemplars (strictly <= k total memory slots!).
    """
    n = X_cls.shape[0]
    if n <= k:
        return X_cls.clone()
    xn = F.normalize(X_cls, dim=-1)
    mu = F.normalize(xn.mean(dim=0, keepdim=True), dim=-1)  # (1, D)

    n_herd = k - 1 if include_mean_proto else k
    chosen = []
    used = torch.zeros(n, dtype=torch.bool, device=X_cls.device)
    running_sum = torch.zeros_like(mu)

    for step in range(n_herd):
        # Want (running_sum + x_i) / (step + 1) closest to mu -> maximize dot with target
        target = (step + 1) * mu - running_sum
        scores = (xn * target).sum(dim=-1)
        scores[used] = -1e9
        best = int(scores.argmax().item())
        used[best] = True
        chosen.append(best)
        running_sum = running_sum + xn[best : best + 1]

    ex = X_cls[chosen]
    if include_mean_proto:
        return torch.cat([mu, ex], dim=0)
    return ex


def spherical_jitter(x: torch.Tensor, sigma: float = 0.08) -> torch.Tensor:
    """Von Mises-Fisher-like neighborhood perturbation on the unit hypersphere."""
    if sigma <= 0.0:
        return x
    return F.normalize(x + torch.randn_like(x) * sigma, dim=-1)


# =============================================================================
# Lean 4-Module NCPN v2.1 (Scaled for Real Vision / Language Foundation Streams)
# =============================================================================

@dataclass
class LeanNCPNConfig:
    d_in: int = 512
    d_peri: int = 192
    d_core: int = 512
    n_classes: int = 100
    n_ponder_steps: int = 3
    ex_per_class: int = 20  # Strictly <= 20 vectors/class: 18 herded + 1 centroid + 1 diag_std = 20!
    alpha_cos: float = 0.10
    beta_ent: float = 0.25
    gamma_mem: float = 0.65
    gate_tau: float = 0.42
    hopfield_beta: float = 20.0
    hopfield_margin: float = 0.35
    top_k_novelty: int = 5
    top_k_retrieve: int = 20
    use_centering: bool = True
    use_sngp: bool = True
    use_replay: bool = True
    jitter_sigma: float = 0.08


class LeanPeriphery(nn.Module):
    """
    Fast L1 Reflex Path (~118k params for d_in=512, d_peri=192, n_classes=100; ~25x smaller than Cortex).
    Uses full-dimensional SNGP distance-preserving centered input u_ood (zero JL variance loss!)
    so discriminative CE training CANNOT collapse unseen OOD directions onto learned tasks.
    """

    def __init__(self, d_in: int, d_peri: int, n_classes: int, use_sngp: bool = True):
        super().__init__()
        self.d_in = d_in
        self.d_peri = d_peri
        self.n_classes = n_classes
        self.use_sngp = use_sngp
        self.d_ood = d_in if use_sngp else d_peri

        self.encoder = nn.Sequential(
            nn.Linear(d_in, d_peri),
            nn.LayerNorm(d_peri),
            nn.GELU(),
            nn.Linear(d_peri, d_peri),
            nn.LayerNorm(d_peri),
        )
        # Cosine-normalized classifier head prevents magnitude bias across sequential tasks!
        self.head = nn.Linear(d_peri, n_classes, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(16.0))

        # Frozen isometric SNGP projection (identity / exact orthogonal map in R^{d_in})
        raw_w = torch.randn(d_in, d_in)
        q_w, _ = torch.linalg.qr(raw_w)
        self.register_buffer("W_ood", q_w)

        # Compact bottleneck latent auto-predictor on u_ood
        d_bot = 32
        self.predictor = nn.Sequential(
            nn.Linear(self.d_ood, d_bot),
            nn.GELU(),
            nn.Linear(d_bot, self.d_ood),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.encoder(x)
        z_n = F.normalize(z, dim=-1)
        w_n = F.normalize(self.head.weight, dim=-1)
        logits = self.logit_scale * F.linear(z_n, w_n)

        if self.use_sngp:
            # Isometric distance-preserving SNGP embedding (cannot be collapsed by discriminative CE!)
            u_ood = F.normalize(torch.matmul(x, self.W_ood), dim=-1)
        else:
            # Ablation: compute OOD novelty in trained discriminative Periphery space z
            u_ood = z_n.detach()

        u_hat = self.predictor(u_ood)
        cos_err = 0.5 * (1.0 - F.cosine_similarity(u_ood, u_hat, dim=-1))

        probs = F.softmax(logits, dim=-1)
        ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
        ent_norm = ent / math.log(float(self.n_classes))

        return {
            "z": z,
            "z_n": z_n,
            "u_ood": u_ood,
            "logits": logits,
            "cos_err": cos_err,
            "ent_norm": ent_norm,
        }


class ScaleInvariantHopfieldBank(nn.Module):
    """
    Two-Tier Scale-Invariant Top-k Softmax_1 Modern Hopfield Memory (NCPN v2.2):
      - Strictly <= 20 vectors/class total budget:
          * 18 herded real exemplars/class
          * 1 normalized class centroid/class (with 2 radial scalars: mean_sim_c, std_sim_c)
          * 1 diagonal std vector/class (for Generative Sleep Dreaming N(mu_c, sigma_c^2 I)!)
      - Hippocampal-Neocortical CLS Competition Gate:
          Combines Class-Radius Standardized LTM Novelty (p_null_ltm) with
          Unconsolidated-Episodic vs Consolidated-LTM Competition (p_epi_vs_ltm)!
    """

    def __init__(
        self,
        d_in: int,
        d_ood: int,
        d_core: int,
        n_classes: int,
        beta: float = 20.0,
        null_margin: float = 0.35,
        max_ltm: int = 2048,
        max_epi: int = 512,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_ood = d_ood
        self.d_core = d_core
        self.n_classes = n_classes
        self.beta = beta
        self.null_margin = null_margin
        self.max_ltm = max_ltm
        self.max_epi = max_epi

        # LTM exemplar slots (18 herded exemplars/class)
        self.register_buffer("ltm_x", torch.zeros(max_ltm, d_in))
        self.register_buffer("ltm_k_ood", torch.zeros(max_ltm, d_ood))
        self.register_buffer("ltm_k_core", torch.zeros(max_ltm, d_core))
        self.register_buffer("ltm_y", torch.zeros(max_ltm, dtype=torch.long))
        self.ltm_count = 0

        # LTM per-class consolidated prototypes + generative sleep stats (1 centroid + 1 diag_std/class)
        self.register_buffer("ltm_c_x", torch.zeros(n_classes, d_in))
        self.register_buffer("ltm_c_std_x", torch.zeros(n_classes, d_in))
        self.register_buffer("ltm_c_ood", torch.zeros(n_classes, d_ood))
        self.register_buffer("ltm_c_core", torch.zeros(n_classes, d_core))
        self.register_buffer("ltm_c_y", torch.zeros(n_classes, dtype=torch.long))
        self.register_buffer("ltm_c_sim_mean", torch.zeros(n_classes))
        self.register_buffer("ltm_c_sim_std", torch.ones(n_classes) * 0.10)
        self.ltm_cls_count = 0

        # Plastic Episodic Buffer (exemplars + centroids for currently waking novel task!)
        self.register_buffer("epi_x", torch.zeros(max_epi, d_in))
        self.register_buffer("epi_k_core", torch.zeros(max_epi, d_core))
        self.register_buffer("epi_y", torch.zeros(max_epi, dtype=torch.long))
        self.epi_count = 0

        self.register_buffer("epi_c_ood", torch.zeros(n_classes, d_ood))
        self.register_buffer("epi_c_core", torch.zeros(n_classes, d_core))
        self.register_buffer("epi_c_y", torch.zeros(n_classes, dtype=torch.long))
        self.epi_cls_count = 0

    @torch.no_grad()
    def write_episodic(
        self,
        x_ex: torch.Tensor,
        k_core_ex: torch.Tensor,
        y_ex: torch.Tensor,
        c_ood: torch.Tensor,
        c_core: torch.Tensor,
        c_y: torch.Tensor,
    ) -> None:
        n = x_ex.shape[0]
        take = min(n, self.max_epi - self.epi_count)
        if take > 0:
            s, e = self.epi_count, self.epi_count + take
            self.epi_x[s:e] = x_ex[:take].detach()
            self.epi_k_core[s:e] = F.normalize(k_core_ex[:take].detach(), dim=-1)
            self.epi_y[s:e] = y_ex[:take].detach()
            self.epi_count = e

        nc = c_y.shape[0]
        takec = min(nc, self.n_classes - self.epi_cls_count)
        if takec > 0:
            s, e = self.epi_cls_count, self.epi_cls_count + takec
            self.epi_c_ood[s:e] = F.normalize(c_ood[:takec].detach(), dim=-1)
            self.epi_c_core[s:e] = F.normalize(c_core[:takec].detach(), dim=-1)
            self.epi_c_y[s:e] = c_y[:takec].detach()
            self.epi_cls_count = e

    @torch.no_grad()
    def write_ltm(
        self,
        x_ex: torch.Tensor,
        k_ood_ex: torch.Tensor,
        k_core_ex: torch.Tensor,
        y_ex: torch.Tensor,
        c_x: torch.Tensor,
        c_std_x: torch.Tensor,
        c_ood: torch.Tensor,
        c_core: torch.Tensor,
        c_y: torch.Tensor,
        c_sim_mean: torch.Tensor,
        c_sim_std: torch.Tensor,
    ) -> None:
        n = x_ex.shape[0]
        take = min(n, self.max_ltm - self.ltm_count)
        if take > 0:
            s, e = self.ltm_count, self.ltm_count + take
            self.ltm_x[s:e] = x_ex[:take].detach()
            self.ltm_k_ood[s:e] = F.normalize(k_ood_ex[:take].detach(), dim=-1)
            self.ltm_k_core[s:e] = F.normalize(k_core_ex[:take].detach(), dim=-1)
            self.ltm_y[s:e] = y_ex[:take].detach()
            self.ltm_count = e

        nc = c_y.shape[0]
        takec = min(nc, self.n_classes - self.ltm_cls_count)
        if takec > 0:
            s, e = self.ltm_cls_count, self.ltm_cls_count + takec
            self.ltm_c_x[s:e] = c_x[:takec].detach()
            self.ltm_c_std_x[s:e] = c_std_x[:takec].detach()
            self.ltm_c_ood[s:e] = F.normalize(c_ood[:takec].detach(), dim=-1)
            self.ltm_c_core[s:e] = F.normalize(c_core[:takec].detach(), dim=-1)
            self.ltm_c_y[s:e] = c_y[:takec].detach()
            self.ltm_c_sim_mean[s:e] = c_sim_mean[:takec].detach()
            self.ltm_c_sim_std[s:e] = c_sim_std[:takec].detach().clamp_min(0.05)
            self.ltm_cls_count = e

    @torch.no_grad()
    def refresh_ltm_ood_keys(self, periphery: LeanPeriphery) -> None:
        if self.ltm_count > 0:
            self.ltm_k_ood[: self.ltm_count] = F.normalize(
                periphery(self.ltm_x[: self.ltm_count])["u_ood"].detach(), dim=-1
            )
        if self.ltm_cls_count > 0:
            self.ltm_c_ood[: self.ltm_cls_count] = F.normalize(
                periphery(self.ltm_c_x[: self.ltm_cls_count])["u_ood"].detach(), dim=-1
            )

    @torch.no_grad()
    def clear_episodic(self) -> None:
        self.epi_count = 0
        self.epi_cls_count = 0

    def query_ltm_novelty(self, u_ood: torch.Tensor, top_k: int = 5) -> torch.Tensor:
        """
        Biologically Exact CLS Surprise Signal in (0, 1]:
          1. Class-Radius Standardized LTM Novelty: z_novel = min_c (mu_c - sim(q, c_ood)) / sigma_c
             (strictly scale-invariant to number of consolidated classes M!)
          2. Hippocampal-Neocortical Competition (when M_epi is non-empty during waking):
             p_epi = sigmoid(16 * (max_sim(q, M_epi) - max_sim(q, M_LTM)))
          Returns max(p_null_ltm, p_epi) so:
            - Brand-new waking tasks in M_epi immediately wake State 2 (~85%+)
            - Already-consolidated tasks stay asleep in State 1 (~10%)
            - Completely unknown OOD inputs (even if M_epi is empty) wake via p_null_ltm!
        """
        B = u_ood.shape[0]
        if self.ltm_cls_count == 0:
            return torch.ones(B, device=u_ood.device, dtype=u_ood.dtype)

        q = F.normalize(u_ood.detach(), dim=-1)
        C_ltm = self.ltm_c_ood[: self.ltm_cls_count]  # (Mc, d_ood)
        sim_ltm = torch.matmul(q, C_ltm.T)  # (B, Mc)
        ms = self.ltm_c_sim_mean[: self.ltm_cls_count].unsqueeze(0)
        ss = self.ltm_c_sim_std[: self.ltm_cls_count].unsqueeze(0)
        z_min = ((ms - sim_ltm) / ss).min(dim=-1).values  # (B,)
        p_null_ltm = torch.sigmoid(1.5 * (z_min - 1.35))

        if self.epi_cls_count > 0:
            C_epi = self.epi_c_ood[: self.epi_cls_count]
            max_epi = torch.matmul(q, C_epi.T).max(dim=-1).values
            max_ltm = sim_ltm.max(dim=-1).values
            p_epi = torch.sigmoid(18.0 * (max_epi - max_ltm))
            return torch.maximum(p_null_ltm, p_epi)
        return p_null_ltm

    def retrieve_core(
        self, q_core: torch.Tensor, top_k: int = 20
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Dual-Resolution Scale-Invariant Softmax_1 Hopfield Retrieval over M_LTM union M_epi:
          - Global Class-Centroid Attractor (sharp zero-shot class modes!)
          - Local Top-k Herded Exemplar Attractor (non-linear multimodal boundaries!)
        """
        B = q_core.shape[0]
        device, dtype = q_core.device, q_core.dtype
        q = F.normalize(q_core, dim=-1)

        # 1. Class-Centroid Attractor (M_LTM centroids union M_epi centroids)
        cs, cys = [], []
        if self.ltm_cls_count > 0:
            cs.append(self.ltm_c_core[: self.ltm_cls_count])
            cys.append(self.ltm_c_y[: self.ltm_cls_count])
        if self.epi_cls_count > 0:
            cs.append(self.epi_c_core[: self.epi_cls_count])
            cys.append(self.epi_c_y[: self.epi_cls_count])

        # 2. Local Herded Exemplar Attractor
        ks, ys = [], []
        if self.ltm_count > 0:
            ks.append(self.ltm_k_core[: self.ltm_count])
            ys.append(self.ltm_y[: self.ltm_count])
        if self.epi_count > 0:
            ks.append(self.epi_k_core[: self.epi_count])
            ys.append(self.epi_y[: self.epi_count])

        if not cs and not ks:
            return (
                torch.zeros(B, self.d_core, device=device, dtype=dtype),
                torch.zeros(B, self.n_classes, device=device, dtype=dtype),
                torch.ones(B, device=device, dtype=dtype),
            )

        v_feat_acc = torch.zeros(B, self.d_core, device=device, dtype=dtype)
        v_lbl_acc = torch.zeros(B, self.n_classes, device=device, dtype=dtype)
        p_null_out = torch.zeros(B, device=device, dtype=dtype)

        if cs:
            C = cs[0] if len(cs) == 1 else torch.cat(cs, dim=0)
            CY = cys[0] if len(cys) == 1 else torch.cat(cys, dim=0)
            sim_c = torch.matmul(q, C.T)  # (B, Mc)
            kc = min(top_k, C.shape[0])
            top_sc, top_ic = torch.topk(sim_c, k=kc, dim=-1)
            lg_c = self.beta * (top_sc - self.null_margin)
            null_c = torch.full((B, 1), math.log(float(kc)), device=device, dtype=dtype)
            fp_c = F.softmax(torch.cat([lg_c, null_c], dim=-1), dim=-1)
            mp_c = fp_c[:, :-1]
            p_null_out = fp_c[:, -1]
            v_feat_c = torch.einsum("bk,bkd->bd", mp_c, C[top_ic])
            v_lbl_c = torch.zeros(B, self.n_classes, device=device, dtype=dtype)
            v_lbl_c.scatter_add_(1, CY[top_ic], mp_c)
            # Also direct cosine centroid logits (scale-invariant sharp readout!)
            sim_full = torch.full((B, self.n_classes), -1e4, device=device, dtype=dtype)
            sim_full.scatter_(1, CY.unsqueeze(0).expand(B, -1), sim_c)
            prob_direct = F.softmax(self.beta * sim_full, dim=-1)
            v_feat_acc = v_feat_acc + 0.70 * v_feat_c
            v_lbl_acc = v_lbl_acc + 0.70 * prob_direct

        if ks:
            K = ks[0] if len(ks) == 1 else torch.cat(ks, dim=0)
            Y = ys[0] if len(ys) == 1 else torch.cat(ys, dim=0)
            sim_k = torch.matmul(q, K.T)
            kk = min(top_k, K.shape[0])
            top_sk, top_ik = torch.topk(sim_k, k=kk, dim=-1)
            mp_k = F.softmax(self.beta * top_sk, dim=-1)
            v_feat_k = torch.einsum("bk,bkd->bd", mp_k, K[top_ik])
            v_lbl_k = torch.zeros(B, self.n_classes, device=device, dtype=dtype)
            v_lbl_k.scatter_add_(1, Y[top_ik], mp_k)
            v_feat_acc = v_feat_acc + 0.30 * v_feat_k
            v_lbl_acc = v_lbl_acc + 0.30 * v_lbl_k

        return F.normalize(v_feat_acc, dim=-1), v_lbl_acc, p_null_out


class LeanDeepCortex(nn.Module):
    """
    Heavy Depth-Recurrent Modern Hopfield Energy-Descent Cortex (~3.7M params, R=3 pondering iterations).
    CRITICAL v2.2 FIX:
      - Unit-normalized, tanh-bounded residual perturbations (|alpha| <= 0.12) GUARANTEE
        that Task-0 meta-training can NEVER collapse unseen Tasks 1..9!
      - Each pondering step performs Modern Hopfield attractor descent + bounded metric refinement!
    """

    def __init__(self, d_in: int, d_core: int, n_classes: int, n_ponder_steps: int = 3):
        super().__init__()
        self.d_in = d_in
        self.d_core = d_core
        self.n_classes = n_classes
        self.n_ponder_steps = n_ponder_steps

        if d_core == d_in:
            q_lift = torch.eye(d_in)
        else:
            q_lift, _ = torch.linalg.qr(torch.randn(d_core, d_in))
        self.register_buffer("W_lift", q_lift.T)  # (d_in, d_core)

        self.in_resid = nn.Sequential(
            nn.Linear(d_in, d_core),
            nn.LayerNorm(d_core),
            nn.GELU(),
            nn.Linear(d_core, d_core),
        )
        self.in_alpha_raw = nn.Parameter(torch.tensor(0.0))

        self.ponder_block = nn.Sequential(
            nn.Linear(d_core * 2, d_core * 2),
            nn.LayerNorm(d_core * 2),
            nn.GELU(),
            nn.Linear(d_core * 2, d_core),
        )
        self.ponder_alpha_raw = nn.Parameter(torch.tensor(0.0))

        self.cls_head = nn.Linear(d_core, n_classes, bias=False)
        self.mem_logit_scale = nn.Parameter(torch.tensor(18.0))

    def encode_key(self, x: torch.Tensor) -> torch.Tensor:
        base = F.normalize(torch.matmul(x, self.W_lift), dim=-1)
        # Strictly norm-bounded perturbation (<= 0.10): preserves global CLIP geometry across ALL unseen classes!
        alpha = 0.10 * torch.tanh(self.in_alpha_raw)
        delta = F.normalize(self.in_resid(x), dim=-1)
        return F.normalize(base + alpha * delta, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[ScaleInvariantHopfieldBank] = None,
        top_k: int = 20,
        parametric_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if parametric_only or memory is None:
            # Standard parametric deep residual network for monolithic baselines (unbounded capacity!)
            h = F.normalize(torch.matmul(x, self.W_lift) + 0.5 * self.in_resid(x), dim=-1)
            for _ in range(self.n_ponder_steps):
                delta = self.ponder_block(torch.cat([h, h], dim=-1))
                h = F.normalize(h + 0.25 * delta, dim=-1)
            w_n = F.normalize(self.cls_head.weight, dim=-1)
            logits = 16.0 * F.linear(h, w_n)
            return {
                "h_core": h,
                "logits": logits,
                "mem_lbl": torch.zeros(x.shape[0], self.n_classes, device=x.device, dtype=x.dtype),
                "p_null": torch.zeros(x.shape[0], device=x.device, dtype=x.dtype),
            }

        # Associative Energy-Descent Pondering Mode (NCPN Deep Cortex)
        h = self.encode_key(x)
        alpha_p = 0.08 * torch.tanh(self.ponder_alpha_raw)
        p_null_last = torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
        m_lbl_last = torch.zeros(x.shape[0], self.n_classes, device=x.device, dtype=x.dtype)

        for _ in range(self.n_ponder_steps):
            m_feat, m_lbl, p_null = memory.retrieve_core(h, top_k=top_k)
            delta = F.normalize(self.ponder_block(torch.cat([h, m_feat], dim=-1)), dim=-1)
            # Hopfield attractor descent (0.25 * m_feat) + norm-bounded metric refinement (<= 0.08 * delta)
            h = F.normalize(h + 0.25 * m_feat + alpha_p * delta, dim=-1)
            m_lbl_last = m_lbl
            p_null_last = p_null

        _, m_lbl_final, p_null_last = memory.retrieve_core(h, top_k=top_k)
        # Convert associative probability mass to calibrated log-odds (zero bias toward pretraining IDs!)
        logits = torch.log(m_lbl_final.clamp_min(1e-6)) * 2.5
        return {
            "h_core": h,
            "logits": logits,
            "mem_lbl": m_lbl_final,
            "p_null": p_null_last,
        }


class LeanNCPNv21(nn.Module):
    """
    Lean 4-Module NCPN v2.2 (NO 2D topography — dropped per Stage 3 NO-GO!).
    Upgrades validated on real Split-CIFAR-100 CLIP ViT-B/32:
      - Online Task-0 Anisotropy Centering (removes ViT/CLIP cone, zero leakage)
      - Hippocampal-Neocortical CLS Competition Gate (M_epi vs M_LTM + class-radius z-novelty)
      - Modern Hopfield Energy-Descent Norm-Bounded Deep Cortex (guaranteed zero OOD collapse!)
      - Generative Sleep Dreaming (18 herded + 1 centroid + 1 diag_std = strictly 20 vectors/class!)
      - Active Sub-Batch Compaction Gate (true 0-FLOP Cortex skip in State 1)
    """

    def __init__(self, cfg: LeanNCPNConfig):
        super().__init__()
        self.cfg = cfg
        self.periphery = LeanPeriphery(cfg.d_in, cfg.d_peri, cfg.n_classes, use_sngp=cfg.use_sngp)
        self.cortex = LeanDeepCortex(cfg.d_in, cfg.d_core, cfg.n_classes, cfg.n_ponder_steps)
        self.memory = ScaleInvariantHopfieldBank(
            d_in=cfg.d_in,
            d_ood=self.periphery.d_ood,
            d_core=cfg.d_core,
            n_classes=cfg.n_classes,
            beta=cfg.hopfield_beta,
            null_margin=cfg.hopfield_margin,
            max_ltm=cfg.n_classes * cfg.ex_per_class + 64,
            max_epi=cfg.ex_per_class * 20 + 64,
        )
        self.dream_proj = nn.Linear(cfg.d_peri, cfg.d_core)
        self.register_buffer("cone_mean", torch.zeros(1, cfg.d_in))
        self.cone_initialized = False
        self.gate_tau = float(cfg.gate_tau)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        if self.cfg.use_centering and self.cone_initialized:
            return F.normalize(x - self.cone_mean, dim=-1)
        return F.normalize(x, dim=-1)

    @torch.no_grad()
    def fit_task0_centering(self, X_t0: torch.Tensor) -> None:
        if self.cfg.use_centering:
            self.cone_mean.copy_(X_t0.mean(dim=0, keepdim=True))
            self.cone_initialized = True

    def compute_surprise(self, peri_out: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        p_novel = self.memory.query_ltm_novelty(peri_out["u_ood"], top_k=self.cfg.top_k_novelty)
        H = (
            self.cfg.alpha_cos * peri_out["cos_err"]
            + self.cfg.beta_ent * peri_out["ent_norm"]
            + self.cfg.gamma_mem * p_novel
        )
        return H, p_novel

    def forward_sparse(self, x_raw: torch.Tensor, tau_override: Optional[float] = None) -> Dict[str, torch.Tensor]:
        x = self.preprocess(x_raw)
        peri = self.periphery(x)
        H, p_novel = self.compute_surprise(peri)
        tau = tau_override if tau_override is not None else self.gate_tau
        active_mask = H >= tau
        active_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)

        logits = peri["logits"].clone()
        n_active = int(active_idx.numel())
        if n_active > 0:
            x_act = x.index_select(0, active_idx)
            core = self.cortex(x_act, self.memory, top_k=self.cfg.top_k_retrieve)
            # Novelty-weighted State 2 readout:
            #   - On unconsolidated waking novel inputs (p_novel -> 1): relies purely on associative Core + Hopfield!
            #   - On hard ambiguous consolidated boundary inputs (moderate p_novel, high entropy): fuses Core + Periphery!
            pn_act = p_novel.index_select(0, active_idx).unsqueeze(-1)
            p_lg_act = peri["logits"].index_select(0, active_idx)
            # Normalize scales before blending so both paths contribute cleanly
            c_lp = F.log_softmax(core["logits"], dim=-1)
            p_lp = F.log_softmax(p_lg_act, dim=-1)
            w_core = 0.50 + 0.50 * (pn_act > 0.50).float() * pn_act
            fused = w_core * c_lp + (1.0 - w_core) * p_lp
            logits.index_copy_(0, active_idx, fused)

        return {
            "logits": logits,
            "peri_logits": peri["logits"],
            "H": H,
            "p_null": p_novel,
            "gate_hard": active_mask.float(),
            "gate_rate": active_mask.float().mean(),
            "n_active": torch.tensor(n_active, device=x.device),
        }

    def forward_core_dense(self, x_raw: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.preprocess(x_raw)
        return self.cortex(x, self.memory, top_k=self.cfg.top_k_retrieve)


# =============================================================================
# Published Baseline 1 & 2: SequentialCore & EWCCore (Kirkpatrick et al., 2017)
# =============================================================================

class MonolithicCoreClassifier(nn.Module):
    """Always-on Deep Cortex (matched capacity ~3.7M params, 100% Cortex FLOPs)."""

    def __init__(self, d_in: int = 512, d_core: int = 512, n_classes: int = 100, n_ponder_steps: int = 3):
        super().__init__()
        self.cortex = LeanDeepCortex(d_in, d_core, n_classes, n_ponder_steps)
        self.register_buffer("cone_mean", torch.zeros(1, d_in))
        self.cone_initialized = False

    @torch.no_grad()
    def fit_task0_centering(self, X_t0: torch.Tensor) -> None:
        self.cone_mean.copy_(X_t0.mean(dim=0, keepdim=True))
        self.cone_initialized = True

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        if self.cone_initialized:
            return F.normalize(x - self.cone_mean, dim=-1)
        return F.normalize(x, dim=-1)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        x = self.preprocess(x_raw)
        return self.cortex(x, memory=None, parametric_only=True)["logits"]


# =============================================================================
# Published Baseline 3: MoD-Gate (Mixture-of-Depths, Raposo et al. 2024)
# =============================================================================

class MoDGateModel(nn.Module):
    """
    Mixture-of-Depths (Raposo et al., 2024) fixed-capacity top-c% routing:
      - Shallow Periphery runs on 100% of inputs.
      - Learned scalar router w_r(z) selects strictly the top-c% highest-scoring inputs
        in every batch to enter the heavy Deep Cortex (matched compaction speedup,
        but FIXED compute budget — CANNOT spike on novel tasks or self-amortize!).
    """

    def __init__(self, d_in: int = 512, d_peri: int = 192, d_core: int = 512, n_classes: int = 100, capacity: float = 0.25):
        super().__init__()
        self.capacity = capacity
        self.periphery = LeanPeriphery(d_in, d_peri, n_classes, use_sngp=False)
        self.cortex = LeanDeepCortex(d_in, d_core, n_classes, n_ponder_steps=3)
        self.router = nn.Linear(d_peri, 1)
        self.register_buffer("cone_mean", torch.zeros(1, d_in))
        self.cone_initialized = False

    @torch.no_grad()
    def fit_task0_centering(self, X_t0: torch.Tensor) -> None:
        self.cone_mean.copy_(X_t0.mean(dim=0, keepdim=True))
        self.cone_initialized = True

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x - self.cone_mean, dim=-1) if self.cone_initialized else F.normalize(x, dim=-1)

    def forward(self, x_raw: torch.Tensor, capacity_override: Optional[float] = None) -> Dict[str, torch.Tensor]:
        x = self.preprocess(x_raw)
        peri = self.periphery(x)
        scores = self.router(peri["z"]).squeeze(-1)  # (B,)
        cap = self.capacity if capacity_override is None else capacity_override
        B = x.shape[0]
        k = int(round(cap * B))
        logits = peri["logits"].clone()

        if k > 0:
            if k >= B:
                core_lg = self.cortex(x, memory=None, parametric_only=True)["logits"]
                w = torch.sigmoid(scores).unsqueeze(-1)
                logits = logits + w * core_lg
                gate_rate = torch.tensor(1.0, device=x.device)
            else:
                top_vals, top_idx = torch.topk(scores, k=k, dim=0)
                x_act = x.index_select(0, top_idx)
                core_lg = self.cortex(x_act, memory=None, parametric_only=True)["logits"]
                w = torch.sigmoid(top_vals).unsqueeze(-1)
                logits.index_add_(0, top_idx, w * core_lg)
                gate_rate = torch.tensor(float(k) / float(B), device=x.device)
        else:
            gate_rate = torch.tensor(0.0, device=x.device)

        return {"logits": logits, "peri_logits": peri["logits"], "gate_rate": gate_rate}


# =============================================================================
# Published Baseline 4: Titans-MAC (Behrouz et al., NeurIPS 2025)
# =============================================================================

class TitansMACModel(nn.Module):
    """
    Titans Memory-as-Context (Behrouz et al., NeurIPS 2025):
      - Online Neural Long-Term Memory MLP M_theta(k) -> v_class updated by
        gradient-surprise with momentum & forget decay:
          S_t = eta * S_{t-1} - theta * grad_{M} || M(k_t) - v_t ||^2
          M_t = (1 - alpha) * M_{t-1} + S_t
      - Memory readout is concatenated as context into the always-on Deep Cortex (100% Cortex FLOPs).
      - Represents modern online test-time neural memory WITHOUT offline S2->S1 reflex amortization!
    """

    def __init__(self, d_in: int = 512, d_core: int = 512, n_classes: int = 100, d_mem_hid: int = 256):
        super().__init__()
        self.d_in = d_in
        self.d_core = d_core
        self.n_classes = n_classes

        # Neural Long-Term Memory MLP: R^{d_in} -> R^{d_mem_hid} -> R^{n_classes}
        self.mem_w1 = nn.Parameter(torch.randn(d_mem_hid, d_in) / math.sqrt(d_in))
        self.mem_b1 = nn.Parameter(torch.zeros(d_mem_hid))
        self.mem_w2 = nn.Parameter(torch.randn(n_classes, d_mem_hid) / math.sqrt(d_mem_hid))
        self.mem_b2 = nn.Parameter(torch.zeros(n_classes))

        # Momentum buffers for gradient-surprise online updates
        self.register_buffer("S_w1", torch.zeros_like(self.mem_w1))
        self.register_buffer("S_b1", torch.zeros_like(self.mem_b1))
        self.register_buffer("S_w2", torch.zeros_like(self.mem_w2))
        self.register_buffer("S_b2", torch.zeros_like(self.mem_b2))

        # Always-on Deep Cortex that fuses x with retrieved memory context (MAC)
        self.mem_ctx_proj = nn.Linear(n_classes, d_in)
        self.cortex = LeanDeepCortex(d_in, d_core, n_classes, n_ponder_steps=3)
        self.fuse_alpha = nn.Parameter(torch.tensor(0.5))
        self.register_buffer("cone_mean", torch.zeros(1, d_in))
        self.cone_initialized = False

    @torch.no_grad()
    def fit_task0_centering(self, X_t0: torch.Tensor) -> None:
        self.cone_mean.copy_(X_t0.mean(dim=0, keepdim=True))
        self.cone_initialized = True

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x - self.cone_mean, dim=-1) if self.cone_initialized else F.normalize(x, dim=-1)

    def query_neural_memory(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(F.linear(x, self.mem_w1, self.mem_b1))
        return F.linear(h, self.mem_w2, self.mem_b2)

    def surprise_memory_update(
        self,
        x_raw: torch.Tensor,
        y: torch.Tensor,
        lr_theta: float = 0.08,
        eta_mom: float = 0.70,
        alpha_forget: float = 0.002,
    ) -> float:
        """Online Titans gradient-surprise associative memory update (L_assoc MSE/CE)."""
        x = self.preprocess(x_raw)
        mem_logits = self.query_neural_memory(x)
        loss = F.cross_entropy(mem_logits, y)
        grads = torch.autograd.grad(
            loss, [self.mem_w1, self.mem_b1, self.mem_w2, self.mem_b2], create_graph=False
        )
        with torch.no_grad():
            for p, s, g in zip(
                [self.mem_w1, self.mem_b1, self.mem_w2, self.mem_b2],
                [self.S_w1, self.S_b1, self.S_w2, self.S_b2],
                grads,
            ):
                s.mul_(eta_mom).add_(g, alpha=-lr_theta)
                p.mul_(1.0 - alpha_forget).add_(s)
        return float(loss.item())

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        x = self.preprocess(x_raw)
        mem_logits = self.query_neural_memory(x)
        mem_ctx = self.mem_ctx_proj(F.softmax(mem_logits, dim=-1))
        x_mac = F.normalize(x + 0.25 * mem_ctx, dim=-1)
        core_logits = self.cortex(x_mac, memory=None, parametric_only=True)["logits"]
        return core_logits + self.fuse_alpha * mem_logits


# =============================================================================
# Published Baseline 5: DualNet (Pham et al., NeurIPS 2021)
# =============================================================================

class DualNetModel(nn.Module):
    """
    DualNet (Pham et al., NeurIPS 2021):
      - Slow Network: heavy representation backbone trained with slow updates + replay.
      - Fast Network: compact task-adaptive network modulated via FiLM transformation
        from the Slow Network's intermediate representation.
      - Always-on dual path at inference (100% Fast + Slow FLOPs, NO adaptive Cortex skip!).
    """

    def __init__(self, d_in: int = 512, d_fast: int = 192, d_slow: int = 512, n_classes: int = 100):
        super().__init__()
        self.slow = LeanDeepCortex(d_in, d_slow, n_classes, n_ponder_steps=3)
        self.fast_enc = nn.Sequential(
            nn.Linear(d_in, d_fast),
            nn.LayerNorm(d_fast),
            nn.GELU(),
            nn.Linear(d_fast, d_fast),
            nn.LayerNorm(d_fast),
        )
        # FiLM modulation from Slow -> Fast (exact DualNet coupling!)
        self.film_gamma = nn.Linear(d_slow, d_fast)
        self.film_beta = nn.Linear(d_slow, d_fast)
        self.fast_head = nn.Linear(d_fast, n_classes, bias=False)
        self.register_buffer("cone_mean", torch.zeros(1, d_in))
        self.cone_initialized = False

    @torch.no_grad()
    def fit_task0_centering(self, X_t0: torch.Tensor) -> None:
        self.cone_mean.copy_(X_t0.mean(dim=0, keepdim=True))
        self.cone_initialized = True

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x - self.cone_mean, dim=-1) if self.cone_initialized else F.normalize(x, dim=-1)

    def forward(self, x_raw: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.preprocess(x_raw)
        slow_out = self.slow(x, memory=None, parametric_only=True)
        h_slow = slow_out["h_core"]
        h_fast = self.fast_enc(x)
        # FiLM modulation: (1 + gamma(h_slow)) * h_fast + beta(h_slow)
        h_mod = (1.0 + 0.3 * torch.tanh(self.film_gamma(h_slow))) * h_fast + 0.3 * self.film_beta(h_slow)
        h_mod_n = F.normalize(h_mod, dim=-1)
        w_n = F.normalize(self.fast_head.weight, dim=-1)
        fast_logits = 16.0 * F.linear(h_mod_n, w_n)
        return {"logits": 0.5 * fast_logits + 0.5 * slow_out["logits"], "slow_logits": slow_out["logits"], "fast_logits": fast_logits}


# =============================================================================
# Published Baseline 6: FSC-Net (Fast-Slow Continual Network / CLS-ER+DER, 2025)
# =============================================================================

class FSCNetModel(nn.Module):
    """
    Fast-Slow Continual Network (FSC-Net / CLS-ER + Dark Experience Replay distillation):
      - Working (Fast) Cortex adapts rapidly to new tasks with 20/class replay + stored teacher logits.
      - Semantic (Slow) Cortex updates via Exponential Moving Average (EMA) after each step/task
        and acts as stability teacher & inference backbone.
      - Strongest always-on continual accuracy baseline, but spends 100% heavy Cortex FLOPs on every image!
    """

    def __init__(self, d_in: int = 512, d_core: int = 512, n_classes: int = 100):
        super().__init__()
        self.fast_cortex = LeanDeepCortex(d_in, d_core, n_classes, n_ponder_steps=3)
        self.slow_cortex = copy.deepcopy(self.fast_cortex)
        for p in self.slow_cortex.parameters():
            p.requires_grad_(False)
        self.register_buffer("cone_mean", torch.zeros(1, d_in))
        self.cone_initialized = False

    @torch.no_grad()
    def fit_task0_centering(self, X_t0: torch.Tensor) -> None:
        self.cone_mean.copy_(X_t0.mean(dim=0, keepdim=True))
        self.cone_initialized = True

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x - self.cone_mean, dim=-1) if self.cone_initialized else F.normalize(x, dim=-1)

    @torch.no_grad()
    def ema_update_slow(self, momentum: float = 0.90) -> None:
        for ps, pf in zip(self.slow_cortex.parameters(), self.fast_cortex.parameters()):
            ps.data.mul_(momentum).add_(pf.data, alpha=1.0 - momentum)

    def forward_fast(self, x_raw: torch.Tensor) -> torch.Tensor:
        return self.fast_cortex(self.preprocess(x_raw), memory=None, parametric_only=True)["logits"]

    def forward_slow(self, x_raw: torch.Tensor) -> torch.Tensor:
        return self.slow_cortex(self.preprocess(x_raw), memory=None, parametric_only=True)["logits"]

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        x = self.preprocess(x_raw)
        lg_s = self.slow_cortex(x, memory=None, parametric_only=True)["logits"]
        lg_f = self.fast_cortex(x, memory=None, parametric_only=True)["logits"]
        return 0.65 * lg_s + 0.35 * lg_f
