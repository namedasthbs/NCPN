"""
NCPN v2: Differentiable PyTorch Implementation of all 5 Modules + Objectives.

Implements:
  1. PeripheryEncoder (L1 Fast Path + Collapse-Proof Multi-Signal Surprise)
  2. GHRRBinding (Fixed-Width Unitary Non-Commutative Quaternion/SU(2) Binding)
     & HRRBinding (Commutative Circular Convolution baseline)
  3. TopographicComputeGate & TopographicExpertCortex (Fixed 2D Grid + TopoLoss
     + Active Sub-Batch Compaction for real 0-FLOP Cortex skipping)
  4. RecurrentDeepCortex (Depth-Recurrent Pondering Block, zero cross-input state)
  5. TwoTierHopfieldMemory (OutEffHop Softmax_1 + Plastic Episodic Buffer + LTM Bank)
  6. NCPNv2 unified model with State 1 (Fast), State 2 (Deep), and State 3 (Curated Dreaming).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Module 2: Fixed-Width Binding Operators (GHRR / Unit-Quaternion vs HRR)
# =============================================================================

def _unit_quaternions(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Reshape (..., D) -> (..., D//4, 4) and project onto unit S^3 (SU(2) unitary)."""
    assert x.shape[-1] % 4 == 0, f"Dimension {x.shape[-1]} must be divisible by 4 for GHRR quaternion binding"
    q = x.view(*x.shape[:-1], x.shape[-1] // 4, 4)
    return q / q.norm(dim=-1, keepdim=True).clamp_min(eps)


def quaternion_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Non-commutative, norm-preserving Hamilton product on (..., K, 4)."""
    a, b, c, d = q1.unbind(dim=-1)
    e, f, g, h = q2.unbind(dim=-1)
    return torch.stack(
        [
            a * e - b * f - c * g - d * h,
            a * f + b * e + c * h - d * g,
            a * g - b * h + c * e + d * f,
            a * h + b * g - c * f + d * e,
        ],
        dim=-1,
    )


def quaternion_conj(q: torch.Tensor) -> torch.Tensor:
    """Exact inverse for unit quaternions: q^{-1} = (a, -b, -c, -d)."""
    a, b, c, d = q.unbind(dim=-1)
    return torch.stack([a, -b, -c, -d], dim=-1)


class GHRRBinding(nn.Module):
    """
    Fixed-width (D), non-commutative, unitary Role-Filler binding via SU(2)^{D/4}
    (the m=2 Generalized Holographic Reduced Representation special case).

    Properties:
      - Dimensionality: R^D x R^D -> R^D (ZERO D^2 blow-up!)
      - Non-commutative: bind(r, f) != bind(f, r)
      - Norm-preserving: ||bind(r, f)|| = sqrt(D/4) regardless of binding depth
      - Exact O(D) inverse unbinding via quaternion conjugate.
    """

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 4 == 0
        self.dim = dim

    def bind(self, role: torch.Tensor, filler: torch.Tensor) -> torch.Tensor:
        qr = _unit_quaternions(role)
        qf = _unit_quaternions(filler)
        return quaternion_mul(qr, qf).reshape_as(role)

    def unbind_left(self, role: torch.Tensor, bound: torch.Tensor) -> torch.Tensor:
        """Recover filler from bind(role, filler) via role^{-1} * bound."""
        qr_inv = quaternion_conj(_unit_quaternions(role))
        qb = bound.view(*bound.shape[:-1], self.dim // 4, 4)
        return quaternion_mul(qr_inv, qb).reshape_as(bound)

    def unbind_right(self, bound: torch.Tensor, filler: torch.Tensor) -> torch.Tensor:
        """Recover role from bind(role, filler) via bound * filler^{-1}."""
        qb = bound.view(*bound.shape[:-1], self.dim // 4, 4)
        qf_inv = quaternion_conj(_unit_quaternions(filler))
        return quaternion_mul(qb, qf_inv).reshape_as(bound)

    def bundle(self, roles: torch.Tensor, fillers: torch.Tensor) -> torch.Tensor:
        """s = LayerNorm / mean-scaled sum_i bind(role_i, filler_i). Inputs: (B, K, D) -> (B, D)."""
        bound = self.bind(roles, fillers)  # (B, K, D)
        return bound.sum(dim=1) / math.sqrt(float(roles.shape[1]))


class HRRBinding(nn.Module):
    """Commutative Holographic Reduced Representation via FFT circular convolution (baseline)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def bind(self, role: torch.Tensor, filler: torch.Tensor) -> torch.Tensor:
        r_n = F.normalize(role, dim=-1)
        f_n = F.normalize(filler, dim=-1)
        rf = torch.fft.rfft(r_n, dim=-1)
        ff = torch.fft.rfft(f_n, dim=-1)
        return torch.fft.irfft(rf * ff, n=self.dim, dim=-1) * math.sqrt(float(self.dim))

    def bundle(self, roles: torch.Tensor, fillers: torch.Tensor) -> torch.Tensor:
        bound = self.bind(roles, fillers)
        return bound.sum(dim=1) / math.sqrt(float(roles.shape[1]))


# =============================================================================
# Module 1: Periphery (Fast Path / L1 Cache + Collapse-Proof Surprise)
# =============================================================================

class PeripheryEncoder(nn.Module):
    """
    Shallow L1 Fast-Path Encoder + Predictive Entropy + Latent Self-Predictor.
    v2.1 Upgrade (SNGP-style Distance-Preserving Novelty Projection):
      - Keeps a frozen orthonormal projection W_ood so discriminative task training
        CANNOT collapse unseen orthogonal OOD directions onto ID clusters!
      - Supports both v2 collapse-proof surprise and v1 naive MSE surprise.
    """

    def __init__(self, d_in: int, d_peri: int, n_classes: int, bottleneck_ratio: int = 4):
        super().__init__()
        self.d_in = d_in
        self.d_peri = d_peri
        self.n_classes = n_classes

        self.encoder = nn.Sequential(
            nn.Linear(d_in, d_peri),
            nn.GELU(),
            nn.Linear(d_peri, d_peri),
        )
        self.norm = nn.LayerNorm(d_peri)
        self.head = nn.Linear(d_peri, n_classes)

        # Frozen distance-preserving orthonormal projection for collapse-proof OOD novelty (SNGP principle)
        raw_w = torch.randn(d_in, d_peri)
        q_w, _ = torch.linalg.qr(raw_w)
        self.register_buffer("W_ood", q_w)  # (d_in, d_peri), columns orthonormal

        # Compact latent auto-predictor operating on distance-preserving representation u_ood
        d_bot = max(8, d_peri // bottleneck_ratio)
        self.predictor = nn.Sequential(
            nn.Linear(d_peri, d_bot),
            nn.GELU(),
            nn.Linear(d_bot, d_peri),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_raw = self.encoder(x)
        z = self.norm(z_raw)
        logits = self.head(z)

        # Distance-preserving OOD embedding (cannot be collapsed by discriminative CE!)
        u_ood = F.normalize(torch.matmul(x, self.W_ood), dim=-1)
        u_hat = self.predictor(u_ood)

        # Normalized predictive entropy in [0, 1]
        probs = F.softmax(logits, dim=-1)
        ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
        ent_norm = ent / math.log(float(self.n_classes))

        # v2 collapse-proof cosine prediction error on distance-preserving u_ood in [0, 1]
        cos_err = 0.5 * (1.0 - F.cosine_similarity(u_ood, u_hat, dim=-1))

        # v1 naive unnormalized latent MSE (allows norm collapse if backpropagated!)
        z_hat_v1 = self.predictor(z_raw)
        mse_v1 = (z_raw - z_hat_v1).pow(2).mean(dim=-1)

        return {
            "z": z,
            "u_ood": u_ood,
            "z_raw": z_raw,
            "z_hat": u_hat,
            "logits": logits,
            "ent_norm": ent_norm,
            "cos_err": cos_err,
            "mse_v1": mse_v1,
        }


# =============================================================================
# Module 5: Two-Tier Softmax_1 Modern Hopfield Memory (OutEffHop)
# =============================================================================

class TwoTierHopfieldMemory(nn.Module):
    """
    Outlier-Efficient Modern Hopfield Memory (Softmax_1, Hu et al. ICML 2024)
    with Two Tiers:
      - Consolidated Long-Term Memory (LTM): read-only during waking, updated in State 3 Dreaming.
      - Plastic Episodic Buffer (EPI): written online during waking when H(x) > tau.

    Key math (Softmax_1 with null attractor +1):
      p_j = exp(beta * (q . k_j - margin)) / (1 + sum_l exp(beta * (q . k_l - margin)))
      p_null = 1 / (1 + sum_l exp(beta * (q . k_l - margin))) in (0, 1]
      mem_out = sum_j p_j * v_j

    When q matches nothing in memory (q . k_j < margin for all j):
      - mem_out cleanly approaches 0 (ZERO hallucinated mixture!)
      - p_null cleanly approaches 1 (exact calibrated novelty signal!)
    """

    def __init__(
        self,
        d_key: int,
        d_val: int,
        n_classes: int,
        beta: float = 12.0,
        null_margin: float = 0.65,
        max_ltm: int = 512,
        max_epi: int = 256,
    ):
        super().__init__()
        self.d_key = d_key
        self.d_val = d_val
        self.n_classes = n_classes
        self.beta = beta
        self.null_margin = null_margin
        self.max_ltm = max_ltm
        self.max_epi = max_epi

        # Consolidated Long-Term Bank (keys in Periphery space AND Core space + values + labels)
        self.register_buffer("ltm_k_peri", torch.zeros(max_ltm, d_key))
        self.register_buffer("ltm_k_core", torch.zeros(max_ltm, d_val))
        self.register_buffer("ltm_v_feat", torch.zeros(max_ltm, d_val))
        self.register_buffer("ltm_v_lbl", torch.zeros(max_ltm, n_classes))
        self.register_buffer("ltm_x_raw", torch.zeros(0))  # lazily resized on first write
        self.ltm_count = 0

        # Plastic Episodic Buffer (high-surprise waking episodes waiting for Dream consolidation)
        self.register_buffer("epi_k_core", torch.zeros(max_epi, d_val))
        self.register_buffer("epi_v_feat", torch.zeros(max_epi, d_val))
        self.register_buffer("epi_v_lbl", torch.zeros(max_epi, n_classes))
        self.register_buffer("epi_x_raw", torch.zeros(0))
        self.epi_count = 0

    @torch.no_grad()
    def write_episodic(
        self,
        x_raw: torch.Tensor,
        k_core: torch.Tensor,
        v_feat: torch.Tensor,
        y_onehot: torch.Tensor,
    ) -> None:
        """Append waking high-surprise episodes into the plastic Episodic Buffer."""
        n = x_raw.shape[0]
        if n == 0:
            return
        if self.epi_x_raw.numel() == 0:
            self.epi_x_raw = torch.zeros(self.max_epi, x_raw.shape[-1], device=x_raw.device, dtype=x_raw.dtype)
        k_n = F.normalize(k_core.detach(), dim=-1)
        v_n = v_feat.detach()
        lbl = y_onehot.detach()

        if self.epi_count + n <= self.max_epi:
            s, e = self.epi_count, self.epi_count + n
            self.epi_k_core[s:e] = k_n
            self.epi_v_feat[s:e] = v_n
            self.epi_v_lbl[s:e] = lbl
            self.epi_x_raw[s:e] = x_raw.detach()
            self.epi_count = e
        else:
            # Ring overwrite oldest slots if buffer fills
            take = min(n, self.max_epi)
            self.epi_k_core = torch.roll(self.epi_k_core, shifts=-take, dims=0)
            self.epi_v_feat = torch.roll(self.epi_v_feat, shifts=-take, dims=0)
            self.epi_v_lbl = torch.roll(self.epi_v_lbl, shifts=-take, dims=0)
            self.epi_x_raw = torch.roll(self.epi_x_raw, shifts=-take, dims=0)
            self.epi_k_core[-take:] = k_n[-take:]
            self.epi_v_feat[-take:] = v_n[-take:]
            self.epi_v_lbl[-take:] = lbl[-take:]
            self.epi_x_raw[-take:] = x_raw.detach()[-take:]
            self.epi_count = self.max_epi

    @torch.no_grad()
    def write_ltm(
        self,
        x_raw: torch.Tensor,
        k_peri: torch.Tensor,
        k_core: torch.Tensor,
        v_feat: torch.Tensor,
        y_onehot: torch.Tensor,
    ) -> None:
        """Consolidate vetted prototypes into Long-Term Memory during State 3 Dreaming."""
        n = x_raw.shape[0]
        if n == 0:
            return
        if self.ltm_x_raw.numel() == 0:
            self.ltm_x_raw = torch.zeros(self.max_ltm, x_raw.shape[-1], device=x_raw.device, dtype=x_raw.dtype)
        kp_n = F.normalize(k_peri.detach(), dim=-1)
        kc_n = F.normalize(k_core.detach(), dim=-1)
        take = min(n, self.max_ltm - self.ltm_count)
        if take > 0:
            s, e = self.ltm_count, self.ltm_count + take
            self.ltm_k_peri[s:e] = kp_n[:take]
            self.ltm_k_core[s:e] = kc_n[:take]
            self.ltm_v_feat[s:e] = v_feat.detach()[:take]
            self.ltm_v_lbl[s:e] = y_onehot.detach()[:take]
            self.ltm_x_raw[s:e] = x_raw.detach()[:take]
            self.ltm_count = e

    @torch.no_grad()
    def refresh_ltm_periphery_keys(self, periphery: PeripheryEncoder) -> None:
        """Re-encode stored LTM x_raw keys in distance-preserving u_ood space."""
        if self.ltm_count == 0 or self.ltm_x_raw.numel() == 0:
            return
        out = periphery(self.ltm_x_raw[: self.ltm_count])
        self.ltm_k_peri[: self.ltm_count] = F.normalize(out["u_ood"].detach(), dim=-1)

    @torch.no_grad()
    def clear_episodic(self) -> None:
        self.epi_count = 0

    def query_ltm_novelty(self, u_ood: torch.Tensor, top_k_local: int = 5) -> torch.Tensor:
        """
        Scale-Invariant Top-k Softmax_1 Null-Attractor Novelty in (0, 1].
        Fixes the O(log M) null-attractor dilution bug of raw Softmax_1 as LTM grows!
        Evaluates log-mean-exp over the top-k closest LTM prototypes against null_margin:
          p_null = sigmoid(-(LSE_topk(beta*(sim - margin)) - log(k)))
        """
        B = u_ood.shape[0]
        if self.ltm_count == 0:
            return torch.ones(B, device=u_ood.device, dtype=u_ood.dtype)
        q = F.normalize(u_ood.detach(), dim=-1)
        k = self.ltm_k_peri[: self.ltm_count]  # (M, d_key)
        sim = torch.matmul(q, k.T)  # (B, M) in [-1, 1]
        kk = min(top_k_local, self.ltm_count)
        top_sim = torch.topk(sim, k=kk, dim=-1).values  # (B, kk)
        logits = self.beta * (top_sim - self.null_margin)
        lme = torch.logsumexp(logits, dim=-1) - math.log(float(kk))
        return torch.sigmoid(-lme)

    def retrieve_core(
        self,
        q_core: torch.Tensor,
        use_softmax1: bool = True,
        top_k_ret: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Query combined (LTM + Episodic) memory in Core space using scale-invariant Top-k Softmax_1.
        Returns:
          v_feat_out: (B, d_val)
          v_lbl_out : (B, n_classes)
          p_null    : (B,) null-attractor probability (0 if standard softmax)
        """
        B = q_core.shape[0]
        device = q_core.device
        dtype = q_core.dtype

        ks, vfs, vls = [], [], []
        if self.ltm_count > 0:
            ks.append(self.ltm_k_core[: self.ltm_count])
            vfs.append(self.ltm_v_feat[: self.ltm_count])
            vls.append(self.ltm_v_lbl[: self.ltm_count])
        if self.epi_count > 0:
            ks.append(self.epi_k_core[: self.epi_count])
            vfs.append(self.epi_v_feat[: self.epi_count])
            vls.append(self.epi_v_lbl[: self.epi_count])

        if not ks:
            return (
                torch.zeros(B, self.d_val, device=device, dtype=dtype),
                torch.zeros(B, self.n_classes, device=device, dtype=dtype),
                torch.ones(B, device=device, dtype=dtype),
            )

        K = torch.cat(ks, dim=0)    # (M_tot, d_val)
        VF = torch.cat(vfs, dim=0)  # (M_tot, d_val)
        VL = torch.cat(vls, dim=0)  # (M_tot, n_classes)

        q = F.normalize(q_core, dim=-1)
        sim = torch.matmul(q, K.T)  # (B, M_tot)

        if use_softmax1:
            kk = min(top_k_ret, K.shape[0])
            top_sim, top_idx = torch.topk(sim, k=kk, dim=-1)  # (B, kk)
            logits = self.beta * (top_sim - self.null_margin)
            # Null attractor scaled by log(kk) so threshold is strictly invariant to M_tot!
            null_logit = torch.full((B, 1), math.log(float(kk)), device=device, dtype=dtype)
            full_probs = F.softmax(torch.cat([logits, null_logit], dim=-1), dim=-1)
            mem_probs = full_probs[:, :-1]  # (B, kk)
            p_null = full_probs[:, -1]
            v_feat_out = torch.einsum("bk,bkd->bd", mem_probs, VF[top_idx])
            v_lbl_out = torch.einsum("bk,bkc->bc", mem_probs, VL[top_idx])
            return v_feat_out, v_lbl_out, p_null
        else:
            mem_probs = F.softmax(self.beta * sim, dim=-1)
            p_null = torch.zeros(B, device=device, dtype=dtype)
            v_feat_out = torch.matmul(mem_probs, VF)
            v_lbl_out = torch.matmul(mem_probs, VL)
            return v_feat_out, v_lbl_out, p_null


# =============================================================================
# Module 4: Depth-Recurrent Deep Cortex (Pondering Steps r = 1..R)
# =============================================================================

class RecurrentDeepCortex(nn.Module):
    """
    Depth-Recurrent Heavy Reasoning Engine (zero cross-sample persistent context).
    v2.1 Upgrade:
      - Distance-preserving orthonormal residual stem so meta-training on aux tasks
        NEVER collapses unseen novel task subspaces!
      - Bias-free Hopfield associative readout so frozen Core generalizes zero-shot
        to arbitrary novel class IDs stored in M_epi!
    """

    def __init__(self, d_in: int, d_core: int, n_classes: int, n_ponder_steps: int = 3):
        super().__init__()
        self.d_in = d_in
        self.d_core = d_core
        self.n_classes = n_classes
        self.n_ponder_steps = n_ponder_steps

        # Distance-preserving orthonormal lift R^{d_in} -> R^{d_core}
        raw_lift = torch.randn(d_core, d_in)
        q_lift, _ = torch.linalg.qr(raw_lift)  # (d_core, d_in), columns orthonormal!
        self.register_buffer("W_lift", q_lift.T)  # (d_in, d_core)

        self.in_resid = nn.Sequential(
            nn.Linear(d_in, d_core),
            nn.GELU(),
            nn.Linear(d_core, d_core),
        )
        self.in_alpha = nn.Parameter(torch.tensor(0.25))
        self.in_norm = nn.LayerNorm(d_core)

        # Shared recurrent pondering block (MoR-style parameter sharing across depth!)
        self.ponder_block = nn.Sequential(
            nn.Linear(d_core * 2, d_core * 2),
            nn.GELU(),
            nn.Linear(d_core * 2, d_core),
        )
        self.ponder_norm = nn.LayerNorm(d_core)
        # Parametric head used ONLY in monolithic sequential baseline; associative mode uses bias-free Hopfield readout
        self.cls_head = nn.Linear(d_core, n_classes)
        self.mem_logit_scale = nn.Parameter(torch.tensor(12.0))

    def encode_key(self, x: torch.Tensor) -> torch.Tensor:
        base = torch.matmul(x, self.W_lift)
        return self.in_norm(base + self.in_alpha * self.in_resid(x))

    def forward(
        self,
        x: torch.Tensor,
        memory: TwoTierHopfieldMemory,
        use_softmax1: bool = True,
        ponder_steps: Optional[int] = None,
        parametric_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        R = ponder_steps if ponder_steps is not None else self.n_ponder_steps
        h = self.encode_key(x)
        mem_lbl_acc = torch.zeros(x.shape[0], self.n_classes, device=x.device, dtype=x.dtype)
        p_null_last = torch.ones(x.shape[0], device=x.device, dtype=x.dtype)

        for _ in range(R):
            m_feat, m_lbl, p_null = memory.retrieve_core(h, use_softmax1=use_softmax1)
            delta = self.ponder_block(torch.cat([h, m_feat], dim=-1))
            h = self.ponder_norm(h + 0.35 * delta)
            mem_lbl_acc = m_lbl
            p_null_last = p_null

        if parametric_only:
            logits = self.cls_head(h)
        else:
            # Final converged Hopfield associative readout (zero bias toward pretraining class IDs!)
            _, m_lbl_final, p_null_last = memory.retrieve_core(h, use_softmax1=use_softmax1)
            logits = self.mem_logit_scale * m_lbl_final
            mem_lbl_acc = m_lbl_final
        return {
            "h_core": h,
            "logits": logits,
            "mem_lbl": mem_lbl_acc,
            "p_null": p_null_last,
        }


# =============================================================================
# Unified NCPN v2 System (with State 1, State 2, State 3 + Compaction Speedup)
# =============================================================================

@dataclass
class NCPNConfig:
    d_in: int = 64
    d_peri: int = 48
    d_core: int = 192
    n_classes: int = 20
    n_ponder_steps: int = 3
    alpha_cos: float = 0.15
    beta_ent: float = 0.25
    gamma_mem: float = 0.60
    gate_tau: float = 0.42
    gate_sharpness: float = 12.0
    hopfield_beta: float = 16.0
    hopfield_margin: float = 0.40
    v1_mode: bool = False  # True reproduces v1 vulnerabilities (naive MSE + lambda*sum(g) + naive dream)


class NCPNv2(nn.Module):
    """
    Neuromodulated Core-Periphery Network (v2, with v1 ablation switch).
    Supports:
      - Differentiable soft-gated forward (training)
      - Hard-compacted sparse inference (State 1 skips DeepCortex with literal 0 Cortex FLOPs!)
      - State 3 Offline Curated Dreaming (1:1 replay + projected cosine alignment + KL distillation)
    """

    def __init__(self, cfg: NCPNConfig):
        super().__init__()
        self.cfg = cfg
        self.periphery = PeripheryEncoder(cfg.d_in, cfg.d_peri, cfg.n_classes)
        self.cortex = RecurrentDeepCortex(cfg.d_in, cfg.d_core, cfg.n_classes, cfg.n_ponder_steps)
        self.memory = TwoTierHopfieldMemory(
            d_key=cfg.d_peri,
            d_val=cfg.d_core,
            n_classes=cfg.n_classes,
            beta=cfg.hopfield_beta,
            null_margin=cfg.hopfield_margin,
        )
        # Learnable projection head for State 3 intermediate latent alignment (d_peri -> d_core)
        self.dream_proj = nn.Linear(cfg.d_peri, cfg.d_core)

        # Learnable gate parameters (for v1 ablation vs v2 calibrated gate)
        self.gate_w = nn.Parameter(torch.tensor(cfg.gate_sharpness))
        self.gate_tau = nn.Parameter(torch.tensor(cfg.gate_tau))

    def compute_surprise(self, peri_out: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.cfg.v1_mode:
            # v1 raw unnormalized latent MSE + entropy (vulnerable to collapse!)
            return 0.5 * peri_out["mse_v1"] + 0.5 * peri_out["ent_norm"]
        p_null = self.memory.query_ltm_novelty(peri_out["u_ood"])
        return (
            self.cfg.alpha_cos * peri_out["cos_err"]
            + self.cfg.beta_ent * peri_out["ent_norm"]
            + self.cfg.gamma_mem * p_null
        )

    def forward_sparse(self, x: torch.Tensor, tau_override: Optional[float] = None) -> Dict[str, torch.Tensor]:
        """
        True Conditional Compute Inference (State 1 vs State 2):
          - Computes Periphery on all B samples.
          - Samples with H(x) < tau stay in State 1 (0 Cortex FLOPs!).
          - Only active samples (H(x) >= tau) are compacted into a dense sub-batch
            and executed through DeepCortex + Hopfield Memory!
        """
        peri = self.periphery(x)
        H = self.compute_surprise(peri)
        tau = tau_override if tau_override is not None else float(self.gate_tau.item())
        active_mask = H >= tau  # (B,) bool
        active_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)

        logits = peri["logits"].clone()
        n_active = int(active_idx.numel())
        if n_active > 0:
            x_act = x.index_select(0, active_idx)
            core = self.cortex(x_act, self.memory, use_softmax1=not self.cfg.v1_mode)
            logits.index_copy_(0, active_idx, core["logits"])

        return {
            "logits": logits,
            "peri_logits": peri["logits"],
            "H": H,
            "gate_hard": active_mask.float(),
            "gate_rate": active_mask.float().mean(),
            "n_active": torch.tensor(n_active, device=x.device),
        }

    def forward_soft(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Differentiable forward pass for waking training."""
        peri = self.periphery(x)
        H = self.compute_surprise(peri)
        g = torch.sigmoid(self.gate_w * (H - self.gate_tau))
        core = self.cortex(x, self.memory, use_softmax1=not self.cfg.v1_mode)
        logits = peri["logits"] + g.unsqueeze(-1) * (core["logits"] - peri["logits"])
        return {
            "logits": logits,
            "peri_logits": peri["logits"],
            "core_logits": core["logits"],
            "h_core": core["h_core"],
            "z_peri": peri["z"],
            "H": H,
            "g": g,
            "cos_err": peri["cos_err"],
            "mse_v1": peri["mse_v1"],
        }


# =============================================================================
# Module 3 (Stage 3): Fixed 2D Cortical Grid + TopoLoss vs Unstructured MoE & v1 SOM
# =============================================================================

def compute_topoloss(sheet: torch.Tensor, blur_factor: int = 2) -> torch.Tensor:
    """
    TopoNets (Deb et al., 2025) bounded O(E) topographic smoothness loss:
      sheet: (H, W, P_dim)
      Blur = Upsample(Downsample(sheet))
      TopoLoss = 1 - mean_ij cos(sheet_ij, Blur_ij)  in [0, 2]
    """
    H, W, P = sheet.shape
    # (1, P, H, W)
    c_chw = sheet.permute(2, 0, 1).unsqueeze(0)
    h_dn = max(1, H // blur_factor)
    w_dn = max(1, W // blur_factor)
    down = F.interpolate(c_chw, size=(h_dn, w_dn), mode="area")
    blurred = F.interpolate(down, size=(H, W), mode="bilinear", align_corners=False)
    blurred_hw = blurred.squeeze(0).permute(1, 2, 0)  # (H, W, P)
    cos = F.cosine_similarity(sheet.reshape(-1, P), blurred_hw.reshape(-1, P), dim=-1)
    return 1.0 - cos.mean()


def compute_v1_topology_loss(
    coords: torch.Tensor, coact: torch.Tensor, eps: float = 1e-2
) -> torch.Tensor:
    """
    Exact NCPN v1 Spec L_topology:
      sum_{i,j} A_{ij} ||p_i - p_j||^2 + sum_{i != j} 1 / (||p_i - p_j||^2 + eps)
    Included explicitly to test coordinate blow-up in Stage 3!
    """
    diff = coords.unsqueeze(1) - coords.unsqueeze(0)  # (N, N, 2)
    dist_sq = (diff ** 2).sum(dim=-1)  # (N, N)
    attract = (coact * dist_sq).sum()
    eye_mask = ~torch.eye(coords.shape[0], dtype=torch.bool, device=coords.device)
    repulse = (1.0 / (dist_sq[eye_mask] + eps)).sum()
    return attract + repulse


class TopographicExpertCortex(nn.Module):
    """
    4x4 = 16-Expert Cortex supporting:
      - mode="topo_patch": Fixed 2D grid + TopoLoss + 2D Gaussian focal patch routing (contiguous 2x2 patch = 4 experts)
      - mode="moe_topk"  : Unstructured Top-4 MoE routing (same exact 4/16 expert FLOPs!)
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        n_classes: int,
        grid_h: int = 4,
        grid_w: int = 4,
        mode: str = "topo_patch",
    ):
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.n_experts = grid_h * grid_w
        self.mode = mode
        self.d_in = d_in
        self.d_hidden = d_hidden

        self.stem = nn.Sequential(nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.GELU())
        # Vectorized expert bank: W1 (E, d_hidden, d_hidden), W2 (E, d_hidden, d_hidden)
        self.W1 = nn.Parameter(torch.randn(self.n_experts, d_hidden, d_hidden) * (1.0 / math.sqrt(d_hidden)))
        self.W2 = nn.Parameter(torch.randn(self.n_experts, d_hidden, d_hidden) * (1.0 / math.sqrt(d_hidden)))

        # Router
        if mode == "topo_patch":
            # Predict 2D focus coordinate (mu_x, mu_y) in [-1, 1]^2 and log_sigma
            self.router = nn.Linear(d_hidden, 3)
            ys = torch.linspace(-1.0, 1.0, grid_h)
            xs = torch.linspace(-1.0, 1.0, grid_w)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self.register_buffer("grid_xy", torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1))  # (E, 2)
        else:
            self.router = nn.Linear(d_hidden, self.n_experts)

        self.head = nn.Linear(d_hidden, n_classes)

    def cortical_sheet(self) -> torch.Tensor:
        """Reshape expert weights to (H, W, P_dim) for TopoLoss."""
        flat = torch.cat([self.W1.reshape(self.n_experts, -1), self.W2.reshape(self.n_experts, -1)], dim=-1)
        return flat.view(self.grid_h, self.grid_w, -1)

    def topoloss(self) -> torch.Tensor:
        return compute_topoloss(self.cortical_sheet(), blur_factor=2)

    def forward(self, x: torch.Tensor, top_k: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)  # (B, D)
        B, D = h.shape

        if self.mode == "topo_patch":
            r = self.router(h)
            mu = torch.tanh(r[:, :2])  # (B, 2) in [-1, 1]^2
            sigma = F.softplus(r[:, 2:3]) + 0.35  # bounded positive width
            dist_sq = ((self.grid_xy.unsqueeze(0) - mu.unsqueeze(1)) ** 2).sum(dim=-1)  # (B, E)
            scores = -dist_sq / (2.0 * sigma * sigma)
        else:
            scores = self.router(h)  # (B, E)

        # Select Top-k (k=4) experts (for topo_patch these are always the 4 spatially nearest experts!)
        top_vals, top_idx = torch.topk(scores, k=top_k, dim=-1)  # (B, k)
        weights = F.softmax(top_vals, dim=-1)  # (B, k)

        # Gather selected expert weights and compute output
        # (B, k, D, D)
        w1_sel = self.W1[top_idx]
        w2_sel = self.W2[top_idx]
        # h: (B, 1, 1, D) @ w1_sel: (B, k, D, D) -> (B, k, 1, D)
        h_mid = F.gelu(torch.matmul(h.unsqueeze(1).unsqueeze(2), w1_sel).squeeze(2))  # (B, k, D)
        h_exp = torch.matmul(h_mid.unsqueeze(2), w2_sel).squeeze(2)  # (B, k, D)
        h_out = h + (weights.unsqueeze(-1) * h_exp).sum(dim=1)
        return self.head(h_out), top_idx
