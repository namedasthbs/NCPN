"""
Hard Token, Latency, Dollar TCO & Statistical Rigor Accounting for NCPN v2.5
==========================================================================
Tracks exact per-request token counts (gate prefill, student prompt/completion,
teacher prompt/completion), verifier latency, live serving latency, and computes:
  - Total Cost of Ownership (TCO) across 3 published pricing tiers:
      1. Flash tier   ($0.30 / $2.50 per 1M input/output tokens)
      2. Pro/Neon tier ($1.25 / $10.00 per 1M input/output tokens)
      3. Frontier tier ($2.50 / $15.00 per 1M input/output tokens)
    plus local 0.5B student serving & LoRA compilation amortization.
  - Break-even request volume N* where NCPN TCO < Teacher-Always TCO.
  - Wilson 95% confidence intervals for binomial accuracy.
  - Paired McNemar exact / continuity-corrected p-values.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


PRICING_TIERS: Dict[str, Dict[str, float]] = {
    "flash_tier": {
        "label": "Flash ($0.30 / $2.50 per 1M)",
        "teacher_in_per_1m": 0.30,
        "teacher_out_per_1m": 2.50,
    },
    "pro_neon_tier": {
        "label": "Pro/Neon ($1.25 / $10.00 per 1M)",
        "teacher_in_per_1m": 1.25,
        "teacher_out_per_1m": 10.00,
    },
    "frontier_tier": {
        "label": "Frontier ($2.50 / $15.00 per 1M)",
        "teacher_in_per_1m": 2.50,
        "teacher_out_per_1m": 15.00,
    },
}

# Local 0.5B student GPU amortization (~$0.40/hr on consumer/edge GPU -> ~$0.000111/sec)
LOCAL_GPU_USD_PER_SEC = 0.40 / 3600.0


@dataclass
class RequestCostRecord:
    task_id: str
    domain: str
    route: str  # "fast_student", "pre_escalate_teacher", "post_escalate_teacher", "teacher_always"
    gate_prefill_tokens: int = 0
    student_prompt_tokens: int = 0
    student_completion_tokens: int = 0
    teacher_prompt_tokens: int = 0
    teacher_completion_tokens: int = 0
    verifier_ms: float = 0.0
    student_ms: float = 0.0
    teacher_ms: float = 0.0
    correct: bool = False

    @property
    def total_ms(self) -> float:
        return self.verifier_ms + self.student_ms + self.teacher_ms


@dataclass
class CostLedger:
    name: str
    compile_wall_s: float = 0.0
    compile_teacher_prompt_tokens: int = 0
    compile_teacher_completion_tokens: int = 0
    records: List[RequestCostRecord] = field(default_factory=list)

    def add(self, rec: RequestCostRecord) -> None:
        self.records.append(rec)

    def summary(self) -> Dict[str, Any]:
        n = len(self.records)
        if n == 0:
            return {"name": self.name, "n": 0}

        n_correct = sum(1 for r in self.records if r.correct)
        n_fast = sum(1 for r in self.records if r.route == "fast_student")
        n_pre = sum(1 for r in self.records if r.route == "pre_escalate_teacher")
        n_post = sum(1 for r in self.records if r.route == "post_escalate_teacher")
        n_teacher = n - n_fast

        gate_toks = sum(r.gate_prefill_tokens for r in self.records)
        stu_in = sum(r.student_prompt_tokens for r in self.records)
        stu_out = sum(r.student_completion_tokens for r in self.records)
        tea_in = sum(r.teacher_prompt_tokens for r in self.records)
        tea_out = sum(r.teacher_completion_tokens for r in self.records)

        latencies = sorted(r.total_ms for r in self.records)
        p50_ms = latencies[int(0.50 * (n - 1))]
        p95_ms = latencies[int(0.95 * (n - 1))]
        mean_ms = sum(latencies) / n

        acc, ci_lo, ci_hi = wilson_ci(n_correct, n)

        tiers_out: Dict[str, Any] = {}
        for tier_key, cfg in PRICING_TIERS.items():
            in_rate = cfg["teacher_in_per_1m"] / 1_000_000.0
            out_rate = cfg["teacher_out_per_1m"] / 1_000_000.0

            serving_teacher_usd = tea_in * in_rate + tea_out * out_rate
            serving_local_usd = (sum(r.student_ms + r.verifier_ms for r in self.records) / 1000.0) * LOCAL_GPU_USD_PER_SEC
            serving_usd_per_1k = ((serving_teacher_usd + serving_local_usd) / n) * 1000.0

            compile_teacher_usd = (
                self.compile_teacher_prompt_tokens * in_rate
                + self.compile_teacher_completion_tokens * out_rate
            )
            compile_gpu_usd = self.compile_wall_s * LOCAL_GPU_USD_PER_SEC
            compile_total_usd = compile_teacher_usd + compile_gpu_usd

            tiers_out[tier_key] = {
                "label": cfg["label"],
                "serving_usd_per_1k_req": round(serving_usd_per_1k, 4),
                "compile_total_usd": round(compile_total_usd, 4),
                "compile_teacher_usd": round(compile_teacher_usd, 4),
                "compile_gpu_usd": round(compile_gpu_usd, 4),
            }

        return {
            "name": self.name,
            "n": n,
            "accuracy_pct": round(100.0 * acc, 2),
            "wilson_95_ci_pct": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
            "fast_student_pct": round(100.0 * n_fast / n, 2),
            "pre_escalate_pct": round(100.0 * n_pre / n, 2),
            "post_escalate_pct": round(100.0 * n_post / n, 2),
            "teacher_call_pct": round(100.0 * n_teacher / n, 2),
            "tokens_per_req": {
                "gate_prefill": round(gate_toks / n, 1),
                "student_prompt": round(stu_in / n, 1),
                "student_completion": round(stu_out / n, 1),
                "teacher_prompt": round(tea_in / n, 1),
                "teacher_completion": round(tea_out / n, 1),
                "total_teacher": round((tea_in + tea_out) / n, 1),
            },
            "latency_ms": {
                "mean": round(mean_ms, 2),
                "p50": round(p50_ms, 2),
                "p95": round(p95_ms, 2),
            },
            "compile_wall_s": round(self.compile_wall_s, 2),
            "pricing_tiers": tiers_out,
        }


def compute_breakeven_n(ncpn_summary: Dict[str, Any], teacher_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Computes break-even request volume N* where NCPN TCO < Teacher-Always TCO."""
    out: Dict[str, Any] = {}
    for tier_key in PRICING_TIERS:
        n_tier = ncpn_summary["pricing_tiers"][tier_key]
        t_tier = teacher_summary["pricing_tiers"][tier_key]
        savings_per_req = (t_tier["serving_usd_per_1k_req"] - n_tier["serving_usd_per_1k_req"]) / 1000.0
        compile_cost = n_tier["compile_total_usd"]
        if savings_per_req > 1e-9:
            n_star = math.ceil(compile_cost / savings_per_req)
            cost_reduction_pct = round(
                100.0 * (1.0 - n_tier["serving_usd_per_1k_req"] / max(1e-9, t_tier["serving_usd_per_1k_req"])),
                2,
            )
        else:
            n_star = None
            cost_reduction_pct = 0.0
        out[tier_key] = {
            "label": PRICING_TIERS[tier_key]["label"],
            "ncpn_usd_per_1k": n_tier["serving_usd_per_1k_req"],
            "teacher_usd_per_1k": t_tier["serving_usd_per_1k_req"],
            "serving_cost_reduction_pct": cost_reduction_pct,
            "compile_usd": compile_cost,
            "breakeven_requests_N_star": n_star,
        }
    return out


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """Returns (point_estimate, lower_95, upper_95) using Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def mcnemar_test(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> Dict[str, Any]:
    """
    Paired McNemar test comparing System A vs System B on identical tasks.
    Returns discordant counts (b = A right & B wrong, c = A wrong & B right),
    exact two-sided binomial p-value (for b+c <= 25) and continuity-corrected chi2 p-value.
    """
    assert len(correct_a) == len(correct_b), "Paired lists must have equal length"
    b = sum(1 for a, x in zip(correct_a, correct_b) if a and not x)
    c = sum(1 for a, x in zip(correct_a, correct_b) if (not a) and x)
    n_disc = b + c
    if n_disc == 0:
        return {"b_a_only": 0, "c_b_only": 0, "p_value": 1.0, "method": "identical"}

    # Exact two-sided binomial p-value: 2 * sum_{i=0}^{min(b,c)} C(n, i) * 0.5^n
    k = min(b, c)
    if n_disc <= 60:
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
        p_val = min(1.0, 2.0 * tail)
        return {"b_a_only": b, "c_b_only": c, "p_value": round(p_val, 6), "method": "exact_binomial"}

    chi2 = ((abs(b - c) - 1.0) ** 2) / n_disc
    p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return {"b_a_only": b, "c_b_only": c, "p_value": round(p_val, 6), "method": "chi2_cc"}
