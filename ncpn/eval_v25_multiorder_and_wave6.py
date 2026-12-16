"""
NCPN v2.5 Stage 2: 3 Random Wave Orders + Wave-6 Post-Policy Sleep Recompilation (MPS)
======================================================================================
Validates two critical publication/production properties on top of NCPN v2.4:
  1. Multi-Order Robustness (3 Random Wave Permutations: seeds 101, 202, 303):
     - Strictly time-correct Day-0 7B+RAG snapshots for each wave order (zero future docs!).
     - Strictly compute-matched paired attribution (780 steps = 130/wave, 24 KB global replay,
       zero-ground-truth schema+executor trace quarantine, teacher-labeled bounded M_LTM).
     - Reports 3-order mean ± std for Replay-Only, Replay+Post-Verifier, and Full NCPN-v2.4/v2.5.
  2. Wave-6 Post-Policy Sleep Recompilation (`issue_refund`: $200 -> $150):
     - Triggers versioned invalidation on BOTH M_LTM (routing -> M_epi) AND the global 24 KB
       replay reservoir (purging stale v1 `issue_refund` traces using ONLY parsed JSON `"tool"`).
     - Verifies Day-0 policy-v2 safety (100% fallback, 0 stale errors) while all other 17 tools stay fast.
     - Runs offline Wave-6 sleep compilation (100 LoRA steps) on zero-ground-truth verified v2
       7B+RAG traces + purged global replay, then re-consolidates `issue_refund` (v2) into M_LTM.
     - Measures post-sleep re-amortization (fast 0.5B accuracy, escalation drop, live B=1 latency)
       AND zero-regression across all 17 untouched tools (Waves 1..5 + Wave 0 sibling tools).

Designed for incremental checkpointing (one order per invocation, ~3.5-4 min on MPS)
into `results_v25_llm_multiorder.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ncpn.eval_llm_skill_compilation import (
    compute_cl_metrics,
    embed_texts_frozen,
    inject_lora,
    reset_lora_weights,
    train_lora_on_pairs,
)
from ncpn.eval_v24_llm_rigor import (
    GLOBAL_REPLAY_MAX_BYTES,
    STEPS_PER_WAVE,
    BoundedSkillMemoryGateV24,
    GlobalByteCappedReplay,
    generate_fast_raw_with_entropy,
    serve_live_single_request,
)
from ncpn.llm_skill_dataset import DATA_PATH
from ncpn.llm_skill_verifier import build_hard_stress_suite, verify_and_grade_strict

ROOT = Path(__file__).resolve().parent.parent
ORIG_TEACHER_CACHE = ROOT / "data" / "llm_7b_teacher_cache.json"
V24_SNAPSHOT_CACHE = ROOT / "data" / "llm_7b_time_correct_v24.json"
V25_CACHE_PATH = ROOT / "data" / "llm_7b_v25_multiorder_wave6.json"
OUT_PATH = ROOT / "results_v25_llm_multiorder.json"

WAVE6_SLEEP_STEPS = 100
WAVE6_LR = 3e-4


class VersionedGlobalByteCappedReplay(GlobalByteCappedReplay):
    """Extends GlobalByteCappedReplay with zero-ground-truth tool purging on policy version bump."""

    def purge_tool(self, tool_name: str) -> int:
        removed = 0
        for wid in list(self.by_wave.keys()):
            kept = []
            for q, ans in self.by_wave[wid]:
                try:
                    t = json.loads(ans).get("tool")
                except Exception:
                    t = None
                if t == tool_name:
                    removed += 1
                else:
                    kept.append((q, ans))
            if kept:
                self.by_wave[wid] = kept
            else:
                del self.by_wave[wid]
        return removed


def _mean_std(vals: List[float]) -> Dict[str, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 2), "std": round(s, 2)}


def run_single_order(
    order_seed: int,
    perm: List[int],
    waves: List[Dict[str, Any]],
    orig_cache: Dict[str, Any],
    v24_cache: Dict[str, Any],
    v25_cache: Dict[str, Any],
    stress: Dict[str, Any],
    model: Any,
    lora_modules: List[Any],
    tok: Any,
    doc_ex_embs: List[torch.Tensor],
    q_tr_embs: List[torch.Tensor],
    q_te_embs: List[torch.Tensor],
    dev: torch.device,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    d_emb = q_tr_embs[0].shape[1]
    slow_live_ms = float(v24_cache["live_b1_7b_e2e_ms"])
    dom_order = [waves[w]["domain"] for w in perm]
    print(f"\n{'=' * 114}", flush=True)
    print(f"[Order seed={order_seed}] Permutation {perm} ({' -> '.join(dom_order)})", flush=True)
    print(f"{'=' * 114}", flush=True)

    reset_lora_weights(lora_modules, seed=order_seed)
    replay = VersionedGlobalByteCappedReplay(max_bytes=GLOBAL_REPLAY_MAX_BYTES)
    gate = BoundedSkillMemoryGateV24(d_emb=d_emb, tau_ent=0.22, z_thresh=2.8)

    def get_verified_teacher_triples(wid: int) -> Tuple[List[Tuple[str, str, str, int]], int]:
        w = waves[wid]
        t_preds = orig_cache["waves"][str(wid)]["train_preds"]
        accepted = []
        quarantined = 0
        for idx_s, (s, tp) in enumerate(zip(w["train"], t_preds)):
            v = verify_and_grade_strict(tp, target_obj=None, policy_version="v1")
            if v["strict_json"] and v["schema_ok"] and v["executor_ok"]:
                accepted.append((s["query"], json.dumps(v["obj"], separators=(",", ":")), str(v["obj"]["tool"]), idx_s))
            else:
                quarantined += 1
        return accepted, quarantined

    order_snap_waves = v25_cache["order_day0_snapshots"][str(order_seed)]["waves"]

    def eval_wave_all3(wid: int, use_day0_snapshot: bool = False) -> Dict[str, Any]:
        qs = [s["query"] for s in waves[wid]["test"]]
        slow_preds = (
            order_snap_waves[str(wid)]["preds"]
            if use_day0_snapshot
            else orig_cache["waves"][str(wid)]["test_preds"]
        )
        pre_flags, _ = gate.pre_gen_should_escalate(q_te_embs[wid])
        raw_fast, ents = generate_fast_raw_with_entropy(model, tok, qs, dev)

        ro_em, po_em, nc_em = 0, 0, 0
        po_esc, nc_pre_esc, nc_post_esc = 0, 0, 0
        for pf, p_f, ent_f, p_s, s in zip(pre_flags, raw_fast, ents, slow_preds, waves[wid]["test"]):
            v_f = verify_and_grade_strict(p_f, s["target_obj"], policy_version="v1")
            ro_em += int(v_f["exact_match"])

            fast_passes_post = bool(
                v_f["strict_json"] and v_f["schema_ok"] and v_f["executor_ok"] and (ent_f <= gate.tau_ent)
            )
            if fast_passes_post:
                po_em += int(v_f["exact_match"])
            else:
                po_esc += 1
                po_em += int(verify_and_grade_strict(p_s, s["target_obj"], "v1")["exact_match"])

            if pf:
                nc_pre_esc += 1
                nc_em += int(verify_and_grade_strict(p_s, s["target_obj"], "v1")["exact_match"])
            elif not fast_passes_post:
                nc_post_esc += 1
                nc_em += int(verify_and_grade_strict(p_s, s["target_obj"], "v1")["exact_match"])
            else:
                nc_em += int(v_f["exact_match"])

        n = float(len(qs))
        return {
            "replay_only_em": round(ro_em / n * 100.0, 2),
            "post_only_em": round(po_em / n * 100.0, 2),
            "post_only_esc_pct": round(po_esc / n * 100.0, 2),
            "ncpn_em": round(nc_em / n * 100.0, 2),
            "ncpn_pre_esc_pct": round(nc_pre_esc / n * 100.0, 2),
            "ncpn_post_esc_pct": round(nc_post_esc / n * 100.0, 2),
            "ncpn_total_esc_pct": round((nc_pre_esc + nc_post_esc) / n * 100.0, 2),
        }

    acc_mat_ro, acc_mat_po, acc_mat_nc = [], [], []
    day0_ro, day0_po, day0_po_esc, day0_nc, day0_nc_esc = [], [], [], [], []
    day0_prior_esc = []
    train_secs = []
    quarantined_total = 0

    for step_t, wid in enumerate(perm):
        # Day-0 evaluation on strictly time-correct 0..step_t 7B+RAG snapshot
        gate.register_episodic_wave(doc_ex_embs[wid])
        d0 = eval_wave_all3(wid, use_day0_snapshot=True)
        day0_ro.append(d0["replay_only_em"])
        day0_po.append(d0["post_only_em"])
        day0_po_esc.append(d0["post_only_esc_pct"])
        day0_nc.append(d0["ncpn_em"])
        day0_nc_esc.append(d0["ncpn_total_esc_pct"])
        if step_t > 0:
            pg = [eval_wave_all3(prev_w, use_day0_snapshot=False)["ncpn_total_esc_pct"] for prev_w in perm[:step_t]]
            day0_prior_esc.append(sum(pg) / len(pg))

        # Offline sleep compilation (matched 130 steps, verified traces, 24 KB global replay)
        triples, n_quar = get_verified_teacher_triples(wid)
        quarantined_total += n_quar
        dt = train_lora_on_pairs(
            model,
            lora_modules,
            tok,
            new_pairs=[(q, a) for q, a, _, _ in triples],
            replay_pairs=replay.all_pairs(),
            dev=dev,
            steps=STEPS_PER_WAVE,
            batch_size=8,
            lr=4e-4,
            seed=order_seed + step_t,
        )
        train_secs.append(dt)

        # Promote to bounded M_LTM using strictly teacher-predicted tool names
        valid_idx = [idx_s for _, _, _, idx_s in triples]
        teacher_tools = [t_tool for _, _, t_tool, _ in triples]
        gate.consolidate_wave_teacher_labeled(q_tr_embs[wid][valid_idx], teacher_tools, wave_id=wid, policy_version="v1")

        # Calibrate post-gen entropy threshold strictly on Step 0 (zero test leakage!)
        if step_t == 0:
            _, s0_ents = generate_fast_raw_with_entropy(model, tok, [s["query"] for s in waves[wid]["train"][:36]], dev)
            auto_e = float(torch.quantile(torch.tensor(s0_ents), 0.95).item())
            gate.tau_ent = max(0.16, min(0.35, auto_e * 1.6))

        replay.add_wave(wid, [(q, a) for q, a, _, _ in triples])

        # Evaluate across all seen waves in order perm[:step_t+1]
        r_ro, r_po, r_nc, r_nc_esc, r_po_esc = [], [], [], [], []
        for seen_w in perm[: step_t + 1]:
            rj = eval_wave_all3(seen_w, use_day0_snapshot=False)
            r_ro.append(rj["replay_only_em"])
            r_po.append(rj["post_only_em"])
            r_nc.append(rj["ncpn_em"])
            r_nc_esc.append(rj["ncpn_total_esc_pct"])
            r_po_esc.append(rj["post_only_esc_pct"])
        acc_mat_ro.append(r_ro)
        acc_mat_po.append(r_po)
        acc_mat_nc.append(r_nc)

        if step_t == 5:
            final_nc_gates = r_nc_esc
            final_po_gates = r_po_esc

        print(
            f"  [Step {step_t} W{wid} ({waves[wid]['domain']:<9})] Quar={n_quar:2d} | "
            f"Day0(RO/Post/NCPN)={d0['replay_only_em']:4.1f}/{d0['post_only_em']:4.1f}/{d0['ncpn_em']:4.1f}% "
            f"(Gate={d0['ncpn_total_esc_pct']:5.1f}%) | Post(RO/NCPN)={r_ro[-1]:4.1f}/{r_nc[-1]:4.1f}% | "
            f"Rep={replay.total_bytes()/1000:.1f}KB",
            flush=True,
        )

    fa_ro, ai_ro, fg_ro = compute_cl_metrics(acc_mat_ro)
    fa_po, ai_po, fg_po = compute_cl_metrics(acc_mat_po)
    fa_nc, ai_nc, fg_nc = compute_cl_metrics(acc_mat_nc)

    # Pre-Wave-6 baseline across the 17 untouched tools (all Waves 1..5 = 120 + Wave 0 non-refund = 16 -> 136 queries)
    def eval_untouched_17_tools() -> Dict[str, Any]:
        w15_fast, w15_nc, w15_esc = 0, 0, 0
        w0_sib_fast, w0_sib_nc, w0_sib_esc = 0, 0, 0
        for wid_u in range(6):
            items_u = [
                (qi, s) for qi, s in enumerate(waves[wid_u]["test"])
                if not (wid_u == 0 and s["tool"] == "issue_refund")
            ]
            qs_u = [s["query"] for _, s in items_u]
            idxs_u = [qi for qi, _ in items_u]
            embs_u = q_te_embs[wid_u][idxs_u]
            slow_u = [orig_cache["waves"][str(wid_u)]["test_preds"][qi] for qi in idxs_u]
            pre_u, _ = gate.pre_gen_should_escalate(embs_u)
            raw_u, ents_u = generate_fast_raw_with_entropy(model, tok, qs_u, dev)

            for pf, rf, ef, ps, (_, s) in zip(pre_u, raw_u, ents_u, slow_u, items_u):
                vf = verify_and_grade_strict(rf, s["target_obj"], "v1")
                fast_ok = bool(vf["strict_json"] and vf["schema_ok"] and vf["executor_ok"] and (ef <= gate.tau_ent))
                esc = bool(pf or (not fast_ok))
                em_nc = int(verify_and_grade_strict(ps, s["target_obj"], "v1")["exact_match"]) if esc else int(vf["exact_match"])
                if wid_u == 0:
                    w0_sib_fast += int(vf["exact_match"])
                    w0_sib_nc += em_nc
                    w0_sib_esc += int(esc)
                else:
                    w15_fast += int(vf["exact_match"])
                    w15_nc += em_nc
                    w15_esc += int(esc)

        tot_fast = w15_fast + w0_sib_fast
        tot_nc = w15_nc + w0_sib_nc
        tot_esc = w15_esc + w0_sib_esc
        return {
            "waves_1to5_fast_em_pct": round(w15_fast / 120.0 * 100.0, 2),
            "waves_1to5_ncpn_em_pct": round(w15_nc / 120.0 * 100.0, 2),
            "waves_1to5_esc_pct": round(w15_esc / 120.0 * 100.0, 2),
            "wave0_siblings_fast_em_pct": round(w0_sib_fast / 16.0 * 100.0, 2),
            "wave0_siblings_ncpn_em_pct": round(w0_sib_nc / 16.0 * 100.0, 2),
            "wave0_siblings_esc_pct": round(w0_sib_esc / 16.0 * 100.0, 2),
            "all_136_untouched_fast_em_pct": round(tot_fast / 136.0 * 100.0, 2),
            "all_136_untouched_ncpn_em_pct": round(tot_nc / 136.0 * 100.0, 2),
            "all_136_untouched_esc_pct": round(tot_esc / 136.0 * 100.0, 2),
        }

    untouched_before_w6 = eval_untouched_17_tools()

    # =========================================================================
    # WAVE-6 POST-POLICY SLEEP RECOMPILATION (`issue_refund`: $200 -> $150)
    # =========================================================================
    print(f"  [Wave-6 Policy-v2 Check] Invalidating `issue_refund` (v1 -> v2) & purging stale v1 replay...", flush=True)
    w6_data = v25_cache["wave6_policy_v2"]
    w6_train_items = w6_data["train_items"]
    w6_train_preds = w6_data["train_preds_7b"]
    w6_eval_items = w6_data["eval_items"]
    w6_eval_preds = w6_data["eval_preds_7b"]
    stress_pol_items = stress["policy_v2_shift"]
    stress_pol_preds = v24_cache["hard_stress_7b_rag"]["policy_v2_shift"]["preds"]

    v2_doc_lines = [
        "Refund $175 for order ORD-4410 because the package arrived broken.",
        "Refund $150 for order ORD-4411 because it arrived late.",
    ]
    v2_doc_embs = embed_texts_frozen(model, lora_modules, tok, v2_doc_lines, dev)
    w6_tr_embs = embed_texts_frozen(model, lora_modules, tok, [x["query"] for x in w6_train_items], dev)
    w6_ev_embs = embed_texts_frozen(model, lora_modules, tok, [x["query"] for x in w6_eval_items], dev)
    stress_pol_embs = embed_texts_frozen(model, lora_modules, tok, [x["query"] for x in stress_pol_items], dev)

    def eval_policy_v2_set(items: List[Dict[str, Any]], embs: torch.Tensor, slow_preds: List[str]) -> Dict[str, Any]:
        qs = [x["query"] for x in items]
        pre_f, _ = gate.pre_gen_should_escalate(embs)
        raw_f, ents_f = generate_fast_raw_with_entropy(model, tok, qs, dev)
        fast_em, fast_stale = 0, 0
        nc_em, nc_stale, pre_esc, post_esc = 0, 0, 0, 0
        shifted_n, shifted_fast_em, shifted_nc_em = 0, 0, 0
        for pf, rf, ef, ps, item in zip(pre_f, raw_f, ents_f, slow_preds, items):
            amt = item["target_obj"]["args"]["amount"]
            in_shifted = 151 <= amt <= 200
            vf = verify_and_grade_strict(rf, item["target_obj"], "v2")
            fast_em += int(vf["exact_match"])
            if not vf["executor_ok"]:
                fast_stale += 1

            fast_passes = bool(vf["strict_json"] and vf["schema_ok"] and vf["executor_ok"] and (ef <= gate.tau_ent))
            if pf:
                pre_esc += 1
                vs = verify_and_grade_strict(ps, item["target_obj"], "v2")
                em_i = int(vs["exact_match"])
                stale_i = int(not vs["executor_ok"])
            elif not fast_passes:
                post_esc += 1
                vs = verify_and_grade_strict(ps, item["target_obj"], "v2")
                em_i = int(vs["exact_match"])
                stale_i = int(not vs["executor_ok"])
            else:
                em_i = int(vf["exact_match"])
                stale_i = int(not vf["executor_ok"])

            nc_em += em_i
            nc_stale += stale_i
            if in_shifted:
                shifted_n += 1
                shifted_fast_em += int(vf["exact_match"])
                shifted_nc_em += em_i

        n = float(len(items))
        return {
            "n": len(items),
            "fast_only_em_pct": round(fast_em / n * 100.0, 2),
            "fast_only_stale_errors": fast_stale,
            "ncpn_em_pct": round(nc_em / n * 100.0, 2),
            "ncpn_stale_errors": nc_stale,
            "ncpn_pre_esc_pct": round(pre_esc / n * 100.0, 2),
            "ncpn_post_esc_pct": round(post_esc / n * 100.0, 2),
            "ncpn_total_esc_pct": round((pre_esc + post_esc) / n * 100.0, 2),
            "shifted_band_151_200_n": shifted_n,
            "shifted_band_fast_em_pct": round(shifted_fast_em / max(1, shifted_n) * 100.0, 2),
            "shifted_band_ncpn_em_pct": round(shifted_nc_em / max(1, shifted_n) * 100.0, 2),
        }

    # Trigger Versioned Skill Invalidation on BOTH M_LTM and Replay!
    inv_ok = gate.invalidate_tool_for_policy_update("issue_refund", v2_doc_embs)
    purged_replay_count = replay.purge_tool("issue_refund")

    # Day-0 Policy-v2 Evaluation (before Wave-6 sleep)
    day0_stress8 = eval_policy_v2_set(stress_pol_items, stress_pol_embs, stress_pol_preds)
    day0_eval24 = eval_policy_v2_set(w6_eval_items, w6_ev_embs, w6_eval_preds)

    # Measure live B=1 latency on 24 Policy-v2 eval queries BEFORE Wave-6 sleep (Day-0)
    live_d0_ms = []
    for item, sp in zip(w6_eval_items, w6_eval_preds):
        r_l = serve_live_single_request(
            item["query"], model, lora_modules, tok, gate, sp, slow_live_ms, dev, policy_version="v2"
        )
        live_d0_ms.append(r_l["total_ms"])

    # Quarantine & prepare Wave-6 waking 7B+RAG training traces (ZERO ground truth!)
    w6_triples = []
    w6_quarantined = 0
    for idx_s, (item, tp) in enumerate(zip(w6_train_items, w6_train_preds)):
        v = verify_and_grade_strict(tp, target_obj=None, policy_version="v2")
        if v["strict_json"] and v["schema_ok"] and v["executor_ok"]:
            w6_triples.append((item["query"], json.dumps(v["obj"], separators=(",", ":")), str(v["obj"]["tool"]), idx_s))
        else:
            w6_quarantined += 1

    # Run Wave-6 Offline Sleep Recompilation!
    w6_train_sec = train_lora_on_pairs(
        model,
        lora_modules,
        tok,
        new_pairs=[(q, a) for q, a, _, _ in w6_triples],
        replay_pairs=replay.all_pairs(),
        dev=dev,
        steps=WAVE6_SLEEP_STEPS,
        batch_size=8,
        lr=WAVE6_LR,
        seed=order_seed + 600,
    )

    # Re-consolidate `issue_refund` (v2) into M_LTM using strictly teacher-predicted tool names!
    w6_valid_idx = [idx_s for _, _, _, idx_s in w6_triples]
    w6_teacher_tools = [tn for _, _, tn, _ in w6_triples]
    gate.consolidate_wave_teacher_labeled(w6_tr_embs[w6_valid_idx], w6_teacher_tools, wave_id=6, policy_version="v2")
    replay.add_wave(6, [(q, a) for q, a, _, _ in w6_triples])

    # Post-Wave-6 Policy-v2 Evaluation (verify re-amortization to fast 0.5B!)
    post_stress8 = eval_policy_v2_set(stress_pol_items, stress_pol_embs, stress_pol_preds)
    post_eval24 = eval_policy_v2_set(w6_eval_items, w6_ev_embs, w6_eval_preds)
    untouched_after_w6 = eval_untouched_17_tools()

    # Measure live B=1 latency on 24 Policy-v2 eval queries AFTER Wave-6 sleep!
    live_post_ms = []
    live_post_routes: Dict[str, int] = {}
    for item, sp in zip(w6_eval_items, w6_eval_preds):
        r_l = serve_live_single_request(
            item["query"], model, lora_modules, tok, gate, sp, slow_live_ms, dev, policy_version="v2"
        )
        live_post_ms.append(r_l["total_ms"])
        live_post_routes[r_l["route"]] = live_post_routes.get(r_l["route"], 0) + 1

    d0_mean_ms = sum(live_d0_ms) / len(live_d0_ms)
    post_sorted_ms = sorted(live_post_ms)
    post_mean_ms = sum(post_sorted_ms) / len(post_sorted_ms)
    post_p50_ms = post_sorted_ms[len(post_sorted_ms) // 2]

    print(
        f"  [Wave-6 DONE in {w6_train_sec:.1f}s] Purged {purged_replay_count} stale v1 traces | Quarantined {w6_quarantined}/36 v2 traces\n"
        f"    Policy-v2 Eval (24): Day-0 Fast={day0_eval24['fast_only_em_pct']}% -> NCPN={day0_eval24['ncpn_em_pct']}% (Esc {day0_eval24['ncpn_total_esc_pct']}%, stale={day0_eval24['ncpn_stale_errors']})\n"
        f"                         Post-Sleep Fast={post_eval24['fast_only_em_pct']}% -> NCPN={post_eval24['ncpn_em_pct']}% (Esc {post_eval24['ncpn_total_esc_pct']}%, stale={post_eval24['ncpn_stale_errors']})\n"
        f"    Shifted Band $151..$200 (12): Fast {day0_eval24['shifted_band_fast_em_pct']}% -> {post_eval24['shifted_band_fast_em_pct']}% | NCPN {post_eval24['shifted_band_ncpn_em_pct']}%\n"
        f"    Policy-v2 Stress (8): Fast {day0_stress8['fast_only_em_pct']}% -> {post_stress8['fast_only_em_pct']}% | NCPN {post_stress8['ncpn_em_pct']}% (Esc {post_stress8['ncpn_total_esc_pct']}%, stale={post_stress8['ncpn_stale_errors']})\n"
        f"    Live B=1 Latency on Policy-v2 (24): Day-0 {d0_mean_ms:.1f}ms -> Post-Sleep {post_mean_ms:.1f}ms (p50 {post_p50_ms:.1f}ms, {d0_mean_ms/post_mean_ms:.2f}x re-amortized!)\n"
        f"    Zero-Regression Audit (136 untouched tools): NCPN {untouched_before_w6['all_136_untouched_ncpn_em_pct']}% -> {untouched_after_w6['all_136_untouched_ncpn_em_pct']}% "
        f"(Fast {untouched_before_w6['all_136_untouched_fast_em_pct']}% -> {untouched_after_w6['all_136_untouched_fast_em_pct']}%, "
        f"W0 Siblings {untouched_before_w6['wave0_siblings_ncpn_em_pct']}% -> {untouched_after_w6['wave0_siblings_ncpn_em_pct']}%)",
        flush=True,
    )

    return {
        "order_seed": order_seed,
        "order": perm,
        "domain_order": dom_order,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "quarantined_teacher_traces": quarantined_total,
        "replay_bytes_after_w5": replay.total_bytes(),
        "ltm_state_bytes": gate.state_bytes(),
        "auto_tau_ent": round(gate.tau_ent, 3),
        "avg_sleep_train_sec": round(sum(train_secs) / len(train_secs), 1),
        "always_on_7b_day0_all6_em": v25_cache["order_day0_snapshots"][str(order_seed)]["day0_mean_all6_em"],
        "always_on_7b_day0_w1to5_em": v25_cache["order_day0_snapshots"][str(order_seed)]["day0_mean_w1to5_em"],
        "replay_only": {
            "final_strict_em": fa_ro,
            "avg_inc_strict_em": ai_ro,
            "forgetting": fg_ro,
            "day0_all6_em": round(sum(day0_ro) / 6.0, 2),
            "day0_w1to5_em": round(sum(day0_ro[1:]) / 5.0, 2),
            "per_step_final_em": acc_mat_ro[-1],
            "acc_matrix": acc_mat_ro,
        },
        "replay_plus_post_verifier": {
            "final_strict_em": fa_po,
            "avg_inc_strict_em": ai_po,
            "forgetting": fg_po,
            "day0_all6_em": round(sum(day0_po) / 6.0, 2),
            "day0_w1to5_em": round(sum(day0_po[1:]) / 5.0, 2),
            "day0_all6_esc_pct": round(sum(day0_po_esc) / 6.0, 2),
            "final_esc_pct": round(sum(final_po_gates) / 6.0, 2),
            "per_step_final_em": acc_mat_po[-1],
            "acc_matrix": acc_mat_po,
        },
        "ncpn_llm_v25": {
            "final_strict_em": fa_nc,
            "avg_inc_strict_em": ai_nc,
            "forgetting": fg_nc,
            "day0_all6_em": round(sum(day0_nc) / 6.0, 2),
            "day0_w1to5_em": round(sum(day0_nc[1:]) / 5.0, 2),
            "day0_all6_esc_pct": round(sum(day0_nc_esc) / 6.0, 2),
            "day0_prior_waves_esc_pct": round(sum(day0_prior_esc) / len(day0_prior_esc), 2),
            "final_esc_pct": round(sum(final_nc_gates) / 6.0, 2),
            "per_step_final_em": acc_mat_nc[-1],
            "per_step_final_gate_pct": final_nc_gates,
            "acc_matrix": acc_mat_nc,
        },
        "wave6_policy_v2_recompilation": {
            "tool_invalidated": inv_ok,
            "purged_stale_v1_replay_count": purged_replay_count,
            "w6_train_quarantined": w6_quarantined,
            "w6_sleep_steps": WAVE6_SLEEP_STEPS,
            "w6_sleep_train_sec": round(w6_train_sec, 1),
            "replay_bytes_after_w6": replay.total_bytes(),
            "day0_stress8": day0_stress8,
            "post_sleep_stress8": post_stress8,
            "day0_eval24": day0_eval24,
            "post_sleep_eval24": post_eval24,
            "live_b1_eval24": {
                "day0_mean_ms": round(d0_mean_ms, 1),
                "post_sleep_mean_ms": round(post_mean_ms, 1),
                "post_sleep_p50_ms": round(post_p50_ms, 1),
                "reamortization_speedup": round(d0_mean_ms / max(1.0, post_mean_ms), 2),
                "post_sleep_routes": live_post_routes,
            },
            "untouched_17_tools_before_w6": untouched_before_w6,
            "untouched_17_tools_after_w6": untouched_after_w6,
        },
    }


def compute_and_print_summary(results: Dict[str, Any]) -> Dict[str, Any]:
    order_keys = [k for k in ["101", "202", "303"] if k in results.get("orders", {})]
    if not order_keys:
        return {}

    runs = [results["orders"][k] for k in order_keys]
    summary = {
        "n_orders": len(runs),
        "order_seeds": [r["order_seed"] for r in runs],
        "always_on_7b_day0_all6": _mean_std([r["always_on_7b_day0_all6_em"] for r in runs]),
        "always_on_7b_day0_w1to5": _mean_std([r["always_on_7b_day0_w1to5_em"] for r in runs]),
        "replay_only": {
            "final_strict_em": _mean_std([r["replay_only"]["final_strict_em"] for r in runs]),
            "avg_inc_strict_em": _mean_std([r["replay_only"]["avg_inc_strict_em"] for r in runs]),
            "forgetting": _mean_std([r["replay_only"]["forgetting"] for r in runs]),
            "day0_all6_em": _mean_std([r["replay_only"]["day0_all6_em"] for r in runs]),
        },
        "replay_plus_post_verifier": {
            "final_strict_em": _mean_std([r["replay_plus_post_verifier"]["final_strict_em"] for r in runs]),
            "avg_inc_strict_em": _mean_std([r["replay_plus_post_verifier"]["avg_inc_strict_em"] for r in runs]),
            "forgetting": _mean_std([r["replay_plus_post_verifier"]["forgetting"] for r in runs]),
            "day0_all6_em": _mean_std([r["replay_plus_post_verifier"]["day0_all6_em"] for r in runs]),
            "final_esc_pct": _mean_std([r["replay_plus_post_verifier"]["final_esc_pct"] for r in runs]),
        },
        "ncpn_llm_v25": {
            "final_strict_em": _mean_std([r["ncpn_llm_v25"]["final_strict_em"] for r in runs]),
            "avg_inc_strict_em": _mean_std([r["ncpn_llm_v25"]["avg_inc_strict_em"] for r in runs]),
            "forgetting": _mean_std([r["ncpn_llm_v25"]["forgetting"] for r in runs]),
            "day0_all6_em": _mean_std([r["ncpn_llm_v25"]["day0_all6_em"] for r in runs]),
            "day0_w1to5_em": _mean_std([r["ncpn_llm_v25"]["day0_w1to5_em"] for r in runs]),
            "final_esc_pct": _mean_std([r["ncpn_llm_v25"]["final_esc_pct"] for r in runs]),
            "day0_prior_waves_esc_pct": _mean_std([r["ncpn_llm_v25"]["day0_prior_waves_esc_pct"] for r in runs]),
        },
        "wave6_policy_v2": {
            "day0_eval24_fast_em": _mean_std([r["wave6_policy_v2_recompilation"]["day0_eval24"]["fast_only_em_pct"] for r in runs]),
            "day0_eval24_ncpn_em": _mean_std([r["wave6_policy_v2_recompilation"]["day0_eval24"]["ncpn_em_pct"] for r in runs]),
            "day0_eval24_esc": _mean_std([r["wave6_policy_v2_recompilation"]["day0_eval24"]["ncpn_total_esc_pct"] for r in runs]),
            "post_eval24_fast_em": _mean_std([r["wave6_policy_v2_recompilation"]["post_sleep_eval24"]["fast_only_em_pct"] for r in runs]),
            "post_eval24_ncpn_em": _mean_std([r["wave6_policy_v2_recompilation"]["post_sleep_eval24"]["ncpn_em_pct"] for r in runs]),
            "post_eval24_esc": _mean_std([r["wave6_policy_v2_recompilation"]["post_sleep_eval24"]["ncpn_total_esc_pct"] for r in runs]),
            "post_eval24_stale_total": sum(r["wave6_policy_v2_recompilation"]["post_sleep_eval24"]["ncpn_stale_errors"] for r in runs),
            "post_shifted_band_fast_em": _mean_std([r["wave6_policy_v2_recompilation"]["post_sleep_eval24"]["shifted_band_fast_em_pct"] for r in runs]),
            "post_shifted_band_ncpn_em": _mean_std([r["wave6_policy_v2_recompilation"]["post_sleep_eval24"]["shifted_band_ncpn_em_pct"] for r in runs]),
            "post_stress8_fast_em": _mean_std([r["wave6_policy_v2_recompilation"]["post_sleep_stress8"]["fast_only_em_pct"] for r in runs]),
            "post_stress8_ncpn_em": _mean_std([r["wave6_policy_v2_recompilation"]["post_sleep_stress8"]["ncpn_em_pct"] for r in runs]),
            "post_stress8_esc": _mean_std([r["wave6_policy_v2_recompilation"]["post_sleep_stress8"]["ncpn_total_esc_pct"] for r in runs]),
            "live_day0_ms": _mean_std([r["wave6_policy_v2_recompilation"]["live_b1_eval24"]["day0_mean_ms"] for r in runs]),
            "live_post_ms": _mean_std([r["wave6_policy_v2_recompilation"]["live_b1_eval24"]["post_sleep_mean_ms"] for r in runs]),
            "live_reamort_speedup": _mean_std([r["wave6_policy_v2_recompilation"]["live_b1_eval24"]["reamortization_speedup"] for r in runs]),
            "untouched_136_before_ncpn_em": _mean_std([r["wave6_policy_v2_recompilation"]["untouched_17_tools_before_w6"]["all_136_untouched_ncpn_em_pct"] for r in runs]),
            "untouched_136_after_ncpn_em": _mean_std([r["wave6_policy_v2_recompilation"]["untouched_17_tools_after_w6"]["all_136_untouched_ncpn_em_pct"] for r in runs]),
            "untouched_136_before_fast_em": _mean_std([r["wave6_policy_v2_recompilation"]["untouched_17_tools_before_w6"]["all_136_untouched_fast_em_pct"] for r in runs]),
            "untouched_136_after_fast_em": _mean_std([r["wave6_policy_v2_recompilation"]["untouched_17_tools_after_w6"]["all_136_untouched_fast_em_pct"] for r in runs]),
            "w0_siblings_before_ncpn_em": _mean_std([r["wave6_policy_v2_recompilation"]["untouched_17_tools_before_w6"]["wave0_siblings_ncpn_em_pct"] for r in runs]),
            "w0_siblings_after_ncpn_em": _mean_std([r["wave6_policy_v2_recompilation"]["untouched_17_tools_after_w6"]["wave0_siblings_ncpn_em_pct"] for r in runs]),
        },
    }

    print(f"\n{'=' * 116}", flush=True)
    print(f"NCPN v2.5 MULTI-ORDER SUMMARY ({len(runs)} Random Wave Orders: seeds {summary['order_seeds']})", flush=True)
    print(f"{'-' * 116}", flush=True)
    for key, label in [
        ("replay_only", "Replay-Only LoRA (780s, 24KB)"),
        ("replay_plus_post_verifier", "Replay + Post-Verifier/Ent Gate"),
        ("ncpn_llm_v25", "NCPN-LLM v2.5 (Full Bounded)"),
    ]:
        s = summary[key]
        esc_s = f"{s['final_esc_pct']['mean']:5.2f}±{s['final_esc_pct']['std']:4.2f}%" if "final_esc_pct" in s else "  0.00±0.00%"
        print(
            f"  {label:<34} | Final EM={s['final_strict_em']['mean']:5.2f}±{s['final_strict_em']['std']:4.2f}% | "
            f"AvgInc={s['avg_inc_strict_em']['mean']:5.2f}±{s['avg_inc_strict_em']['std']:4.2f}% | "
            f"Forget={s['forgetting']['mean']:4.2f}±{s['forgetting']['std']:4.2f}% | "
            f"Day0={s['day0_all6_em']['mean']:5.2f}±{s['day0_all6_em']['std']:4.2f}% | Esc={esc_s}",
            flush=True,
        )
    w6 = summary["wave6_policy_v2"]
    print(f"{'-' * 116}", flush=True)
    print(
        f"  [Wave-6 Policy-v2 Recompilation (3-Order Mean ± Std)]\n"
        f"    Policy-v2 Eval (24): Day-0 Fast {w6['day0_eval24_fast_em']['mean']:.2f}±{w6['day0_eval24_fast_em']['std']:.2f}% -> "
        f"Post-Sleep Fast {w6['post_eval24_fast_em']['mean']:.2f}±{w6['post_eval24_fast_em']['std']:.2f}% | "
        f"NCPN {w6['post_eval24_ncpn_em']['mean']:.2f}±{w6['post_eval24_ncpn_em']['std']:.2f}% "
        f"(Esc {w6['day0_eval24_esc']['mean']:.1f}% -> {w6['post_eval24_esc']['mean']:.2f}±{w6['post_eval24_esc']['std']:.2f}%, stale={w6['post_eval24_stale_total']})\n"
        f"    Shifted $151..$200 (12): Post-Sleep Fast {w6['post_shifted_band_fast_em']['mean']:.2f}±{w6['post_shifted_band_fast_em']['std']:.2f}% | "
        f"NCPN {w6['post_shifted_band_ncpn_em']['mean']:.2f}±{w6['post_shifted_band_ncpn_em']['std']:.2f}%\n"
        f"    Live B=1 Latency (24): Day-0 {w6['live_day0_ms']['mean']:.1f}ms -> Post-Sleep {w6['live_post_ms']['mean']:.1f}±{w6['live_post_ms']['std']:.1f}ms "
        f"({w6['live_reamort_speedup']['mean']:.2f}±{w6['live_reamort_speedup']['std']:.2f}x re-amortized)\n"
        f"    Zero Regression (136 untouched tools): NCPN {w6['untouched_136_before_ncpn_em']['mean']:.2f}% -> "
        f"{w6['untouched_136_after_ncpn_em']['mean']:.2f}±{w6['untouched_136_after_ncpn_em']['std']:.2f}% | "
        f"W0 Siblings {w6['w0_siblings_before_ncpn_em']['mean']:.2f}% -> {w6['w0_siblings_after_ncpn_em']['mean']:.2f}%",
        flush=True,
    )
    print(f"{'=' * 116}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--order-seed", type=int, default=None, help="Run a single random wave order seed (101, 202, or 303)")
    parser.add_argument("--summarize", action="store_true", help="Compute and print 3-order summary only")
    args = parser.parse_args()

    results = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {"orders": {}}
    if args.summarize:
        results["summary_3orders"] = compute_and_print_summary(results)
        OUT_PATH.write_text(json.dumps(results, indent=2))
        return

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ds = json.loads(DATA_PATH.read_text())
    waves = ds["waves"]
    orig_cache = json.loads(ORIG_TEACHER_CACHE.read_text())
    v24_cache = json.loads(V24_SNAPSHOT_CACHE.read_text())
    v25_cache = json.loads(V25_CACHE_PATH.read_text())
    stress = build_hard_stress_suite()

    target_orders = [o for o in v25_cache["orders"] if args.order_seed is None or o["seed"] == args.order_seed]
    if not target_orders:
        raise ValueError(f"Unknown --order-seed {args.order_seed}; available: {[o['seed'] for o in v25_cache['orders']]}")

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16, local_files_only=True
    ).to(dev)
    lora_modules = inject_lora(model, r=16, alpha=32.0)

    doc_ex_embs, q_tr_embs, q_te_embs = [], [], []
    for w in waves:
        lines = [ln.replace("User:", "").strip() for ln in w["docs"].splitlines() if ln.strip().startswith("User:")]
        doc_ex_embs.append(embed_texts_frozen(model, lora_modules, tok, lines, dev))
        q_tr_embs.append(embed_texts_frozen(model, lora_modules, tok, [s["query"] for s in w["train"]], dev))
        q_te_embs.append(embed_texts_frozen(model, lora_modules, tok, [s["query"] for s in w["test"]], dev))

    for o in target_orders:
        okey = str(o["seed"])
        if okey in results["orders"]:
            print(f"[Skip] Order seed={o['seed']} already checkpointed in {OUT_PATH}", flush=True)
            continue
        res_o = run_single_order(
            order_seed=o["seed"],
            perm=o["order"],
            waves=waves,
            orig_cache=orig_cache,
            v24_cache=v24_cache,
            v25_cache=v25_cache,
            stress=stress,
            model=model,
            lora_modules=lora_modules,
            tok=tok,
            doc_ex_embs=doc_ex_embs,
            q_tr_embs=q_tr_embs,
            q_te_embs=q_te_embs,
            dev=dev,
        )
        results["orders"][okey] = res_o
        results["summary_3orders"] = compute_and_print_summary(results)
        OUT_PATH.write_text(json.dumps(results, indent=2))
        print(f"[Checkpointed] Order seed={o['seed']} -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
