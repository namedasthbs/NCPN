"""
NCPN v2.5 Stage 1: Generate Time-Correct 7B+RAG Snapshots for 3 Random Wave Orders
& Wave-6 Policy-v2 (issue_refund $200 -> $150) Teacher Traces (MPS)
==================================================================================
1. Defines 3 deterministic random wave orders (seeds 101, 202, 303), strictly distinct
   from canonical [0, 1, 2, 3, 4, 5].
2. For every (order, step_t, query_idx), computes exact time-correct Top-k retrieval
   over ONLY available wave docs `perm[:t+1]` (zero future-document leakage!).
   Deduplicates `(wave_id, query_idx, tuple(top_doc_ids))` against existing caches
   (`llm_7b_teacher_cache.json` and `llm_7b_time_correct_v24.json`) so Qwen2.5-7B-Instruct
   only runs on genuinely unseen (query, doc-pair) combinations.
3. Generates real Qwen2.5-7B-Instruct + RAG (policy_v2 docs) traces for:
   - `wave6_policy_v2_train` (36 fresh waking queries, disjoint ORD-1000..5999)
   - `wave6_policy_v2_eval`  (24 fresh held-out test queries, disjoint ORD-6000..9499)

Saves to `data/llm_7b_v25_multiorder_wave6.json`.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ncpn.generate_7b_teacher_traces import build_7b_prompt, compute_05b_embeddings
from ncpn.generate_7b_v24_snapshots import generate_raw_7b
from ncpn.llm_skill_dataset import DATA_PATH
from ncpn.llm_skill_verifier import WAVE0_POLICY_V2_DOCS, verify_and_grade_strict

ROOT = Path(__file__).resolve().parent.parent
ORIG_CACHE_PATH = ROOT / "data" / "llm_7b_teacher_cache.json"
V24_CACHE_PATH = ROOT / "data" / "llm_7b_time_correct_v24.json"
OUT_CACHE_PATH = ROOT / "data" / "llm_7b_v25_multiorder_wave6.json"

ORDER_SEEDS = [101, 202, 303]


def get_random_wave_orders() -> List[Dict[str, Any]]:
    orders = []
    seen = {(0, 1, 2, 3, 4, 5)}
    for s in ORDER_SEEDS:
        rng = random.Random(s)
        perm = list(range(6))
        rng.shuffle(perm)
        while tuple(perm) in seen:
            rng.shuffle(perm)
        seen.add(tuple(perm))
        orders.append({"seed": s, "order": perm})
    return orders


def build_subset_domain_scores(
    query_embs: torch.Tensor,
    ex_embs: torch.Tensor,
    ex_wave_ids_t: torch.Tensor,
    avail_waves: List[int],
) -> Tuple[torch.Tensor, List[int]]:
    """
    Computes domain retrieval scores strictly over `avail_waves` (zero future docs!).
    Online centers using ONLY doc examples in `avail_waves` when len(avail_waves) >= 2.
    """
    avail_set = set(avail_waves)
    mask = torch.tensor([int(w.item()) in avail_set for w in ex_wave_ids_t], dtype=torch.bool)
    seen_ex = ex_embs[mask]
    seen_wids = ex_wave_ids_t[mask]

    if len(avail_waves) >= 2:
        mu = seen_ex.mean(dim=0, keepdim=True)
        ex_c = F.normalize(seen_ex - mu, dim=-1)
        q_c = F.normalize(query_embs - mu, dim=-1)
    else:
        ex_c = F.normalize(seen_ex, dim=-1)
        q_c = F.normalize(query_embs, dim=-1)

    sims = q_c @ ex_c.T
    scores = torch.full((query_embs.shape[0], len(avail_waves)), -1e9)
    for col, wid in enumerate(avail_waves):
        scores[:, col] = sims[:, seen_wids == wid].max(dim=-1).values
    return scores, avail_waves


def generate_policy_v2_dataset() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Constructs fresh, disjoint Wave-6 Policy-v2 (`issue_refund`, $200 -> $150) train & eval sets.
      - Train (36): IDs ORD-1000..5999, balanced across <=150, shifted 151..200, and >200.
      - Eval  (24): IDs ORD-6000..9499 (strictly disjoint from train AND ORD-9801..9808 stress set),
        with 6 queries <= $150 (incl. $150), 12 queries in shifted [$151..$200], and 6 queries > $200.
    """
    r_map = {
        "damaged": ["arrived broken", "was damaged in transit", "came shattered"],
        "late": ["arrived 2 weeks late", "missed delivery deadline", "was delayed"],
        "wrong_item": ["contained the wrong product", "had the wrong item inside", "was mismatched"],
    }
    reasons = list(r_map.keys())

    def make_sample(rng: random.Random, amt: int, split: str, used_ids: set) -> Dict[str, Any]:
        lo, hi = (1000, 5999) if split == "train" else (6000, 9499)
        oid = f"ORD-{rng.randint(lo, hi)}"
        while oid in used_ids:
            oid = f"ORD-{rng.randint(lo, hi)}"
        used_ids.add(oid)
        reason = rng.choice(reasons)
        phrase = rng.choice(r_map[reason])
        approval = "manager" if amt > 150 else "auto"
        tmpls = [
            f"Refund ${amt} for order {oid} because the item {phrase}.",
            f"Process a ${amt} refund on {oid}; customer reports it {phrase}.",
            f"Customer wants ${amt} back for order {oid} since it {phrase}.",
        ]
        q = rng.choice(tmpls)
        return {
            "wave_id": 6,
            "tool": "issue_refund",
            "policy_version": "v2",
            "query": q,
            "target_obj": {
                "tool": "issue_refund",
                "args": {"order_id": oid, "amount": amt, "reason": reason, "approval": approval},
            },
        }

    rng_tr = random.Random(2026)
    used_tr = set()
    # 36 waking train queries: 12 <=150, 14 in shifted 151..200, 10 >200
    tr_amts = (
        [45, 70, 95, 110, 125, 135, 140, 145, 148, 150, 150, 150]
        + [151, 152, 155, 160, 165, 170, 175, 178, 180, 185, 190, 195, 198, 200]
        + [201, 210, 225, 250, 275, 310, 350, 410, 480, 560]
    )
    rng_tr.shuffle(tr_amts)
    train_items = [make_sample(rng_tr, a, "train", used_tr) for a in tr_amts]

    rng_ev = random.Random(2027)
    used_ev = set()
    # 24 held-out test queries: 6 <=150, 12 in shifted 151..200, 6 >200
    ev_amts = (
        [60, 105, 130, 145, 150, 150]
        + [151, 153, 158, 162, 168, 172, 176, 182, 188, 192, 197, 200]
        + [201, 215, 240, 285, 340, 420]
    )
    eval_items = [make_sample(rng_ev, a, "test", used_ev) for a in ev_amts]
    return train_items, eval_items


def main() -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("=" * 108, flush=True)
    print(f"[NCPN v2.5 Stage 1] Generating Multi-Order Day-0 & Wave-6 Policy-v2 7B+RAG Snapshots on {dev}", flush=True)
    print("=" * 108, flush=True)

    ds = json.loads(DATA_PATH.read_text())
    waves = ds["waves"]
    orig_cache = json.loads(ORIG_CACHE_PATH.read_text())
    v24_cache = json.loads(V24_CACHE_PATH.read_text())

    orders = get_random_wave_orders()
    for o in orders:
        doms = [waves[w]["domain"] for w in o["order"]]
        print(f"  Random Order seed={o['seed']}: {o['order']} ({' -> '.join(doms)})", flush=True)

    w6_train, w6_eval = generate_policy_v2_dataset()

    # Step 1: Compute frozen 0.5B embeddings for doc examples + all wave test queries + Wave-6 queries
    doc_ex_texts, doc_ex_wids = [], []
    for w in waves:
        lines = [ln.replace("User:", "").strip() for ln in w["docs"].splitlines() if ln.strip().startswith("User:")]
        doc_ex_texts.extend(lines)
        doc_ex_wids.extend([w["wave_id"]] * len(lines))

    te_texts = [s["query"] for w in waves for s in w["test"]]
    w6_tr_texts = [x["query"] for x in w6_train]
    w6_ev_texts = [x["query"] for x in w6_eval]

    all_embs = compute_05b_embeddings(doc_ex_texts + te_texts + w6_tr_texts + w6_ev_texts, dev=dev, batch_size=32)
    ptr = 0
    ex_embs = all_embs[ptr : ptr + len(doc_ex_texts)]
    ptr += len(doc_ex_texts)
    te_embs = all_embs[ptr : ptr + len(te_texts)]
    ptr += len(te_texts)
    w6_tr_embs = all_embs[ptr : ptr + len(w6_tr_texts)]
    ptr += len(w6_tr_texts)
    w6_ev_embs = all_embs[ptr : ptr + len(w6_ev_texts)]
    ex_wids_t = torch.tensor(doc_ex_wids, dtype=torch.long)

    # Step 2: Populate lookup of already-cached (wid, q_idx, tuple(top_docs)) -> raw_pred
    known_preds: Dict[Tuple[int, int, Tuple[int, ...]], str] = {}

    # From orig_cache (t=5, all 6 docs available)
    all6 = list(range(6))
    for wid in range(6):
        sc6, _ = build_subset_domain_scores(te_embs[wid * 24 : (wid + 1) * 24], ex_embs, ex_wids_t, all6)
        top2 = torch.topk(sc6, k=2, dim=-1).indices.tolist()
        for qi, docs_i in enumerate(top2):
            known_preds[(wid, qi, tuple(docs_i))] = orig_cache["waves"][str(wid)]["test_preds"][qi]

    # From v24_cache (canonical order Day-0 snapshots)
    for wid_s, info in v24_cache["day0_snapshots"].items():
        wid = int(wid_s)
        for qi, docs_i in enumerate(info["retrieved_doc_ids"]):
            known_preds[(wid, qi, tuple(docs_i))] = info["preds"][qi]

    # Step 3: Determine all required (wid, qi, top_docs) across the 3 random wave orders
    order_plan: Dict[str, Dict[str, List[List[int]]]] = {}
    missing_keys: List[Tuple[int, int, Tuple[int, ...]]] = []
    missing_set = set()

    for o in orders:
        okey = str(o["seed"])
        perm = o["order"]
        order_plan[okey] = {}
        for step_t, wid in enumerate(perm):
            avail = perm[: step_t + 1]
            w_embs = te_embs[wid * 24 : (wid + 1) * 24]
            if len(avail) == 1:
                top_docs_list = [[wid] for _ in range(24)]
            else:
                sc, cols = build_subset_domain_scores(w_embs, ex_embs, ex_wids_t, avail)
                k_top = min(2, len(avail))
                top_cols = torch.topk(sc, k=k_top, dim=-1).indices.tolist()
                top_docs_list = [[cols[c] for c in row] for row in top_cols]
            order_plan[okey][str(wid)] = top_docs_list
            for qi, docs_i in enumerate(top_docs_list):
                key = (wid, qi, tuple(docs_i))
                if key not in known_preds and key not in missing_set:
                    missing_set.add(key)
                    missing_keys.append(key)

    print(
        f"  Deduplicated Day-0 cache check: {len(missing_keys)} new (query, top-docs) prompts needed "
        f"+ {len(w6_train)} Wave-6 train + {len(w6_eval)} Wave-6 eval = {len(missing_keys) + len(w6_train) + len(w6_eval)} total 7B calls.",
        flush=True,
    )

    # Step 4: Load Qwen2.5-7B-Instruct once on MPS and generate all missing prompts
    t_load = time.perf_counter()
    tok7 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
    if tok7.pad_token is None:
        tok7.pad_token = tok7.eos_token
    tok7.padding_side = "left"
    m7 = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, local_files_only=True
    ).to(dev)
    m7.eval()
    print(f"  Loaded Qwen2.5-7B-Instruct in {time.perf_counter() - t_load:.1f}s", flush=True)

    t_gen = time.perf_counter()
    if missing_keys:
        prompts_miss = [
            build_7b_prompt(tok7, [waves[d]["docs"] for d in docs_t], waves[wid]["test"][qi]["query"])
            for (wid, qi, docs_t) in missing_keys
        ]
        preds_miss = generate_raw_7b(m7, tok7, prompts_miss, dev=dev, batch_size=16, max_new_tokens=56)
        for key, pred in zip(missing_keys, preds_miss):
            known_preds[key] = pred
        print(f"  Generated {len(missing_keys)} multi-order Day-0 delta predictions in {time.perf_counter() - t_gen:.1f}s", flush=True)

    # Generate Wave-6 Policy-v2 7B+RAG teacher traces (Top-2 retrieved from v2-updated 6-domain corpus!)
    t_w6 = time.perf_counter()
    docs_v2 = [WAVE0_POLICY_V2_DOCS] + [waves[j]["docs"] for j in range(1, 6)]

    sc_w6_tr, _ = build_subset_domain_scores(w6_tr_embs, ex_embs, ex_wids_t, all6)
    top2_w6_tr = torch.topk(sc_w6_tr, k=2, dim=-1).indices.tolist()
    prompts_w6_tr = [
        build_7b_prompt(tok7, [docs_v2[d] for d in top2_w6_tr[i]], item["query"])
        for i, item in enumerate(w6_train)
    ]
    preds_w6_tr = generate_raw_7b(m7, tok7, prompts_w6_tr, dev=dev, batch_size=16, max_new_tokens=56)

    sc_w6_ev, _ = build_subset_domain_scores(w6_ev_embs, ex_embs, ex_wids_t, all6)
    top2_w6_ev = torch.topk(sc_w6_ev, k=2, dim=-1).indices.tolist()
    prompts_w6_ev = [
        build_7b_prompt(tok7, [docs_v2[d] for d in top2_w6_ev[i]], item["query"])
        for i, item in enumerate(w6_eval)
    ]
    preds_w6_ev = generate_raw_7b(m7, tok7, prompts_w6_ev, dev=dev, batch_size=16, max_new_tokens=56)
    print(f"  Generated Wave-6 Policy-v2 7B+RAG train (36) & eval (24) traces in {time.perf_counter() - t_w6:.1f}s", flush=True)

    del m7
    if dev.type == "mps":
        torch.mps.empty_cache()

    # Step 5: Assemble and audit all outputs
    order_day0_snapshots: Dict[str, Any] = {}
    for o in orders:
        okey = str(o["seed"])
        perm = o["order"]
        snap_map = {}
        ems_all6 = []
        for step_t, wid in enumerate(perm):
            top_docs_list = order_plan[okey][str(wid)]
            preds_w = [known_preds[(wid, qi, tuple(top_docs_list[qi]))] for qi in range(24)]
            em_w = (
                sum(
                    int(verify_and_grade_strict(p, s["target_obj"], policy_version="v1")["exact_match"])
                    for p, s in zip(preds_w, waves[wid]["test"])
                )
                / 24.0
                * 100.0
            )
            ems_all6.append(em_w)
            snap_map[str(wid)] = {
                "step_idx": step_t,
                "retrieved_doc_ids": top_docs_list,
                "preds": preds_w,
                "strict_em_pct": round(em_w, 2),
            }
        mean_all6 = round(sum(ems_all6) / 6.0, 2)
        mean_w1to5 = round(sum(ems_all6[1:]) / 5.0, 2)
        order_day0_snapshots[okey] = {
            "seed": o["seed"],
            "order": perm,
            "day0_mean_all6_em": mean_all6,
            "day0_mean_w1to5_em": mean_w1to5,
            "waves": snap_map,
        }
        print(
            f"  [Order seed={o['seed']} {perm}] True Day-0 7B+RAG EM: All-6 = {mean_all6:.2f}% | Steps 1..5 = {mean_w1to5:.2f}%",
            flush=True,
        )

    # Audit Wave-6 Policy-v2 7B+RAG traces with zero-ground-truth verifier AND exact match
    w6_tr_ver = sum(int(verify_and_grade_strict(p, None, "v2")["executor_ok"]) for p in preds_w6_tr)
    w6_tr_em = sum(int(verify_and_grade_strict(p, x["target_obj"], "v2")["exact_match"]) for p, x in zip(preds_w6_tr, w6_train))
    w6_ev_em = sum(int(verify_and_grade_strict(p, x["target_obj"], "v2")["exact_match"]) for p, x in zip(preds_w6_ev, w6_eval))
    print(
        f"  [Wave-6 Policy-v2 7B+RAG] Train verified={w6_tr_ver}/36 (EM={w6_tr_em}/36 = {w6_tr_em/36*100:.2f}%) | "
        f"Eval EM={w6_ev_em}/24 ({w6_ev_em/24*100:.2f}%)",
        flush=True,
    )

    OUT_CACHE_PATH.write_text(
        json.dumps(
            {
                "orders": orders,
                "order_day0_snapshots": order_day0_snapshots,
                "wave6_policy_v2": {
                    "train_items": w6_train,
                    "train_preds_7b": preds_w6_tr,
                    "train_verified_count": w6_tr_ver,
                    "train_strict_em_pct": round(w6_tr_em / len(w6_train) * 100.0, 2),
                    "eval_items": w6_eval,
                    "eval_preds_7b": preds_w6_ev,
                    "eval_strict_em_pct": round(w6_ev_em / len(w6_eval) * 100.0, 2),
                },
            },
            indent=2,
        )
    )
    print(f"Saved -> {OUT_CACHE_PATH}", flush=True)


if __name__ == "__main__":
    main()
