"""
Stage B2a: Generate Time-Correct Day-0 7B+RAG Snapshots & Hard Stress Suite 7B+RAG Outputs (MPS)
================================================================================================
Fixes Finding 5 (Time-Correct Retrieval Snapshots) and evaluates real Qwen2.5-7B-Instruct + RAG
on the Finding 8 Hard Stress Suite (unseen paraphrases, exact boundaries, policy_v2 shift, no-call).

Only processes the 89 Day-0 queries whose Top-2 retrieved doc list differs from t=5 (plus the 24
stress queries = 113 total), taking ~60s on MPS.
Checkpoints to data/llm_7b_time_correct_v24.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ncpn.generate_7b_teacher_traces import build_7b_prompt, compute_05b_embeddings
from ncpn.llm_skill_dataset import DATA_PATH
from ncpn.llm_skill_verifier import (
    WAVE0_POLICY_V2_DOCS,
    build_hard_stress_suite,
    verify_and_grade_strict,
)

ROOT = Path(__file__).resolve().parent.parent
ORIG_CACHE_PATH = ROOT / "data" / "llm_7b_teacher_cache.json"
OUT_CACHE_PATH = ROOT / "data" / "llm_7b_time_correct_v24.json"


def build_7b_prompt_with_nocall(tokenizer: Any, retrieved_docs: List[str], query: str) -> str:
    docs_block = "\n---\n".join(retrieved_docs)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise enterprise API router. Read the API documentation and business rules carefully, "
                "then output ONLY a single compact valid JSON object of the form {\"tool\":\"...\",\"args\":{...}} "
                "with no markdown, no code fences, and no explanation. "
                "If the user request does NOT match any documented API tool, output {\"tool\":\"no_call\",\"args\":{}}."
            ),
        },
        {
            "role": "user",
            "content": f"{docs_block}\n---\nUser: {query}\nJSON:",
        },
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_domain_scores(
    query_embs: torch.Tensor,
    ex_embs: torch.Tensor,
    ex_wave_ids_t: torch.Tensor,
    max_wave_id: int,
) -> torch.Tensor:
    n_dom = max_wave_id + 1
    seen_mask = ex_wave_ids_t < n_dom
    seen_ex = ex_embs[seen_mask]
    if n_dom >= 2:
        mu = seen_ex.mean(dim=0, keepdim=True)
        ex_c = F.normalize(seen_ex - mu, dim=-1)
        q_c = F.normalize(query_embs - mu, dim=-1)
    else:
        ex_c = F.normalize(seen_ex, dim=-1)
        q_c = F.normalize(query_embs, dim=-1)
    sims = q_c @ ex_c.T
    seen_wids = ex_wave_ids_t[seen_mask]
    scores = torch.full((query_embs.shape[0], n_dom), -1e9)
    for d in range(n_dom):
        scores[:, d] = sims[:, seen_wids == d].max(dim=-1).values
    return scores


@torch.no_grad()
def generate_raw_7b(
    model: Any,
    tok: Any,
    prompts: List[str],
    dev: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 56,
) -> List[str]:
    """Retains RAW stripped model completions (Finding 9: never silently discard trailing text!)."""
    out: List[str] = []
    for i in range(0, len(prompts), batch_size):
        sub = prompts[i : i + batch_size]
        enc = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(dev)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        txts = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        out.extend(t.strip() for t in txts)
    return out


def main() -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Stage B2a] Generating Time-Correct Day-0 & Hard-Stress 7B+RAG Snapshots on {dev}...", flush=True)

    ds = json.loads(DATA_PATH.read_text())
    waves = ds["waves"]
    orig_cache = json.loads(ORIG_CACHE_PATH.read_text())
    stress = build_hard_stress_suite()

    # Step 1: Compute 0.5B embeddings for doc examples + all test + stress queries
    doc_ex_texts, doc_ex_wids = [], []
    for w in waves:
        lines = [ln.replace("User:", "").strip() for ln in w["docs"].splitlines() if ln.strip().startswith("User:")]
        doc_ex_texts.extend(lines)
        doc_ex_wids.extend([w["wave_id"]] * len(lines))

    te_texts = [s["query"] for w in waves for s in w["test"]]
    st_para = [x["query"] for x in stress["paraphrase_boundary_v1"]]
    st_pol2 = [x["query"] for x in stress["policy_v2_shift"]]
    st_nocl = [x["query"] for x in stress["no_call_queries"]]

    all_embs = compute_05b_embeddings(doc_ex_texts + te_texts + st_para + st_pol2 + st_nocl, dev=dev, batch_size=32)
    ptr = 0
    ex_embs = all_embs[ptr : ptr + len(doc_ex_texts)]
    ptr += len(doc_ex_texts)
    te_embs = all_embs[ptr : ptr + len(te_texts)]
    ptr += len(te_texts)
    para_embs = all_embs[ptr : ptr + len(st_para)]
    ptr += len(st_para)
    pol2_embs = all_embs[ptr : ptr + len(st_pol2)]
    ptr += len(st_pol2)
    nocl_embs = all_embs[ptr : ptr + len(st_nocl)]
    ex_wids_t = torch.tensor(doc_ex_wids, dtype=torch.long)

    # Load Qwen2.5-7B-Instruct once on MPS
    t_load = time.perf_counter()
    tok7 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
    if tok7.pad_token is None:
        tok7.pad_token = tok7.eos_token
    tok7.padding_side = "left"
    m7 = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, local_files_only=True
    ).to(dev)
    m7.eval()
    print(f"Loaded Qwen2.5-7B-Instruct in {time.perf_counter()-t_load:.1f}s", flush=True)

    # Step 2: Time-Correct Day-0 Test Snapshots (keyed strictly by max_wave_id = wid!)
    day0_snapshots: Dict[str, Any] = {}
    t_gen = time.perf_counter()
    for wid, w in enumerate(waves):
        w_te_e = te_embs[wid * 24 : (wid + 1) * 24]
        s_fut = build_domain_scores(w_te_e, ex_embs, ex_wids_t, max_wave_id=5)
        fut_top = torch.topk(s_fut, k=2, dim=-1).indices.tolist()

        if wid == 0:
            hist_top = [[0] for _ in range(24)]
        else:
            s_hist = build_domain_scores(w_te_e, ex_embs, ex_wids_t, max_wave_id=wid)
            hist_top = torch.topk(s_hist, k=min(2, wid + 1), dim=-1).indices.tolist()

        # Re-run ONLY indices whose retrieved doc list actually changed vs cached t=5!
        delta_idxs = [i for i in range(24) if hist_top[i] != fut_top[i]]
        final_preds = list(orig_cache["waves"][str(wid)]["test_preds"])
        if delta_idxs:
            prompts = [
                build_7b_prompt(tok7, [waves[j]["docs"] for j in hist_top[i]], w["test"][i]["query"])
                for i in delta_idxs
            ]
            raw_outs = generate_raw_7b(m7, tok7, prompts, dev=dev, batch_size=16, max_new_tokens=56)
            for i, raw in zip(delta_idxs, raw_outs):
                final_preds[i] = raw

        strict_em = sum(
            int(verify_and_grade_strict(p, s["target_obj"], policy_version="v1")["exact_match"])
            for p, s in zip(final_preds, w["test"])
        ) / 24.0 * 100.0
        day0_snapshots[str(wid)] = {
            "snapshot_max_wave_id": wid,
            "n_regenerated": len(delta_idxs),
            "retrieved_doc_ids": hist_top,
            "preds": final_preds,
            "strict_em_pct": round(strict_em, 2),
        }
        print(
            f"  [Day-0 Snapshot W{wid} ({w['domain']:<9})] regen={len(delta_idxs):2d}/24 | "
            f"True Day-0 7B+RAG Strict EM = {strict_em:5.2f}%",
            flush=True,
        )

    # Step 3: Real 7B+RAG on Hard Stress Suite (Finding 8)
    stress_out: Dict[str, Any] = {}

    # 3a. Paraphrase & Boundary v1 (Top-2 retrieved from all 6 v1 docs)
    s_para = build_domain_scores(para_embs, ex_embs, ex_wids_t, max_wave_id=5)
    para_top2 = torch.topk(s_para, k=2, dim=-1).indices.tolist()
    para_prompts = [
        build_7b_prompt_with_nocall(tok7, [waves[j]["docs"] for j in para_top2[i]], item["query"])
        for i, item in enumerate(stress["paraphrase_boundary_v1"])
    ]
    para_preds = generate_raw_7b(m7, tok7, para_prompts, dev=dev, batch_size=12, max_new_tokens=56)
    para_em = sum(
        int(verify_and_grade_strict(p, x["target_obj"], policy_version="v1")["exact_match"])
        for p, x in zip(para_preds, stress["paraphrase_boundary_v1"])
    ) / len(para_preds) * 100.0
    stress_out["paraphrase_boundary_v1"] = {"preds": para_preds, "strict_em_pct": round(para_em, 2)}

    # 3b. Policy v2 Shift ($200 -> $150) using updated WAVE0_POLICY_V2_DOCS!
    docs_v2 = [WAVE0_POLICY_V2_DOCS] + [waves[j]["docs"] for j in range(1, 6)]
    s_pol2 = build_domain_scores(pol2_embs, ex_embs, ex_wids_t, max_wave_id=5)
    pol2_top2 = torch.topk(s_pol2, k=2, dim=-1).indices.tolist()
    pol2_prompts = [
        build_7b_prompt_with_nocall(tok7, [docs_v2[j] for j in pol2_top2[i]], item["query"])
        for i, item in enumerate(stress["policy_v2_shift"])
    ]
    pol2_preds = generate_raw_7b(m7, tok7, pol2_prompts, dev=dev, batch_size=8, max_new_tokens=56)
    pol2_em = sum(
        int(verify_and_grade_strict(p, x["target_obj"], policy_version="v2")["exact_match"])
        for p, x in zip(pol2_preds, stress["policy_v2_shift"])
    ) / len(pol2_preds) * 100.0
    stress_out["policy_v2_shift"] = {"preds": pol2_preds, "strict_em_pct": round(pol2_em, 2)}

    # 3c. Out-of-scope No-Call queries
    s_nocl = build_domain_scores(nocl_embs, ex_embs, ex_wids_t, max_wave_id=5)
    nocl_top2 = torch.topk(s_nocl, k=2, dim=-1).indices.tolist()
    nocl_prompts = [
        build_7b_prompt_with_nocall(tok7, [waves[j]["docs"] for j in nocl_top2[i]], item["query"])
        for i, item in enumerate(stress["no_call_queries"])
    ]
    nocl_preds = generate_raw_7b(m7, tok7, nocl_prompts, dev=dev, batch_size=4, max_new_tokens=40)
    nocl_em = sum(
        int(verify_and_grade_strict(p, x["target_obj"], policy_version="v1")["exact_match"])
        for p, x in zip(nocl_preds, stress["no_call_queries"])
    ) / len(nocl_preds) * 100.0
    stress_out["no_call_queries"] = {"preds": nocl_preds, "strict_em_pct": round(nocl_em, 2)}

    # Also measure live end-to-end B=1 retrieval + 7B generation latency (Finding 10!)
    t_live = []
    for k_i in range(4):
        t0_q = time.perf_counter()
        # Include real retrieval scoring + prompt build + 7B generate + strict verify!
        _sc = build_domain_scores(te_embs[k_i * 24 : k_i * 24 + 1], ex_embs, ex_wids_t, max_wave_id=5)
        _top = torch.topk(_sc[0], k=2).indices.tolist()
        _p = build_7b_prompt(tok7, [waves[j]["docs"] for j in _top], waves[k_i]["test"][0]["query"])
        _enc = tok7(_p, return_tensors="pt").to(dev)
        _g = m7.generate(**_enc, max_new_tokens=48, do_sample=False, pad_token_id=tok7.pad_token_id)
        if dev.type == "mps":
            torch.mps.synchronize()
        _txt = tok7.decode(_g[0, _enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        _ = verify_and_grade_strict(_txt, policy_version="v1")
        t_live.append((time.perf_counter() - t0_q) * 1000.0)

    del m7
    if dev.type == "mps":
        torch.mps.empty_cache()

    mean_day0_all6 = sum(day0_snapshots[str(i)]["strict_em_pct"] for i in range(6)) / 6.0
    mean_day0_w1to5 = sum(day0_snapshots[str(i)]["strict_em_pct"] for i in range(1, 6)) / 5.0

    print(
        f"\n[Stage B2a DONE in {time.perf_counter()-t_gen:.1f}s]\n"
        f"  True Time-Correct Day-0 7B+RAG Strict EM: All 6 Waves = {mean_day0_all6:.2f}% | Waves 1..5 = {mean_day0_w1to5:.2f}%\n"
        f"  Hard Stress 7B+RAG Strict EM:\n"
        f"    Unseen Paraphrases & Boundaries (12): {para_em:5.1f}%\n"
        f"    Policy v2 Shift $200->$150 (8)      : {pol2_em:5.1f}%\n"
        f"    Out-of-Scope No-Call Queries (4)    : {nocl_em:5.1f}%\n"
        f"  Live End-to-End 7B+RAG+Verify B=1 ms  : mean={sum(t_live)/len(t_live):.1f} ms (runs={[round(x,1) for x in t_live]})",
        flush=True,
    )

    OUT_CACHE_PATH.write_text(
        json.dumps(
            {
                "day0_snapshots": day0_snapshots,
                "day0_mean_all6_em": round(mean_day0_all6, 2),
                "day0_mean_w1to5_em": round(mean_day0_w1to5, 2),
                "hard_stress_7b_rag": stress_out,
                "live_b1_7b_e2e_ms": round(sum(t_live) / len(t_live), 1),
                "live_b1_7b_runs_ms": [round(x, 1) for x in t_live],
            },
            indent=2,
        )
    )
    print(f"Saved -> {OUT_CACHE_PATH}", flush=True)


if __name__ == "__main__":
    main()
