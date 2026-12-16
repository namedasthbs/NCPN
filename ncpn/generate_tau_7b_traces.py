"""
Stage 1 (tau-bench Retail): Real Qwen2.5-7B-Instruct + Time-Correct RAG Teacher Traces (MPS)
============================================================================================
Generates REAL waking teacher traces, strictly time-correct Day-0 snapshots (0..t docs only),
final all-6-tools test predictions, Official Messy Human Transfer (`TASKS_DEV`+`TASKS_TEST`)
predictions, Wave-6 Policy-v2 traces, and measured live B=1 sequential 7B+RAG latency on MPS.

Uses length-sorted batching + adaptive max_new_tokens + torch.mps.empty_cache() to avoid
unified-memory swap on Apple Silicon while producing 100% deterministic greedy outputs.
Retains RAW stripped completions (NO silent regex scrubbing!).

Checkpoints incrementally after EVERY wave/split into `data/tau_bench_7b_cache.json`.
Supports `--tasks` (`w0123`, `w4`, `w5`, `extras`) so every run finishes cleanly in 2–5 min.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ncpn.tau_bench_dataset import TAU_DATA_PATH
from ncpn.tau_bench_verifier import grade_tau_action_db_hash

ROOT = Path(__file__).resolve().parent.parent
TAU_7B_CACHE_PATH = ROOT / "data" / "tau_bench_7b_cache.json"

WAVE_MAX_NEW_TOKENS = {0: 52, 1: 105, 2: 52, 3: 80, 4: 135, 5: 145}
WAVE_BATCH_SIZE = {0: 4, 1: 4, 2: 4, 3: 4, 4: 2, 5: 2}


def build_tau_7b_prompt(tokenizer: Any, retrieved_docs: List[str], query: str, db_context: str) -> str:
    docs_block = "\n---\n".join(retrieved_docs)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise retail customer-service tool-calling agent (tau-bench).\n"
                "Read the active Tool Policies and the Live Database Context carefully.\n"
                "Output ONLY a single compact valid JSON object of the exact form:\n"
                "{\"tool\":\"<tool_name>\",\"args\":{...}}\n"
                "Rules:\n"
                "- Output raw JSON ONLY (no markdown, no code fences, no explanation).\n"
                "- Use exact 10-digit item_ids / variant_ids and payment_method_ids from the Live Database Context.\n"
                "- For item modifications/exchanges, match ALL unchanged options of the current item plus the requested changes to find an available variant in Catalog."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Active Tool Policies:\n{docs_block}\n===\n"
                f"Live Database Context:\n{db_context}\n===\n"
                f"Customer Request: {query}\n"
                f"JSON:"
            ),
        },
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def compute_05b_embeddings(texts: List[str], dev: torch.device, batch_size: int = 32) -> torch.Tensor:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16, local_files_only=True
    ).to(dev)
    model.eval()

    embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        out = model.model(**enc, use_cache=False)
        h = out.last_hidden_state.float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        embs.append(F.normalize(pooled, dim=-1).cpu())

    del model
    if dev.type == "mps":
        torch.mps.empty_cache()
    return torch.cat(embs, dim=0)


def retrieve_top_k_docs(
    q_embs: torch.Tensor,
    active_doc_embs: torch.Tensor,
    active_docs: List[str],
    top_k: int = 2,
) -> List[List[str]]:
    k = min(top_k, len(active_docs))
    if len(active_docs) >= 3:
        mu = active_doc_embs.mean(dim=0, keepdim=True)
        q_c = F.normalize(q_embs - mu, dim=-1)
        d_c = F.normalize(active_doc_embs - mu, dim=-1)
    else:
        q_c, d_c = q_embs, active_doc_embs
    sims = q_c @ d_c.T
    top_idx = sims.topk(k=k, dim=-1).indices.tolist()
    return [[active_docs[j] for j in idxs] for idxs in top_idx]


@torch.no_grad()
def generate_batch_7b_raw(
    model: Any,
    tokenizer: Any,
    prompts: List[str],
    dev: torch.device,
    batch_size: int = 4,
    max_new_tokens: int = 110,
    tag: str = "",
) -> Tuple[List[str], List[int]]:
    """Length-sorted greedy batch generation to minimize padding & Metal KV-cache pressure."""
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outputs = [""] * len(prompts)
    prompt_lens = [0] * len(prompts)
    t0 = time.perf_counter()

    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        sub = [prompts[i] for i in idxs]
        enc = tokenizer(sub, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(dev)
        in_len = enc["input_ids"].shape[1]
        for local_b, orig_i in enumerate(idxs):
            prompt_lens[orig_i] = int(enc["attention_mask"][local_b].sum().item())
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_toks = gen[:, in_len:]
        texts = tokenizer.batch_decode(new_toks, skip_special_tokens=True)
        for orig_i, txt in zip(idxs, texts):
            outputs[orig_i] = txt.strip()
        del enc, gen, new_toks
        if dev.type == "mps":
            torch.mps.empty_cache()
        done = min(start + batch_size, len(order))
        if tag and (done % max(batch_size * 3, 12) == 0 or done == len(order)):
            print(f"    [{tag}] {done}/{len(order)} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    return outputs, prompt_lens


def summarize_preds(preds: List[str], items: List[Dict[str, Any]], policy_version: str = "v1") -> Dict[str, Any]:
    n = max(1, len(items))
    n_json, n_schema, n_exec, n_hash = 0, 0, 0, 0
    for p, it in zip(preds, items):
        g = grade_tau_action_db_hash(p, it, policy_version=policy_version)
        n_json += int(g["strict_json"])
        n_schema += int(g["schema_ok"])
        n_exec += int(g["executor_ok"])
        n_hash += int(g["db_hash_match"])
    return {
        "n": len(items),
        "strict_json_pct": round(n_json / n * 100.0, 2),
        "schema_ok_pct": round(n_schema / n * 100.0, 2),
        "executor_ok_pct": round(n_exec / n * 100.0, 2),
        "db_hash_acc_pct": round(n_hash / n * 100.0, 2),
        "quarantined_count": len(items) - n_exec,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks",
        type=str,
        required=True,
        help="Comma-separated tasks from: w0,w1,w2,w3,w4,w5,human,w6,liveb1",
    )
    args = parser.parse_args()
    task_list = [x.strip() for x in args.tasks.split(",") if x.strip()]

    t_global = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Stage 1 tau-bench 7B+RAG Teacher Generator | tasks={task_list} | Device: {dev} ===", flush=True)

    ds = json.loads(TAU_DATA_PATH.read_text())
    waves = ds["waves"]
    w6 = ds["wave6_policy_v2"]
    human_items = ds["human_messy_test"]

    cache: Dict[str, Any] = (
        json.loads(TAU_7B_CACHE_PATH.read_text())
        if TAU_7B_CACHE_PATH.exists()
        else {
            "benchmark": ds["benchmark"],
            "day0_waves": {},
            "final_all6_waves": {},
            "human_messy_test": None,
            "wave6_policy_v2": None,
            "live_b1_7b_e2e_ms": None,
        }
    )

    # Precompute frozen 0.5B embeddings for doc EXAMPLE CENTROIDS & queries (~2s)
    # Using example-query centroids (from the 3 User: doc examples per wave) gives strong
    # query-to-doc recall across same-domain retail tools without any label leakage!
    doc_texts_v1 = [w["docs"] for w in waves]
    doc_texts_v2 = [w6["docs_v2"]] + [w["docs"] for w in waves[1:]]
    doc_ex_lists_v1 = [
        [ln.replace("User:", "").strip() for ln in doc.splitlines() if ln.strip().startswith("User:")]
        for doc in doc_texts_v1
    ]
    doc_ex_w6_v2 = [ln.replace("User:", "").strip() for ln in w6["docs_v2"].splitlines() if ln.strip().startswith("User:")]

    all_texts: List[str] = []
    offsets: Dict[str, Tuple[int, int]] = {}

    def _reg(key: str, qs: List[str]) -> None:
        s = len(all_texts)
        all_texts.extend(qs)
        offsets[key] = (s, len(all_texts))

    for wid in range(6):
        _reg(f"doc_ex_{wid}", doc_ex_lists_v1[wid])
    _reg("doc_ex_w6_v2", doc_ex_w6_v2)
    for w in waves:
        _reg(f"w{w['wave_id']}_tr", [x["query"] for x in w["train"]])
        _reg(f"w{w['wave_id']}_te", [x["query"] for x in w["test"]])
    _reg("human", [x["query"] for x in human_items])
    _reg("w6_tr", [x["query"] for x in w6["train"]])
    _reg("w6_ev", [x["query"] for x in w6["eval"]])

    all_embs = compute_05b_embeddings(all_texts, dev)

    def _get_embs(key: str) -> torch.Tensor:
        s, e = offsets[key]
        return all_embs[s:e]

    doc_embs_v1 = torch.cat(
        [F.normalize(_get_embs(f"doc_ex_{wid}").mean(dim=0, keepdim=True), dim=-1) for wid in range(6)],
        dim=0,
    )
    doc_emb_w6_v2 = F.normalize(_get_embs("doc_ex_w6_v2").mean(dim=0, keepdim=True), dim=-1)
    doc_embs_v2 = torch.cat([doc_emb_w6_v2, doc_embs_v1[1:]], dim=0)

    tok7 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
    if tok7.pad_token is None:
        tok7.pad_token = tok7.eos_token
    tok7.padding_side = "left"
    model7 = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, local_files_only=True
    ).to(dev)
    model7.eval()

    def _save() -> None:
        TAU_7B_CACHE_PATH.write_text(json.dumps(cache, indent=2))

    def _run_wave(wid: int) -> None:
        w = waves[wid]
        wkey = str(wid)
        bs = WAVE_BATCH_SIZE[wid]
        mnt = WAVE_MAX_NEW_TOKENS[wid]
        if wkey not in cache["day0_waves"]:
            t0 = time.perf_counter()
            active_docs = doc_texts_v1[: wid + 1]
            active_embs = doc_embs_v1[: wid + 1]
            top_k = min(3, wid + 1)

            tr_docs = retrieve_top_k_docs(_get_embs(f"w{wid}_tr"), active_embs, active_docs, top_k=top_k)
            te_docs = retrieve_top_k_docs(_get_embs(f"w{wid}_te"), active_embs, active_docs, top_k=top_k)

            tr_prompts = [build_tau_7b_prompt(tok7, d, x["query"], x["db_context"]) for d, x in zip(tr_docs, w["train"])]
            te_prompts = [build_tau_7b_prompt(tok7, d, x["query"], x["db_context"]) for d, x in zip(te_docs, w["test"])]

            tr_preds, tr_lens = generate_batch_7b_raw(model7, tok7, tr_prompts, dev, batch_size=bs, max_new_tokens=mnt, tag=f"W{wid}-tr")
            te_preds, te_lens = generate_batch_7b_raw(model7, tok7, te_prompts, dev, batch_size=bs, max_new_tokens=mnt, tag=f"W{wid}-d0")

            tr_stats = summarize_preds(tr_preds, w["train"], "v1")
            te_stats = summarize_preds(te_preds, w["test"], "v1")
            dt = time.perf_counter() - t0
            cache["day0_waves"][wkey] = {
                "tool": w["tool"],
                "train_preds": tr_preds,
                "train_stats": tr_stats,
                "test_preds": te_preds,
                "test_stats": te_stats,
                "avg_prompt_tokens": round(sum(tr_lens + te_lens) / max(1, len(tr_lens + te_lens)), 1),
                "elapsed_sec": round(dt, 1),
            }
            if wid == 5:
                cache["final_all6_waves"][wkey] = {
                    "tool": w["tool"],
                    "test_preds": te_preds,
                    "test_stats": te_stats,
                }
            _save()
            print(
                f"  [Day0 W{wid} {w['tool']:<30}] ({dt:5.1f}s) | "
                f"Train DB-Hash={tr_stats['db_hash_acc_pct']:5.1f}% (ExecOK={tr_stats['executor_ok_pct']:5.1f}%, Quar={tr_stats['quarantined_count']:2d}/{tr_stats['n']}) | "
                f"Day0-Test DB-Hash={te_stats['db_hash_acc_pct']:5.1f}% (avg_tok={cache['day0_waves'][wkey]['avg_prompt_tokens']})",
                flush=True,
            )

        if wkey not in cache["final_all6_waves"]:
            t0 = time.perf_counter()
            te_docs = retrieve_top_k_docs(_get_embs(f"w{wid}_te"), doc_embs_v1, doc_texts_v1, top_k=3)
            te_prompts = [build_tau_7b_prompt(tok7, d, x["query"], x["db_context"]) for d, x in zip(te_docs, w["test"])]
            te_preds, _ = generate_batch_7b_raw(model7, tok7, te_prompts, dev, batch_size=bs, max_new_tokens=mnt, tag=f"W{wid}-f6")
            te_stats = summarize_preds(te_preds, w["test"], "v1")
            cache["final_all6_waves"][wkey] = {
                "tool": w["tool"],
                "test_preds": te_preds,
                "test_stats": te_stats,
            }
            _save()
            print(
                f"  [Final6 W{wid} {w['tool']:<30}] ({time.perf_counter()-t0:4.1f}s) | "
                f"All6-Test DB-Hash={te_stats['db_hash_acc_pct']:5.1f}% (ExecOK={te_stats['executor_ok_pct']:5.1f}%)",
                flush=True,
            )

    for task in task_list:
        if task.startswith("w") and task[1:].isdigit():
            wid = int(task[1:])
            if wid == 6:
                if cache["wave6_policy_v2"] is None:
                    t0 = time.perf_counter()
                    tr_docs = retrieve_top_k_docs(_get_embs("w6_tr"), doc_embs_v2, doc_texts_v2, top_k=2)
                    ev_docs = retrieve_top_k_docs(_get_embs("w6_ev"), doc_embs_v2, doc_texts_v2, top_k=2)
                    tr_prompts = [build_tau_7b_prompt(tok7, d, x["query"], x["db_context"]) for d, x in zip(tr_docs, w6["train"])]
                    ev_prompts = [build_tau_7b_prompt(tok7, d, x["query"], x["db_context"]) for d, x in zip(ev_docs, w6["eval"])]
                    tr_preds, _ = generate_batch_7b_raw(model7, tok7, tr_prompts, dev, batch_size=4, max_new_tokens=72, tag="W6-tr")
                    ev_preds, _ = generate_batch_7b_raw(model7, tok7, ev_prompts, dev, batch_size=4, max_new_tokens=72, tag="W6-ev")
                    tr_stats = summarize_preds(tr_preds, w6["train"], "v2")
                    ev_stats = summarize_preds(ev_preds, w6["eval"], "v2")
                    cache["wave6_policy_v2"] = {
                        "train_preds": tr_preds,
                        "train_stats": tr_stats,
                        "eval_preds": ev_preds,
                        "eval_stats": ev_stats,
                        "elapsed_sec": round(time.perf_counter() - t0, 1),
                    }
                    _save()
                    print(
                        f"  [Wave-6 Policy-v2 (36 tr / 24 ev)] ({time.perf_counter()-t0:5.1f}s) | "
                        f"Train DB-Hash={tr_stats['db_hash_acc_pct']:5.1f}% (Quar={tr_stats['quarantined_count']}/{tr_stats['n']}) | "
                        f"Eval DB-Hash={ev_stats['db_hash_acc_pct']:5.1f}% (ExecOK={ev_stats['executor_ok_pct']:5.1f}%)",
                        flush=True,
                    )
            else:
                _run_wave(wid)
        elif task == "human":
            if cache["human_messy_test"] is None:
                t0 = time.perf_counter()
                h_docs = retrieve_top_k_docs(_get_embs("human"), doc_embs_v1, doc_texts_v1, top_k=3)
                h_prompts = [build_tau_7b_prompt(tok7, d, x["query"], x["db_context"]) for d, x in zip(h_docs, human_items)]
                h_preds, h_lens = generate_batch_7b_raw(model7, tok7, h_prompts, dev, batch_size=2, max_new_tokens=135, tag="Human")
                h_stats = summarize_preds(h_preds, human_items, "v1")
                cache["human_messy_test"] = {
                    "preds": h_preds,
                    "stats": h_stats,
                    "avg_prompt_tokens": round(sum(h_lens) / max(1, len(h_lens)), 1),
                    "elapsed_sec": round(time.perf_counter() - t0, 1),
                }
                _save()
                print(
                    f"  [Human Messy Transfer ({len(human_items)} TASKS_DEV+TEST)] ({time.perf_counter()-t0:5.1f}s) | "
                    f"7B+RAG DB-Hash={h_stats['db_hash_acc_pct']:5.1f}% (ExecOK={h_stats['executor_ok_pct']:5.1f}%)",
                    flush=True,
                )
        elif task == "liveb1":
            if cache["live_b1_7b_e2e_ms"] is None:
                print("[Live B=1] Measuring sequential 7B+RAG E2E latency (12 queries: 2 per wave)...", flush=True)
                lat_ms = []
                w0x = waves[0]["test"][0]
                wp = build_tau_7b_prompt(tok7, [doc_texts_v1[0], doc_texts_v1[1]], w0x["query"], w0x["db_context"])
                _ = generate_batch_7b_raw(model7, tok7, [wp], dev, batch_size=1, max_new_tokens=60)
                if dev.type == "mps":
                    torch.mps.synchronize()
                for wid in range(6):
                    for idx_q in range(2):
                        item = waves[wid]["test"][idx_q]
                        t0 = time.perf_counter()
                        docs_q = retrieve_top_k_docs(_get_embs(f"w{wid}_te")[idx_q : idx_q + 1], doc_embs_v1, doc_texts_v1, top_k=2)[0]
                        p_q = build_tau_7b_prompt(tok7, docs_q, item["query"], item["db_context"])
                        _ = generate_batch_7b_raw(model7, tok7, [p_q], dev, batch_size=1, max_new_tokens=WAVE_MAX_NEW_TOKENS[wid])
                        if dev.type == "mps":
                            torch.mps.synchronize()
                        lat_ms.append((time.perf_counter() - t0) * 1000.0)
                cache["live_b1_7b_e2e_ms"] = round(sum(lat_ms) / len(lat_ms), 1)
                cache["live_b1_7b_samples_ms"] = [round(x, 1) for x in lat_ms]
                _save()
                print(f"  Measured live B=1 7B+RAG E2E latency: mean={cache['live_b1_7b_e2e_ms']:.1f} ms", flush=True)

    print(f"=== Completed tasks={task_list} in {time.perf_counter()-t_global:.1f}s -> {TAU_7B_CACHE_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
