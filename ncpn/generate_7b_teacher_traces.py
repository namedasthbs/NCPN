"""
Stage 1: Real Qwen2.5-7B-Instruct + RAG Slow Reasoning Teacher Cache (MPS)
===========================================================================
Runs REAL Qwen2.5-7B-Instruct on Apple Silicon MPS with real cosine RAG retrieval
(Top-2 domain API docs retrieved via frozen Qwen2.5-0.5B embeddings — ZERO Task-ID oracle!)
to generate:
  1. Real Day-0 Slow Reasoning answers on all 144 unseen test queries (6 waves x 24)
  2. Real waking Slow Teacher trajectories on all 432 train queries (6 waves x 72)
     used by NCPN-LLM during Offline Sleep Compilation (strictly teacher-distilled:
     0.5B NEVER sees ground-truth labels during compilation, only 7B+RAG outputs!).
  3. Exact single-query (B=1) wall-clock latency & prompt token counts of 7B+RAG on MPS.

Checkpoints incrementally to data/llm_7b_teacher_cache.json after every wave!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ncpn.llm_skill_dataset import DATA_PATH, extract_first_json, grade_prediction

ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / "data" / "llm_7b_teacher_cache.json"


def build_7b_prompt(tokenizer: Any, retrieved_docs: List[str], query: str) -> str:
    docs_block = "\n---\n".join(retrieved_docs)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise enterprise API router. Read the API documentation and business rules carefully, "
                "then output ONLY a single compact valid JSON object of the form {\"tool\":\"...\",\"args\":{...}} "
                "with no markdown, no code fences, and no explanation."
            ),
        },
        {
            "role": "user",
            "content": f"{docs_block}\n---\nUser: {query}\nJSON:",
        },
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def compute_05b_embeddings(texts: List[str], dev: torch.device, batch_size: int = 32) -> torch.Tensor:
    """Compute frozen Qwen2.5-0.5B mean-pooled last-hidden embeddings for real RAG doc retrieval."""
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
        h = out.last_hidden_state.float()  # (B, L, D)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        embs.append(F.normalize(pooled, dim=-1).cpu())

    del model
    if dev.type == "mps":
        torch.mps.empty_cache()
    return torch.cat(embs, dim=0)


@torch.no_grad()
def generate_batch_7b(
    model: Any,
    tokenizer: Any,
    prompts: List[str],
    dev: torch.device,
    batch_size: int = 12,
    max_new_tokens: int = 60,
) -> Tuple[List[str], List[int]]:
    outputs: List[str] = []
    prompt_lens: List[int] = []
    for i in range(0, len(prompts), batch_size):
        sub = prompts[i : i + batch_size]
        enc = tokenizer(sub, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(dev)
        in_len = enc["input_ids"].shape[1]
        for row_m in enc["attention_mask"]:
            prompt_lens.append(int(row_m.sum().item()))
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_toks = gen[:, in_len:]
        texts = tokenizer.batch_decode(new_toks, skip_special_tokens=True)
        for txt in texts:
            ok, obj = extract_first_json(txt)
            outputs.append(json.dumps(obj, separators=(",", ":")) if ok else txt.strip())
    return outputs, prompt_lens


def main() -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Stage 1] Device: {dev}", flush=True)

    ds = json.loads(DATA_PATH.read_text())
    waves = ds["waves"]

    state = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "rag_top_k_docs": 2,
        "waves": {},
        "b1_latency_ms": None,
        "avg_prompt_tokens": None,
    }

    # Check if all 6 waves are already cached
    if len(state["waves"]) == len(waves) and state["b1_latency_ms"] is not None:
        print("[Stage 1] All 6 waves already cached!", flush=True)
        return

    # Step 1: Compute frozen 0.5B embeddings for doc example queries + dataset queries for real RAG retrieval!
    print("[Stage 1] Embedding API doc examples & queries with frozen Qwen2.5-0.5B for real RAG retrieval...", flush=True)
    doc_ex_texts: List[str] = []
    doc_ex_counts: List[int] = []
    for w in waves:
        lines = [ln.replace("User:", "").strip() for ln in w["docs"].splitlines() if ln.strip().startswith("User:")]
        doc_ex_texts.extend(lines)
        doc_ex_counts.append(len(lines))

    all_q_texts = []
    for w in waves:
        for s in w["train"]:
            all_q_texts.append(s["query"])
        for s in w["test"]:
            all_q_texts.append(s["query"])

    all_embs = compute_05b_embeddings(doc_ex_texts + all_q_texts, dev=dev, batch_size=32)
    # Apply online centering using doc examples (or Task 0) to remove causal-LM anisotropy cone!
    n_doc_ex = len(doc_ex_texts)
    ex_embs = all_embs[:n_doc_ex]
    q_embs = all_embs[n_doc_ex:]

    # Online centering using ALL seen doc examples (strictly zero future leakage, and no Wave 0 self-collapse!)
    ex_wave_ids = []
    for wid_i, cnt in enumerate(doc_ex_counts):
        ex_wave_ids.extend([wid_i] * cnt)
    ex_wave_ids_t = torch.tensor(ex_wave_ids, dtype=torch.long)

    def domain_scores(query_embs: torch.Tensor, max_wave_id: int) -> torch.Tensor:
        """Max cosine similarity to each domain's 3 documented example queries (0..max_wave_id)."""
        n_dom = max_wave_id + 1
        seen_ex_mask = ex_wave_ids_t < n_dom
        seen_ex = ex_embs[seen_ex_mask]
        if n_dom >= 2:
            mu_seen = seen_ex.mean(dim=0, keepdim=True)
            ex_c = F.normalize(seen_ex - mu_seen, dim=-1)
            q_c = F.normalize(query_embs - mu_seen, dim=-1)
        else:
            ex_c = F.normalize(seen_ex, dim=-1)
            q_c = F.normalize(query_embs, dim=-1)
        sims_ex = q_c @ ex_c.T  # (N, 3*n_dom)
        seen_wids = ex_wave_ids_t[seen_ex_mask]
        scores = torch.full((query_embs.shape[0], n_dom), -1e9)
        for d in range(n_dom):
            m = seen_wids == d
            scores[:, d] = sims_ex[:, m].max(dim=-1).values
        return scores

    # Slice back per wave
    ptr = 0
    wave_q_embs: Dict[int, Dict[str, torch.Tensor]] = {}
    for w in waves:
        ntr, nte = len(w["train"]), len(w["test"])
        wave_q_embs[w["wave_id"]] = {
            "train": q_embs[ptr : ptr + ntr],
            "test": q_embs[ptr + ntr : ptr + ntr + nte],
        }
        ptr += ntr + nte

    # Compute Task-0 centered doc prototypes using train centroids (and doc text embeddings) for real RAG
    # Note: strictly zero leakage — at wave t, retrieval only indexes docs 0..t!
    # For test queries evaluated at the end (all 6 domains present), retrieval indexes all 6 docs (hardest zero-oracle RAG!).
    doc_sims_test = []
    for w in waves:
        wid = w["wave_id"]
        te_e = wave_q_embs[wid]["test"]
        # Retrieve Top-2 docs among ALL 6 domain docs via max-example cosine sim (strictly zero task-ID oracle!)
        sims = domain_scores(te_e, len(waves) - 1)  # (24, 6)
        top2 = torch.topk(sims, k=2, dim=-1).indices
        hit = (top2 == wid).any(dim=-1).float().mean().item() * 100.0
        doc_sims_test.append((wid, hit))
    print(f"[Stage 1] Real Top-2 RAG Doc Recall across all 6 domains (zero oracle): " +
          ", ".join(f"W{w}:{h:.0f}%" for w, h in doc_sims_test), flush=True)

    # Step 2: Load Qwen2.5-7B-Instruct ONCE on MPS
    t_load = time.perf_counter()
    tok7 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
    if tok7.pad_token is None:
        tok7.pad_token = tok7.eos_token
    tok7.padding_side = "left"
    m7 = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, local_files_only=True
    ).to(dev)
    m7.eval()
    print(f"[Stage 1] Loaded Qwen2.5-7B-Instruct on {dev} in {time.perf_counter()-t_load:.1f}s", flush=True)

    # Step 3: Measure exact B=1 wall-clock latency of 7B+RAG (Top-2 docs) on MPS
    if state["b1_latency_ms"] is None:
        sample_docs = [waves[0]["docs"], waves[1]["docs"]]
        sample_p = build_7b_prompt(tok7, sample_docs, waves[0]["test"][0]["query"])
        enc1 = tok7(sample_p, return_tensors="pt").to(dev)
        with torch.no_grad():
            _ = m7.generate(**enc1, max_new_tokens=48, do_sample=False, pad_token_id=tok7.pad_token_id)
            if dev.type == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            for k_run in range(4):
                p_k = build_7b_prompt(tok7, [waves[k_run]["docs"], waves[(k_run + 1) % 6]["docs"]], waves[k_run]["test"][0]["query"])
                ek = tok7(p_k, return_tensors="pt").to(dev)
                _ = m7.generate(**ek, max_new_tokens=48, do_sample=False, pad_token_id=tok7.pad_token_id)
            if dev.type == "mps":
                torch.mps.synchronize()
            b1_ms = (time.perf_counter() - t0) * 1000.0 / 4.0
        state["b1_latency_ms"] = round(b1_ms, 1)
        print(f"[Stage 1] Measured B=1 Qwen2.5-7B-Instruct + Top-2 RAG Latency: {b1_ms:.1f} ms/query", flush=True)

    # Step 4: Generate & checkpoint real 7B+RAG outputs wave by wave
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--waves", type=str, default="0,1,2,3,4,5", help="Comma-separated wave IDs to process")
    ap.add_argument("--refresh-w0-test", action="store_true", help="Refresh only Wave 0 test preds with fixed RAG")
    ap.add_argument("--batch-size", type=int, default=24)
    args = ap.parse_args()
    target_wids = [int(x) for x in args.waves.split(",") if x.strip() != ""]

    all_prompt_lens = []
    for w in waves:
        wid = w["wave_id"]
        wkey = str(wid)
        if wid not in target_wids:
            if wkey in state["waves"]:
                all_prompt_lens.extend(state["waves"][wkey]["test_prompt_tokens"])
            continue

        if wkey in state["waves"] and not (wid == 0 and args.refresh_w0_test):
            print(f"  [CACHED] Wave {wid} ({w['domain']})", flush=True)
            all_prompt_lens.extend(state["waves"][wkey]["test_prompt_tokens"])
            continue

        t0 = time.perf_counter()
        # Test prompts: Top-2 retrieved docs from ALL 6 waves (strictly zero Task-ID oracle!)
        te_e = wave_q_embs[wid]["test"]
        sims_te = domain_scores(te_e, len(waves) - 1)
        te_prompts = []
        te_rag_hits = []
        for idx, s in enumerate(w["test"]):
            top_idx = torch.topk(sims_te[idx], k=2).indices.tolist()
            te_rag_hits.append(wid in top_idx)
            chosen_docs = [waves[j]["docs"] for j in top_idx]
            te_prompts.append(build_7b_prompt(tok7, chosen_docs, s["query"]))

        if wid == 0 and args.refresh_w0_test and wkey in state["waves"]:
            tr_preds = state["waves"][wkey]["train_preds"]
            tr_lens = state["waves"][wkey]["train_prompt_tokens"]
            tr_em = state["waves"][wkey]["train_exact_acc"]
        else:
            tr_e = wave_q_embs[wid]["train"]
            sims_tr = domain_scores(tr_e, wid)
            tr_prompts = []
            for idx, s in enumerate(w["train"]):
                if wid == 0:
                    chosen_docs = [waves[0]["docs"]]
                else:
                    top_idx = torch.topk(sims_tr[idx], k=min(2, wid + 1)).indices.tolist()
                    chosen_docs = [waves[j]["docs"] for j in top_idx]
                tr_prompts.append(build_7b_prompt(tok7, chosen_docs, s["query"]))
            tr_preds, tr_lens = generate_batch_7b(m7, tok7, tr_prompts, dev=dev, batch_size=args.batch_size, max_new_tokens=44)
            tr_grades = [grade_prediction(p, s["target_obj"]) for p, s in zip(tr_preds, w["train"])]
            tr_em = sum(g["exact_match"] for g in tr_grades) / len(tr_grades) * 100.0

        te_preds, te_lens = generate_batch_7b(m7, tok7, te_prompts, dev=dev, batch_size=args.batch_size, max_new_tokens=44)
        all_prompt_lens.extend(te_lens)

        te_grades = [grade_prediction(p, s["target_obj"]) for p, s in zip(te_preds, w["test"])]
        te_em = sum(g["exact_match"] for g in te_grades) / len(te_grades) * 100.0
        rag_rec = sum(te_rag_hits) / len(te_rag_hits) * 100.0

        state["waves"][wkey] = {
            "domain": w["domain"],
            "train_preds": tr_preds,
            "train_exact_acc": round(tr_em, 2),
            "train_prompt_tokens": tr_lens,
            "test_preds": te_preds,
            "test_exact_acc": round(te_em, 2),
            "test_tool_acc": round(sum(g["tool_match"] for g in te_grades) / len(te_grades) * 100.0, 2),
            "test_valid_json": round(sum(g["valid_json"] for g in te_grades) / len(te_grades) * 100.0, 2),
            "test_rag_top2_recall": round(rag_rec, 2),
            "test_prompt_tokens": te_lens,
        }
        state["avg_prompt_tokens"] = round(sum(all_prompt_lens) / max(1, len(all_prompt_lens)), 1)
        CACHE_PATH.write_text(json.dumps(state, indent=2))
        dt = time.perf_counter() - t0
        print(
            f"  [DONE {dt:5.1f}s] Wave {wid} ({w['domain']:<9}) | "
            f"7B+RAG Train EM: {tr_em:5.1f}% | Test EM: {te_em:5.1f}% | "
            f"RAG Top-2 Recall: {rag_rec:5.1f}% | Avg Prompt Toks: {sum(te_lens)/len(te_lens):.0f}",
            flush=True,
        )

    del m7
    if dev.type == "mps":
        torch.mps.empty_cache()

    cached_ids = [i for i in range(len(waves)) if str(i) in state["waves"]]
    mean_te = sum(state["waves"][str(i)]["test_exact_acc"] for i in cached_ids) / max(1, len(cached_ids))
    print(f"\n[Stage 1 PASS DONE — {len(cached_ids)}/{len(waves)} waves cached] 7B+RAG Mean Test EM: {mean_te:.2f}% | "
          f"B=1 Latency: {state['b1_latency_ms']:.1f} ms | Avg Prompt Tokens: {state['avg_prompt_tokens']:.0f}", flush=True)


if __name__ == "__main__":
    main()
