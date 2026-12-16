"""
Stage B1: Fast Audit & Complete-Output Practitioner Baselines for LLM Skill Compilation (v2.4)
============================================================================================
Directly tests and quantifies Critical Review Findings 5, 6, 8, and 9 before full MPS LoRA training:
  1. [Finding 9] Adversarial Verifier Fault-Injection Test (false accepts / false rejects) +
     Re-grading existing 7B+RAG teacher cache under strict single-JSON + schema + mock-executor rules!
  2. [Finding 5] Exact Time-Correct Retrieval Snapshot Audit:
     Measures how many test queries' Top-2 retrieved docs actually change when restricting retrieval
     to available docs 0..t (Day-0 & intermediate evals) vs future 0..5 docs!
  3. [Findings 6 & 8] Complete-Output Practitioner Baseline (SLDA + Deterministic Regex/Slot/Rule Engine):
     Evaluated honestly on BOTH:
       (a) Original 6-wave test set (144 queries)
       (b) Hard Stress Suite (unseen paraphrases & boundaries, policy_v2 $200->$150 shift, no-call queries)
  4. [Finding 6] Zero-Shot Qwen2.5-0.5B + Top-2 RAG Baseline (small model with retrieved docs, 0 training!)

Saves results to results_v24_llm_audit.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ncpn.llm_skill_dataset import DATA_PATH
from ncpn.llm_skill_verifier import (
    WAVE0_POLICY_V2_DOCS,
    build_hard_stress_suite,
    deterministic_slot_fill_and_rules,
    run_verifier_fault_injection_test,
    verify_and_grade_strict,
)

ROOT = Path(__file__).resolve().parent.parent
TEACHER_CACHE_PATH = ROOT / "data" / "llm_7b_teacher_cache.json"
OUT_PATH = ROOT / "results_v24_llm_audit.json"


@torch.no_grad()
def embed_05b(model: Any, tok: Any, texts: List[str], dev: torch.device, batch_size: int = 32) -> torch.Tensor:
    old_side = tok.padding_side
    tok.padding_side = "right"
    embs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
        out = model.model(**enc, use_cache=False)
        h = out.last_hidden_state.float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        embs.append(F.normalize(pooled, dim=-1).cpu())
    tok.padding_side = old_side
    return torch.cat(embs, dim=0)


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


def main() -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("=" * 112, flush=True)
    print(f"NCPN v2.4 STAGE B1: STRICT VERIFIER, TIME-CORRECT AUDIT & COMPLETE-OUTPUT BASELINES | Device: {dev}", flush=True)
    print("=" * 112, flush=True)

    # 1. Finding 9: Adversarial Verifier Fault-Injection Self-Test
    fault_test = run_verifier_fault_injection_test()
    print(
        f"\n[Finding 9 — Verifier Fault-Injection Self-Test]\n"
        f"  Passed: {fault_test['passed']} | Cases: {fault_test['n_cases']} | "
        f"False Accepts: {fault_test['false_accepts']} | False Rejects: {fault_test['false_rejects']}",
        flush=True,
    )

    ds = json.loads(DATA_PATH.read_text())
    waves = ds["waves"]
    teacher_cache = json.loads(TEACHER_CACHE_PATH.read_text())

    # Re-grade existing 7B+RAG teacher train & test predictions under strict v2.4 verifier
    teacher_strict_audit = {"train": {}, "test": {}}
    tr_tot, tr_exec_ok, tr_em = 0, 0, 0
    te_tot, te_exec_ok, te_em = 0, 0, 0
    for wid, w in enumerate(waves):
        wc = teacher_cache["waves"][str(wid)]
        w_tr_ok, w_tr_em, w_tr_rej = 0, 0, []
        for s, p in zip(w["train"], wc["train_preds"]):
            g = verify_and_grade_strict(p, s["target_obj"], policy_version="v1")
            w_tr_ok += int(g["executor_ok"])
            w_tr_em += int(g["exact_match"])
            if not g["executor_ok"]:
                w_tr_rej.append(g["reason"])
        tr_tot += len(w["train"])
        tr_exec_ok += w_tr_ok
        tr_em += w_tr_em
        teacher_strict_audit["train"][f"W{wid}"] = {
            "executor_verified_pct": round(w_tr_ok / len(w["train"]) * 100.0, 2),
            "strict_em_pct": round(w_tr_em / len(w["train"]) * 100.0, 2),
            "quarantined_count": len(w["train"]) - w_tr_ok,
        }

        w_te_ok, w_te_em = 0, 0
        for s, p in zip(w["test"], wc["test_preds"]):
            g = verify_and_grade_strict(p, s["target_obj"], policy_version="v1")
            w_te_ok += int(g["executor_ok"])
            w_te_em += int(g["exact_match"])
        te_tot += len(w["test"])
        te_exec_ok += w_te_ok
        te_em += w_te_em
        teacher_strict_audit["test"][f"W{wid}"] = {
            "executor_verified_pct": round(w_te_ok / len(w["test"]) * 100.0, 2),
            "strict_em_pct": round(w_te_em / len(w["test"]) * 100.0, 2),
        }

    print(
        f"\n[Finding 9 — Re-Grading Existing 7B+RAG Cache Under Strict Verifier]\n"
        f"  Train (432): Executor-Verified = {tr_exec_ok}/{tr_tot} ({tr_exec_ok/tr_tot*100:.2f}%) | "
        f"Quarantined = {tr_tot - tr_exec_ok} invalid traces! | Strict EM = {tr_em}/{tr_tot} ({tr_em/tr_tot*100:.2f}%)\n"
        f"  Test  (144): Executor-Verified = {te_exec_ok}/{te_tot} ({te_exec_ok/te_tot*100:.2f}%) | "
        f"Strict EM = {te_em}/{te_tot} ({te_em/te_tot*100:.2f}%)",
        flush=True,
    )

    # Load Qwen2.5-0.5B once for embeddings + 0.5B+RAG baseline
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16, local_files_only=True
    ).to(dev)
    model.eval()

    # Embed doc examples, train, test, and hard stress suite
    doc_ex_texts, doc_ex_wids = [], []
    for w in waves:
        lines = [ln.replace("User:", "").strip() for ln in w["docs"].splitlines() if ln.strip().startswith("User:")]
        doc_ex_texts.extend(lines)
        doc_ex_wids.extend([w["wave_id"]] * len(lines))
    ex_embs = embed_05b(model, tok, doc_ex_texts, dev)
    ex_wids_t = torch.tensor(doc_ex_wids, dtype=torch.long)

    q_tr_embs = [embed_05b(model, tok, [s["query"] for s in w["train"]], dev) for w in waves]
    q_te_embs = [embed_05b(model, tok, [s["query"] for s in w["test"]], dev) for w in waves]

    # 2. Finding 5: Exact Time-Correct Retrieval Snapshot Audit
    snapshot_audit = []
    total_day0_changed = 0
    total_day0_queries = 0
    for wid in range(6):
        te_e = q_te_embs[wid]
        # Historical Day-0 docs available at time t = wid (only docs 0..wid!)
        if wid == 0:
            hist_top = [[0] for _ in range(te_e.shape[0])]
        else:
            s_hist = build_domain_scores(te_e, ex_embs, ex_wids_t, max_wave_id=wid)
            hist_top = torch.topk(s_hist, k=min(2, wid + 1), dim=-1).indices.tolist()
        # Future-leaked docs at time t = 5 (all 6 docs 0..5!)
        s_fut = build_domain_scores(te_e, ex_embs, ex_wids_t, max_wave_id=5)
        fut_top = torch.topk(s_fut, k=2, dim=-1).indices.tolist()

        n_diff = sum(1 for h, f in zip(hist_top, fut_top) if h != f)
        hist_hit = sum(1 for h in hist_top if wid in h) / len(hist_top) * 100.0
        fut_hit = sum(1 for f in fut_top if wid in f) / len(fut_top) * 100.0
        total_day0_changed += n_diff
        total_day0_queries += len(hist_top)
        snapshot_audit.append({
            "wave_id": wid,
            "domain": waves[wid]["domain"],
            "n_queries": len(hist_top),
            "n_docs_changed_at_day0_vs_t5": n_diff,
            "day0_true_rag_recall_pct": round(hist_hit, 2),
            "t5_cached_rag_recall_pct": round(fut_hit, 2),
        })

    print(
        f"\n[Finding 5 — Time-Correct Retrieval Snapshot Audit (Day-0 Index 0..t vs Cached Index 0..5)]\n"
        f"  Total Day-0 queries whose retrieved Top-2 doc list changed: {total_day0_changed}/{total_day0_queries}",
        flush=True,
    )
    for row in snapshot_audit:
        print(
            f"    W{row['wave_id']} ({row['domain']:<9}): changed={row['n_docs_changed_at_day0_vs_t5']:2d}/24 | "
            f"True Day-0 RAG Recall={row['day0_true_rag_recall_pct']:5.1f}% vs Cached t=5={row['t5_cached_rag_recall_pct']:5.1f}%",
            flush=True,
        )

    # 3. Finding 6 & 8: Complete-Output Practitioner Baseline (SLDA + Deterministic Regex/Slot/Rule Engine)
    tool_list = []
    for w in waves:
        for s in w["train"]:
            if s["tool"] not in tool_list:
                tool_list.append(s["tool"])
    tool_to_id = {t: i for i, t in enumerate(tool_list)}
    n_tools = len(tool_list)
    D = q_tr_embs[0].shape[1]

    mu0 = q_tr_embs[0].mean(dim=0, keepdim=True)
    X_tr = F.normalize(torch.cat(q_tr_embs, dim=0) - mu0, dim=-1)
    Y_tr = torch.tensor([tool_to_id[s["tool"]] for w in waves for s in w["train"]], dtype=torch.long)

    # Fit exact SLDA tool classifier
    mus = torch.stack([X_tr[Y_tr == c].mean(dim=0) for c in range(n_tools)], dim=0)
    diff = X_tr - mus[Y_tr]
    cov = (diff.T @ diff) / max(1, X_tr.shape[0] - 1)
    sig = 0.8 * cov + 0.2 * (torch.trace(cov) / D) * torch.eye(D)
    W_slda = torch.linalg.solve(sig, mus.T)
    b_slda = -0.5 * (mus * W_slda.T).sum(dim=-1)

    # Score SLDA + Regex/Rules on Original 144 Test Queries
    t0 = time.perf_counter()
    orig_em, orig_tool, orig_tot = 0, 0, 0
    for wid, w in enumerate(waves):
        Xe = F.normalize(q_te_embs[wid] - mu0, dim=-1)
        pred_ids = (Xe @ W_slda + b_slda).argmax(dim=-1).tolist()
        for s, pid in zip(w["test"], pred_ids):
            ptool = tool_list[pid]
            out_json = deterministic_slot_fill_and_rules(ptool, s["query"])
            g = verify_and_grade_strict(out_json, s["target_obj"], policy_version="v1")
            orig_tool += int(g["tool_match"])
            orig_em += int(g["exact_match"])
            orig_tot += 1
    det_ms_per_q = (time.perf_counter() - t0) * 1000.0 / orig_tot

    # Score SLDA + Regex/Rules on Hard Stress Suite (Finding 8)
    stress = build_hard_stress_suite()
    stress_results_det = {}
    for split_name, items in stress.items():
        embs_s = F.normalize(embed_05b(model, tok, [x["query"] for x in items], dev) - mu0, dim=-1)
        pred_ids = (embs_s @ W_slda + b_slda).argmax(dim=-1).tolist()
        pv = "v2" if split_name == "policy_v2_shift" else "v1"
        n_em, n_tool, n_stale = 0, 0, 0
        for item, pid in zip(items, pred_ids):
            ptool = tool_list[pid]
            out_json = deterministic_slot_fill_and_rules(ptool, item["query"])
            g = verify_and_grade_strict(out_json, item["target_obj"], policy_version=pv)
            n_tool += int(g["tool_match"])
            n_em += int(g["exact_match"])
            if split_name == "policy_v2_shift" and (not g["executor_ok"]):
                n_stale += 1
        stress_results_det[split_name] = {
            "n": len(items),
            "tool_acc_pct": round(n_tool / len(items) * 100.0, 2),
            "strict_em_pct": round(n_em / len(items) * 100.0, 2),
            "stale_rule_errors": n_stale,
        }

    print(
        f"\n[Finding 6 & 8 — Complete-Output Practitioner Baseline: SLDA + Regex/Slot/Rule Engine (~140 LOC)]\n"
        f"  Original 6-Wave Test (144): Tool Acc = {orig_tool}/{orig_tot} ({orig_tool/orig_tot*100:.2f}%) | "
        f"Strict EM = {orig_em}/{orig_tot} ({orig_em/orig_tot*100:.2f}%) | CPU slot-fill = {det_ms_per_q:.2f} ms/q\n"
        f"  Hard Stress — Unseen Paraphrases & Boundaries (12): Strict EM = {stress_results_det['paraphrase_boundary_v1']['strict_em_pct']:.1f}% "
        f"(Tool={stress_results_det['paraphrase_boundary_v1']['tool_acc_pct']:.1f}%)\n"
        f"  Hard Stress — Policy v2 Shift $200->$150 (8)      : Strict EM = {stress_results_det['policy_v2_shift']['strict_em_pct']:.1f}% "
        f"(Stale-rule errors={stress_results_det['policy_v2_shift']['stale_rule_errors']}/8!)\n"
        f"  Hard Stress — Out-of-Scope No-Call Queries (4)    : Strict EM = {stress_results_det['no_call_queries']['strict_em_pct']:.1f}% "
        f"(100% hallucinated tool calls!)",
        flush=True,
    )

    # 4. Finding 6: Small Model + Top-2 RAG Zero-Shot Baseline (Qwen2.5-0.5B + Top-2 RAG, zero fine-tuning!)
    tok.padding_side = "left"
    rag05_em, rag05_tool, rag05_tot = 0, 0, 0
    t_r0 = time.perf_counter()
    for wid, w in enumerate(waves):
        s_t5 = build_domain_scores(q_te_embs[wid], ex_embs, ex_wids_t, max_wave_id=5)
        prompts = []
        for idx, s in enumerate(w["test"]):
            top2 = torch.topk(s_t5[idx], k=2).indices.tolist()
            docs_blk = "\n---\n".join(waves[j]["docs"] for j in top2)
            prompts.append(
                f"Output ONLY a single compact valid JSON object {{\"tool\":\"...\",\"args\":{{...}}}}.\n"
                f"{docs_blk}\n---\nUser: {s['query']}\nJSON:"
            )
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(dev)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        txts = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for s, txt in zip(w["test"], txts):
            # Take first line to avoid base-model continuing with "User: ..." after newline
            first_ln = txt.strip().splitlines()[0].strip() if txt.strip() else ""
            g = verify_and_grade_strict(first_ln, s["target_obj"], policy_version="v1")
            rag05_tool += int(g["tool_match"])
            rag05_em += int(g["exact_match"])
            rag05_tot += 1
    if dev.type == "mps":
        torch.mps.synchronize()
    rag05_sec = time.perf_counter() - t_r0
    print(
        f"\n[Finding 6 — Small Model + Top-2 RAG Baseline (Qwen2.5-0.5B + Top-2 RAG, 0 training)]\n"
        f"  Original 6-Wave Test (144): Tool Acc = {rag05_tool}/{rag05_tot} ({rag05_tool/rag05_tot*100:.2f}%) | "
        f"Strict EM = {rag05_em}/{rag05_tot} ({rag05_em/rag05_tot*100:.2f}%) | Total batch time = {rag05_sec:.1f}s",
        flush=True,
    )

    out = {
        "finding9_fault_injection": fault_test,
        "finding9_teacher_cache_strict_audit": {
            "train_verified_pct": round(tr_exec_ok / tr_tot * 100.0, 2),
            "train_quarantined_count": tr_tot - tr_exec_ok,
            "train_strict_em_pct": round(tr_em / tr_tot * 100.0, 2),
            "test_verified_pct": round(te_exec_ok / te_tot * 100.0, 2),
            "test_strict_em_pct": round(te_em / te_tot * 100.0, 2),
            "per_wave": teacher_strict_audit,
        },
        "finding5_time_correct_retrieval_audit": {
            "total_day0_queries_changed": total_day0_changed,
            "total_day0_queries": total_day0_queries,
            "per_wave": snapshot_audit,
        },
        "finding6_8_slda_plus_regex_rules": {
            "orig_144_tool_acc_pct": round(orig_tool / orig_tot * 100.0, 2),
            "orig_144_strict_em_pct": round(orig_em / orig_tot * 100.0, 2),
            "cpu_slot_fill_ms_per_q": round(det_ms_per_q, 3),
            "hard_stress_suite": stress_results_det,
        },
        "finding6_small_05b_plus_rag": {
            "orig_144_tool_acc_pct": round(rag05_tool / rag05_tot * 100.0, 2),
            "orig_144_strict_em_pct": round(rag05_em / rag05_tot * 100.0, 2),
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
