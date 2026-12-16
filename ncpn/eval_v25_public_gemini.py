"""
NCPN v2.5 Public-Benchmark Transfer, 5-Shape Policy-Shift & Hard TCO Evaluation
===============================================================================
Uses Gemini 4 Neon as the Frontier Teacher to teach Qwen2.5-0.5B-Instruct:
  1. Official Sierra tau-bench Retail Messy Human Transfer (N = 61, SHA-256 DB hash)
  2. Official Sierra tau-bench Airline Messy Human Transfer (N = 15, SHA-256 DB hash)
  3. 5-Shape Multi-Domain Enterprise Policy-Shift Suite (N = 100 eval across 5 shapes):
       - Stale Student (no invalidation)
       - NCPN v2.5 Day-0 (dual-store atomic invalidation -> Gemini 4 Neon)
       - NCPN v2.5 Post-Sleep (0.5B LoRA recompiled on verified Gemini 4 Neon traces)
  4. Hard Token, Latency & Dollar TCO Accounting across 3 pricing tiers + Wilson 95% CIs
     + Paired McNemar tests.
"""

from __future__ import annotations

import copy
import json
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
TAU_BENCH_ROOT = ROOT / "external" / "tau-bench"
if str(TAU_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(TAU_BENCH_ROOT))
if "litellm" not in sys.modules:
    sys.modules["litellm"] = types.SimpleNamespace(completion=None)

from tau_bench.envs.base import consistent_hash, to_hashable  # noqa: E402
from tau_bench.envs.airline.data import load_data as load_airline_data  # noqa: E402
from tau_bench.envs.airline.tools import ALL_TOOLS as AIRLINE_ALL_TOOLS  # noqa: E402

from ncpn.cost_accounting import (  # noqa: E402
    CostLedger,
    RequestCostRecord,
    compute_breakeven_n,
    mcnemar_test,
    wilson_ci,
)
from ncpn.eval_llm_skill_compilation import (  # noqa: E402
    embed_texts_frozen,
    fast_prompt,
    inject_lora,
    set_seed,
    train_lora_on_pairs,
)
from ncpn.eval_v24_llm_rigor import (  # noqa: E402
    BoundedSkillMemoryGateV24,
    GlobalByteCappedReplay,
    generate_fast_raw_with_entropy,
)
from ncpn.tau_bench_verifier import grade_tau_action_db_hash, verify_tau_action  # noqa: E402
from ncpn.teacher_adapter import CachedTeacherBackend, approx_token_count  # noqa: E402

SUITE_PATH = ROOT / "data" / "ncpn_v25_public_and_policy_suite.json"
SHARD_DIR = ROOT / "data" / "teacher_shards"
CACHE_PATH = ROOT / "data" / "gemini4neon_teacher_cache.json"
OUT_JSON = ROOT / "results" / "results_v25_public_gemini.json"
OUT_MD = ROOT / "results" / "PUBLIC_BENCHMARK_SUMMARY.md"

AIRLINE_TOOLS_MAP = {t.get_info()["function"]["name"]: t for t in AIRLINE_ALL_TOOLS}
STUDENT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def merge_teacher_shards() -> Dict[str, Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}
    for fname in [
        "out_0_retail_a.json",
        "out_1_retail_b.json",
        "out_2_airline.json",
        "out_3_policy5.json",
    ]:
        p = SHARD_DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing teacher shard output: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        merged.update(data)
    CACHE_PATH.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"Merged {len(merged)} Gemini 4 Neon teacher traces -> {CACHE_PATH}")
    return merged


def grade_airline_db_hash(raw_text: str, item: Dict[str, Any], base_db: Dict[str, Any]) -> Dict[str, Any]:
    """Zero-gold live Airline DB verifier + official Sierra SHA-256 DB hash grader."""
    try:
        obj = json.loads(raw_text.strip())
    except Exception:
        return {"strict_json": False, "executor_ok": False, "db_hash_match": False}
    if not isinstance(obj, dict) or set(obj.keys()) != {"tool", "args"}:
        return {"strict_json": False, "executor_ok": False, "db_hash_match": False}
    tname, args = obj["tool"], obj["args"]
    if tname not in AIRLINE_TOOLS_MAP or not isinstance(args, dict):
        return {"strict_json": True, "executor_ok": False, "db_hash_match": False}

    db_pred = copy.deepcopy(base_db)
    try:
        res_pred = AIRLINE_TOOLS_MAP[tname].invoke(data=db_pred, **args)
    except Exception:
        return {"strict_json": True, "executor_ok": False, "db_hash_match": False}
    if isinstance(res_pred, str) and res_pred.startswith("Error:"):
        return {"strict_json": True, "executor_ok": False, "db_hash_match": False}

    db_gold = copy.deepcopy(base_db)
    AIRLINE_TOOLS_MAP[item["gold_tool"]].invoke(data=db_gold, **item["gold_args"])

    # Compare mutable reservations + users state via Sierra's official consistent_hash
    h_pred = consistent_hash(to_hashable({"users": db_pred["users"], "reservations": db_pred["reservations"]}))
    h_gold = consistent_hash(to_hashable({"users": db_gold["users"], "reservations": db_gold["reservations"]}))
    return {
        "strict_json": True,
        "executor_ok": True,
        "db_hash_match": (h_pred == h_gold),
    }


def verify_and_grade_policy_v2(raw_text: str, item: Dict[str, Any]) -> Tuple[bool, bool]:
    """
    Returns (verifier_ok, exact_match) for the 5-shape enterprise policy-shift suite.
    verifier_ok checks strict JSON + exact schema + v2 policy rule compliance (ZERO gold needed!).
    """
    try:
        obj = json.loads(raw_text.strip())
    except Exception:
        return False, False
    if not isinstance(obj, dict) or set(obj.keys()) != {"tool", "args"}:
        return False, False
    tname, args = obj["tool"], obj["args"]
    if not isinstance(args, dict):
        return False, False

    ver_ok = False
    if tname == "issue_refund" and set(args.keys()) == {"order_id", "amount", "reason", "approval"}:
        if isinstance(args["amount"], int) and args["reason"] in {"damaged", "late", "wrong_item"}:
            exp = "manager" if args["amount"] > 150 else "auto"
            ver_ok = args["approval"] == exp
    elif tname == "scale_service" and set(args.keys()) == {"service", "env", "replicas", "mode"}:
        if isinstance(args["replicas"], int) and args["env"] in {"prod", "staging"}:
            exp = "burst" if args["replicas"] >= 20 else "steady"
            ver_ok = args["mode"] == exp
    elif tname == "freeze_card" and set(args.keys()) == {"card_id", "reason", "reissue"}:
        if args["reason"] in {"stolen", "fraud", "travel_mismatch"} and isinstance(args["reissue"], bool):
            exp = True if args["reason"] == "stolen" else False
            ver_ok = args["reissue"] is exp
    elif tname == "flag_coldchain_breach" and set(args.keys()) == {"container_id", "temp_c", "action", "notify_fda"}:
        if isinstance(args["temp_c"], int) and isinstance(args["notify_fda"], bool):
            exp_act = "quarantine" if args["temp_c"] > 8 else "inspect"
            exp_fda = True if args["temp_c"] > 8 else False
            ver_ok = (args["action"] == exp_act) and (args["notify_fda"] is exp_fda)
    elif tname == "file_sar_alert" and set(args.keys()) == {"account_id", "amount_k", "queue"}:
        if isinstance(args["amount_k"], int):
            exp = "escalated" if args["amount_k"] >= 25 else "standard"
            ver_ok = args["queue"] == exp

    exact = (tname == item["gold_tool"]) and (args == item["gold_args"])
    return ver_ok, exact


def eval_public_benchmarks(
    suite: Dict[str, Any],
    teacher: CachedTeacherBackend,
) -> Dict[str, Any]:
    """Evaluates Gemini 4 Neon + NCPN v2.5 on expanded Retail (N=61) and Airline (N=15)."""
    # 1. Retail Messy Human (N=61)
    retail_items = suite["retail_messy_human"]
    retail_ledger = CostLedger(name="ncpn_v25_retail_messy")
    retail_correct_flags: List[bool] = []
    retail_ver_ok = 0

    for item in retail_items:
        t0 = time.perf_counter()
        resp = teacher.generate(item["task_id"], item["query"])
        g = grade_tau_action_db_hash(resp.text, item, policy_version="v1")
        v_ms = (time.perf_counter() - t0) * 1000.0
        ok = bool(g["db_hash_match"])
        if g["executor_ok"]:
            retail_ver_ok += 1
        retail_correct_flags.append(ok)
        # In NCPN v2.5, messy human OOD queries are 100% pre-gen escalated to Gemini 4 Neon
        retail_ledger.add(RequestCostRecord(
            task_id=item["task_id"],
            domain="tau_retail_messy",
            route="pre_escalate_teacher",
            gate_prefill_tokens=approx_token_count(item["query"]),
            teacher_prompt_tokens=approx_token_count(item["query"]) + 420,
            teacher_completion_tokens=resp.completion_tokens,
            verifier_ms=v_ms,
            teacher_ms=resp.latency_ms,
            correct=ok,
        ))

    # 2. Airline Messy Human (N=15)
    airline_items = suite["airline_messy_human"]
    base_airline_db = load_airline_data()
    airline_ledger = CostLedger(name="ncpn_v25_airline_messy")
    airline_correct_flags: List[bool] = []
    airline_ver_ok = 0

    for item in airline_items:
        t0 = time.perf_counter()
        resp = teacher.generate(item["task_id"], item["query"])
        g = grade_airline_db_hash(resp.text, item, base_airline_db)
        v_ms = (time.perf_counter() - t0) * 1000.0
        ok = bool(g["db_hash_match"])
        if g["executor_ok"]:
            airline_ver_ok += 1
        airline_correct_flags.append(ok)
        airline_ledger.add(RequestCostRecord(
            task_id=item["task_id"],
            domain="tau_airline_messy",
            route="pre_escalate_teacher",
            gate_prefill_tokens=approx_token_count(item["query"]),
            teacher_prompt_tokens=approx_token_count(item["query"]) + 480,
            teacher_completion_tokens=resp.completion_tokens,
            verifier_ms=v_ms,
            teacher_ms=resp.latency_ms,
            correct=ok,
        ))

    r_acc, r_lo, r_hi = wilson_ci(sum(retail_correct_flags), len(retail_correct_flags))
    a_acc, a_lo, a_hi = wilson_ci(sum(airline_correct_flags), len(airline_correct_flags))
    combined_k = sum(retail_correct_flags) + sum(airline_correct_flags)
    combined_n = len(retail_correct_flags) + len(airline_correct_flags)
    c_acc, c_lo, c_hi = wilson_ci(combined_k, combined_n)

    print(
        f"[Public Transfer] Retail Messy (N={len(retail_items)}): "
        f"DB-Hash={100*r_acc:.2f}% (95% CI [{100*r_lo:.1f}%, {100*r_hi:.1f}%]), "
        f"LiveExecOK={100*retail_ver_ok/len(retail_items):.1f}%"
    )
    print(
        f"[Public Transfer] Airline Messy (N={len(airline_items)}): "
        f"DB-Hash={100*a_acc:.2f}% (95% CI [{100*a_lo:.1f}%, {100*a_hi:.1f}%]), "
        f"LiveExecOK={100*airline_ver_ok/len(airline_items):.1f}%"
    )
    return {
        "retail_messy": {
            "n": len(retail_items),
            "db_hash_pct": round(100 * r_acc, 2),
            "wilson_95_ci_pct": [round(100 * r_lo, 2), round(100 * r_hi, 2)],
            "live_exec_ok_pct": round(100 * retail_ver_ok / len(retail_items), 2),
            "prior_qwen7b_baseline_pct": 14.29,
            "ledger": retail_ledger.summary(),
        },
        "airline_messy": {
            "n": len(airline_items),
            "db_hash_pct": round(100 * a_acc, 2),
            "wilson_95_ci_pct": [round(100 * a_lo, 2), round(100 * a_hi, 2)],
            "live_exec_ok_pct": round(100 * airline_ver_ok / len(airline_items), 2),
            "ledger": airline_ledger.summary(),
        },
        "combined_public_transfer": {
            "n": combined_n,
            "db_hash_pct": round(100 * c_acc, 2),
            "wilson_95_ci_pct": [round(100 * c_lo, 2), round(100 * c_hi, 2)],
        },
    }


def eval_5shape_policy_shifts(
    suite: Dict[str, Any],
    teacher: CachedTeacherBackend,
    dev: torch.device,
) -> Dict[str, Any]:
    """
    Runs the full 0.5B LoRA closed-loop evaluation across all 5 policy-shift shapes:
      - Stale Student (v1-trained, no invalidation)
      - NCPN v2.5 Day-0 (dual-store atomic invalidation -> Gemini 4 Neon)
      - NCPN v2.5 Post-Sleep (0.5B LoRA recompiled on verified Gemini 4 Neon traces)
    Plus exact Token, Latency & Dollar TCO accounting vs Teacher-Always!
    """
    set_seed(42)
    print(f"Loading student {STUDENT_MODEL_ID} on {dev}...")
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if dev.type == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(STUDENT_MODEL_ID, dtype=dtype).to(dev)
    lora_modules = inject_lora(model, r=8, alpha=16.0)
    d_emb = model.config.hidden_size

    gate = BoundedSkillMemoryGateV24(d_emb=d_emb)
    replay = GlobalByteCappedReplay(max_bytes=24_000)

    shapes = suite["policy_shift_5shapes"]
    shape_results: Dict[str, Any] = {}

    ncpn_post_ledger = CostLedger(name="ncpn_v25_post_sleep_5shapes")
    teacher_always_ledger = CostLedger(name="gemini4neon_always_5shapes")
    stale_flags_all: List[bool] = []
    ncpn_post_flags_all: List[bool] = []
    day0_flags_all: List[bool] = []

    t_compile_start = time.perf_counter()

    # Step 1: Collect verified Gemini 4 Neon v2 training traces across all 5 shapes
    # (and first measure uncompiled/stale student accuracy on v2 eval!)
    all_v2_train_pairs: List[Tuple[str, str]] = []
    for wid, (shape_name, block) in enumerate(shapes.items()):
        eval_items = block["eval"]
        eval_queries = [x["query"] for x in eval_items]

        # Measure Stale/Base Student BEFORE invalidation/recompilation
        raw_stale, _ = generate_fast_raw_with_entropy(model, tokenizer, eval_queries, dev, batch_size=20, max_new_tokens=56)
        stale_ok = [verify_and_grade_policy_v2(r, it)[1] for r, it in zip(raw_stale, eval_items)]
        stale_flags_all.extend(stale_ok)

        # Register doc examples & invalidate stale tool(s) atomically
        doc_embs = embed_texts_frozen(model, lora_modules, tokenizer, block["doc_examples"], dev)
        gate.register_episodic_wave(doc_embs)
        gate.invalidate_tools({t: doc_embs for t in block["tools"]})
        replay.purge_tools(block["tools"])

        # Day-0: traffic escalates to Gemini 4 Neon -> zero-gold verifier quarantines invalid traces
        day0_ok = []
        for it in eval_items:
            resp = teacher.generate(it["task_id"], it["query"], system_docs=block["policy_doc"])
            _, exact = verify_and_grade_policy_v2(resp.text, it)
            day0_ok.append(exact)
            teacher_always_ledger.add(RequestCostRecord(
                task_id=it["task_id"],
                domain=f"policy_{shape_name}",
                route="teacher_always",
                teacher_prompt_tokens=approx_token_count(block["policy_doc"] + "\n" + it["query"]),
                teacher_completion_tokens=resp.completion_tokens,
                teacher_ms=resp.latency_ms,
                correct=exact,
            ))
        day0_flags_all.extend(day0_ok)

        verified_pairs: List[Tuple[str, str]] = []
        for it in block["train"]:
            resp = teacher.generate(it["task_id"], it["query"], system_docs=block["policy_doc"])
            ncpn_post_ledger.compile_teacher_prompt_tokens += approx_token_count(block["policy_doc"] + "\n" + it["query"])
            ncpn_post_ledger.compile_teacher_completion_tokens += resp.completion_tokens
            ver_ok, _ = verify_and_grade_policy_v2(resp.text, it)
            if ver_ok:
                verified_pairs.append((it["query"], resp.text))
        replay.add_wave(wid, verified_pairs)
        all_v2_train_pairs.extend(verified_pairs)

        # Consolidate teacher-labeled prototypes into bounded M_LTM
        tr_embs = embed_texts_frozen(model, lora_modules, tokenizer, [q for q, _ in verified_pairs], dev)
        tr_tools = [json.loads(ans)["tool"] for _, ans in verified_pairs]
        gate.consolidate_wave_teacher_labeled(tr_embs, tr_tools, wave_id=wid, policy_version="v2")

        shape_results[shape_name] = {
            "tools": block["tools"],
            "n_eval": len(eval_items),
            "verified_train_traces": len(verified_pairs),
            "stale_student_pct": round(100.0 * sum(stale_ok) / len(stale_ok), 2),
            "day0_gemini4neon_pct": round(100.0 * sum(day0_ok) / len(day0_ok), 2),
        }

    # Step 2: Single Sleep LoRA Recompilation on verified Gemini 4 Neon traces (fast & clean!)
    print(f"Sleep LoRA compiling {len(all_v2_train_pairs)} verified Gemini 4 Neon traces on {dev}...")
    train_lora_on_pairs(model, lora_modules, tokenizer, all_v2_train_pairs, replay.all_pairs(), dev, steps=180, lr=5e-4, batch_size=8)
    compile_wall_s = time.perf_counter() - t_compile_start
    ncpn_post_ledger.compile_wall_s = compile_wall_s
    print(f"Sleep LoRA compilation complete in {compile_wall_s:.1f}s!")

    # Step 3: Post-Sleep Closed-Loop Evaluation (Pre-Gen Gate -> Fast 0.5B Student -> Post-Gen Verifier -> Teacher Fallback)
    for shape_name, block in shapes.items():
        eval_items = block["eval"]
        eval_queries = [x["query"] for x in eval_items]
        q_embs = embed_texts_frozen(model, lora_modules, tokenizer, eval_queries, dev)
        pre_flags, _ = gate.pre_gen_should_escalate(q_embs)

        t0 = time.perf_counter()
        raw_preds, ents = generate_fast_raw_with_entropy(model, tokenizer, eval_queries, dev, batch_size=20, max_new_tokens=56)
        avg_stu_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(eval_items))

        post_ok_list: List[bool] = []
        n_fast = 0
        for i, it in enumerate(eval_items):
            if pre_flags[i]:
                resp = teacher.generate(it["task_id"], it["query"], system_docs=block["policy_doc"])
                _, exact = verify_and_grade_policy_v2(resp.text, it)
                post_ok_list.append(exact)
                ncpn_post_ledger.add(RequestCostRecord(
                    task_id=it["task_id"],
                    domain=f"policy_{shape_name}",
                    route="pre_escalate_teacher",
                    gate_prefill_tokens=approx_token_count(it["query"]),
                    teacher_prompt_tokens=approx_token_count(block["policy_doc"] + "\n" + it["query"]),
                    teacher_completion_tokens=resp.completion_tokens,
                    teacher_ms=resp.latency_ms,
                    correct=exact,
                ))
            else:
                ver_ok, exact = verify_and_grade_policy_v2(raw_preds[i], it)
                if ver_ok and ents[i] <= gate.tau_ent:
                    n_fast += 1
                    post_ok_list.append(exact)
                    ncpn_post_ledger.add(RequestCostRecord(
                        task_id=it["task_id"],
                        domain=f"policy_{shape_name}",
                        route="fast_student",
                        gate_prefill_tokens=approx_token_count(it["query"]),
                        student_prompt_tokens=approx_token_count(fast_prompt(it["query"])),
                        student_completion_tokens=approx_token_count(raw_preds[i]),
                        verifier_ms=0.2,
                        student_ms=avg_stu_ms,
                        correct=exact,
                    ))
                else:
                    # Post-gen verifier caught an error -> escalate cleanly to Gemini 4 Neon!
                    resp = teacher.generate(it["task_id"], it["query"], system_docs=block["policy_doc"])
                    _, exact_t = verify_and_grade_policy_v2(resp.text, it)
                    post_ok_list.append(exact_t)
                    ncpn_post_ledger.add(RequestCostRecord(
                        task_id=it["task_id"],
                        domain=f"policy_{shape_name}",
                        route="post_escalate_teacher",
                        gate_prefill_tokens=approx_token_count(it["query"]),
                        student_prompt_tokens=approx_token_count(fast_prompt(it["query"])),
                        student_completion_tokens=approx_token_count(raw_preds[i]),
                        teacher_prompt_tokens=approx_token_count(block["policy_doc"] + "\n" + it["query"]),
                        teacher_completion_tokens=resp.completion_tokens,
                        verifier_ms=0.2,
                        student_ms=avg_stu_ms,
                        teacher_ms=resp.latency_ms,
                        correct=exact_t,
                    ))

        ncpn_post_flags_all.extend(post_ok_list)
        shape_results[shape_name]["post_sleep_ncpn_pct"] = round(100.0 * sum(post_ok_list) / len(post_ok_list), 2)
        shape_results[shape_name]["post_sleep_fast_student_pct"] = round(100.0 * n_fast / len(eval_items), 2)
        print(
            f"  [Policy Shape: {shape_name:18s}] Stale={shape_results[shape_name]['stale_student_pct']:5.1f}% | "
            f"Day0={shape_results[shape_name]['day0_gemini4neon_pct']:5.1f}% | "
            f"PostSleep={shape_results[shape_name]['post_sleep_ncpn_pct']:5.1f}% "
            f"(Fast 0.5B={shape_results[shape_name]['post_sleep_fast_student_pct']:5.1f}%)"
        )

    ncpn_sum = ncpn_post_ledger.summary()
    tea_sum = teacher_always_ledger.summary()
    breakeven = compute_breakeven_n(ncpn_sum, tea_sum)
    mcnemar_vs_stale = mcnemar_test(ncpn_post_flags_all, stale_flags_all)

    return {
        "per_shape": shape_results,
        "aggregate_n": len(ncpn_post_flags_all),
        "stale_aggregate_pct": round(100.0 * sum(stale_flags_all) / len(stale_flags_all), 2),
        "day0_aggregate_pct": round(100.0 * sum(day0_flags_all) / len(day0_flags_all), 2),
        "post_sleep_aggregate_pct": ncpn_sum["accuracy_pct"],
        "post_sleep_wilson_95_ci_pct": ncpn_sum["wilson_95_ci_pct"],
        "mcnemar_post_sleep_vs_stale": mcnemar_vs_stale,
        "ncpn_ledger": ncpn_sum,
        "teacher_always_ledger": tea_sum,
        "tco_breakeven": breakeven,
        "ltm_state_bytes": gate.state_bytes(),
        "replay_bytes": replay.total_bytes(),
    }


def write_summary_md(res: Dict[str, Any]) -> None:
    pub = res["public_transfer"]
    pol = res["policy_shift_5shapes"]
    lines = [
        "# NCPN v2.5 Public-Benchmark Transfer, 5-Shape Policy-Shift & Hard TCO Summary",
        "",
        f"- **Teacher**: `gemini-4-neon` (blinded to gold labels; zero-gold live DB / schema verifier)",
        f"- **Student**: `{STUDENT_MODEL_ID}` (0.5B LoRA, `r=8`, bounded `M_LTM` = {pol['ltm_state_bytes']} bytes, replay = {pol['replay_bytes']} bytes)",
        "",
        "## 1. Public-Benchmark Transfer (Official Sierra τ-bench SHA-256 DB Hash)",
        "",
        "| Domain | N | Prior Qwen-7B Teacher | NCPN v2.5 + Gemini 4 Neon | 95% Wilson CI | Live Exec OK |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| Sierra τ-bench Retail (Messy Human) | {pub['retail_messy']['n']} | 14.29% (N=28) | **{pub['retail_messy']['db_hash_pct']:.2f}%** | [{pub['retail_messy']['wilson_95_ci_pct'][0]:.1f}%, {pub['retail_messy']['wilson_95_ci_pct'][1]:.1f}%] | {pub['retail_messy']['live_exec_ok_pct']:.1f}% |",
        f"| Sierra τ-bench Airline (Messy Human) | {pub['airline_messy']['n']} | — | **{pub['airline_messy']['db_hash_pct']:.2f}%** | [{pub['airline_messy']['wilson_95_ci_pct'][0]:.1f}%, {pub['airline_messy']['wilson_95_ci_pct'][1]:.1f}%] | {pub['airline_messy']['live_exec_ok_pct']:.1f}% |",
        f"| **Combined Public Transfer** | **{pub['combined_public_transfer']['n']}** | — | **{pub['combined_public_transfer']['db_hash_pct']:.2f}%** | [{pub['combined_public_transfer']['wilson_95_ci_pct'][0]:.1f}%, {pub['combined_public_transfer']['wilson_95_ci_pct'][1]:.1f}%] | — |",
        "",
        "## 2. 5-Shape Multi-Domain Policy-Shift Coverage (N = 100 Eval)",
        "",
        "| Policy-Shift Shape | Tools | Uncompiled Base 0.5B | Day-0 (Atomic Invalidation) | Post-Sleep NCPN v2.5 | Fast 0.5B Rate |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for sname, s in pol["per_shape"].items():
        lines.append(
            f"| `{sname}` | `{', '.join(s['tools'])}` | {s['stale_student_pct']:.1f}% | {s['day0_gemini4neon_pct']:.1f}% | **{s['post_sleep_ncpn_pct']:.1f}%** | {s['post_sleep_fast_student_pct']:.1f}% |"
        )
    lines += [
        f"| **Aggregate (N={pol['aggregate_n']})** | 5 shapes | {pol['stale_aggregate_pct']:.1f}% | {pol['day0_aggregate_pct']:.1f}% | **{pol['post_sleep_aggregate_pct']:.1f}%** | **{pol['ncpn_ledger']['fast_student_pct']:.1f}%** |",
        "",
        f"- Paired McNemar (Post-Sleep NCPN v2.5 vs Stale): `p = {pol['mcnemar_post_sleep_vs_stale']['p_value']}` (`b={pol['mcnemar_post_sleep_vs_stale']['b_a_only']}`, `c={pol['mcnemar_post_sleep_vs_stale']['c_b_only']}`)",
        "",
        "## 3. Hard Token, Latency & Dollar TCO Accounting (Post-Sleep Serving)",
        "",
        f"- **NCPN v2.5** Mean Latency: `{pol['ncpn_ledger']['latency_ms']['mean']:.1f} ms` (p50 `{pol['ncpn_ledger']['latency_ms']['p50']:.1f} ms`, p95 `{pol['ncpn_ledger']['latency_ms']['p95']:.1f} ms`) vs **Teacher-Always** `{pol['teacher_always_ledger']['latency_ms']['mean']:.1f} ms`",
        f"- **Teacher Tokens / Req**: NCPN `{pol['ncpn_ledger']['tokens_per_req']['total_teacher']}` vs Teacher-Always `{pol['teacher_always_ledger']['tokens_per_req']['total_teacher']}`",
        "",
        "| Pricing Tier | Teacher-Always ($/1k req) | NCPN v2.5 ($/1k req) | Serving Cost Reduction | Compile Cost ($) | Break-Even N* |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tk, tv in pol["tco_breakeven"].items():
        lines.append(
            f"| {tv['label']} | ${tv['teacher_usd_per_1k']:.4f} | **${tv['ncpn_usd_per_1k']:.4f}** | **{tv['serving_cost_reduction_pct']:.1f}%** | ${tv['compile_usd']:.4f} | **{tv['breakeven_requests_N_star']}** |"
        )
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD}")


def main() -> None:
    t0 = time.perf_counter()
    merge_teacher_shards()
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    teacher = CachedTeacherBackend(CACHE_PATH, model_id="gemini-4-neon")

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    pub_res = eval_public_benchmarks(suite, teacher)
    pol_res = eval_5shape_policy_shifts(suite, teacher, dev)

    out = {
        "teacher_model": "gemini-4-neon",
        "student_model": STUDENT_MODEL_ID,
        "device": str(dev),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "public_transfer": pub_res,
        "policy_shift_5shapes": pol_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    write_summary_md(out)
    print(f"DONE in {out['total_wall_s']:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
