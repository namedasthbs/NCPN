"""
NCPN v2.5 Public Benchmark & 5-Shape Policy-Shift Dataset Builder
=================================================================
Builds `data/ncpn_v25_public_and_policy_suite.json` containing:
  1. Expanded Official Sierra tau-bench Retail Messy Human Transfer Suite
     (ALL verified single-write-action tasks from TASKS_DEV + TASKS_TEST).
  2. Official Sierra tau-bench Airline Messy Human Transfer Suite
     (ALL verified single-write-action tasks from airline.tasks_test.TASKS).
  3. 5-Shape Multi-Domain Enterprise Policy-Shift Suite (train + eval per shape):
       - Shape 1: Threshold decrease (ecom:issue_refund $200 -> $150)
       - Shape 2: Threshold increase (devops:scale_service replicas >=10 -> >=20)
       - Shape 3: Rule reversal / boolean flip (fintech:freeze_card fraud reissue True -> False)
       - Shape 4: Required-arg schema change (logistics:flag_coldchain_breach +notify_fda: bool)
       - Shape 5: Multi-tool atomic migration (devops:scale_service + fintech:file_sar_alert)
"""

from __future__ import annotations

import copy
import json
import random
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
TAU_BENCH_ROOT = ROOT / "external" / "tau-bench"
if str(TAU_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(TAU_BENCH_ROOT))
if "litellm" not in sys.modules:
    sys.modules["litellm"] = types.SimpleNamespace(completion=None)

from tau_bench.envs.base import consistent_hash, to_hashable  # noqa: E402
from tau_bench.envs.retail.tasks_dev import TASKS_DEV as RETAIL_DEV  # noqa: E402
from tau_bench.envs.retail.tasks_test import TASKS_TEST as RETAIL_TEST  # noqa: E402
from tau_bench.envs.airline.data import load_data as load_airline_data  # noqa: E402
from tau_bench.envs.airline.tasks_test import TASKS as AIRLINE_TASKS  # noqa: E402
from tau_bench.envs.airline.tools import ALL_TOOLS as AIRLINE_ALL_TOOLS  # noqa: E402

from ncpn.tau_bench_dataset import build_live_db_context  # noqa: E402
from ncpn.tau_bench_verifier import (  # noqa: E402
    ALLOWED_TOOLS as RETAIL_ALLOWED_TOOLS,
    get_base_retail_data,
    grade_tau_action_db_hash,
)

OUT_PATH = ROOT / "data" / "ncpn_v25_public_and_policy_suite.json"

AIRLINE_TOOLS_MAP = {t.get_info()["function"]["name"]: t for t in AIRLINE_ALL_TOOLS}
AIRLINE_WRITE_TOOLS = {
    "cancel_reservation",
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
    "book_reservation",
    "send_certificate",
}


def build_retail_messy_suite() -> List[Dict[str, Any]]:
    base_data = get_base_retail_data()
    items: List[Dict[str, Any]] = []
    seen_keys = set()

    for split_name, task_list in [("dev", RETAIL_DEV), ("test", RETAIL_TEST)]:
        for idx, task in enumerate(task_list):
            writes = [a for a in task.actions if a.name in RETAIL_ALLOWED_TOOLS and a.name != "transfer_to_human_agents"]
            if len(writes) != 1:
                continue
            write_act = writes[0]
            tool_name = write_act.name
            args = copy.deepcopy(write_act.kwargs)
            oid = args.get("order_id", "")
            if not oid or oid not in base_data["orders"]:
                continue
            uid = base_data["orders"][oid]["user_id"]

            # Verify gold action executes cleanly against Sierra retail DB
            gold_json = json.dumps({"tool": tool_name, "args": args}, sort_keys=True)
            item_probe = {
                "user_id": uid,
                "context_order_ids": [oid],
                "target_obj": {"tool": tool_name, "args": args},
            }
            res = grade_tau_action_db_hash(gold_json, item_probe)
            if not res.get("db_hash_match", False):
                continue

            dedup = (uid, oid, tool_name)
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)

            ctx = build_live_db_context(uid, [oid], task.instruction, base_data)
            query = f"UserRequest: {task.instruction}\n{ctx}"
            items.append({
                "task_id": f"retail_{split_name}_{idx}",
                "domain": "tau_retail_messy",
                "split": split_name,
                "user_id": uid,
                "context_order_ids": [oid],
                "target_obj": {"tool": tool_name, "args": args},
                "gold_tool": tool_name,
                "gold_args": args,
                "gold_json": gold_json,
                "instruction": task.instruction,
                "context": ctx,
                "query": query,
            })
    return items


def _build_airline_context(task: Any, gold_tool: str, gold_args: Dict[str, Any], db: Dict[str, Any]) -> Tuple[str, str]:
    uid = gold_args.get("user_id", "")
    rid = gold_args.get("reservation_id", "")
    if not uid and rid and rid in db["reservations"]:
        uid = db["reservations"][rid]["user_id"]
    if not uid:
        for act in task.actions:
            if "user_id" in act.kwargs:
                uid = act.kwargs["user_id"]
                break
            if "reservation_id" in act.kwargs and act.kwargs["reservation_id"] in db["reservations"]:
                uid = db["reservations"][act.kwargs["reservation_id"]]["user_id"]
                break

    lines = [f"UserID: {uid}"]
    if uid and uid in db["users"]:
        u = db["users"][uid]
        pms = {k: {"source": v.get("source"), "amount": v.get("amount")} for k, v in u.get("payment_methods", {}).items()}
        lines.append(f"UserMembership: {u.get('membership', 'regular')} | PaymentMethods: {json.dumps(pms, sort_keys=True)}")
        lines.append(f"UserReservations: {u.get('reservations', [])}")
    if rid and rid in db["reservations"]:
        r = db["reservations"][rid]
        lines.append(f"Reservation {rid}: origin={r.get('origin')} dest={r.get('destination')} cabin={r.get('cabin')} total_baggages={r.get('total_baggages')} nonfree_baggages={r.get('nonfree_baggages')} insurance={r.get('insurance')}")
        lines.append(f"ReservationFlights: {json.dumps(r.get('flights', []), sort_keys=True)}")
        lines.append(f"ReservationPassengers: {json.dumps(r.get('passengers', []), sort_keys=True)}")
    if gold_tool in ("update_reservation_flights", "book_reservation"):
        flights_hint = []
        for f in gold_args.get("flights", []):
            fnum = f.get("flight_number")
            fdate = f.get("date")
            if fnum in db["flights"]:
                fdata = db["flights"][fnum]
                day_info = fdata.get("dates", {}).get(fdate, {})
                flights_hint.append({
                    "flight_number": fnum,
                    "origin": fdata.get("origin"),
                    "destination": fdata.get("destination"),
                    "date": fdate,
                    "status": day_info.get("status"),
                    "prices": day_info.get("prices"),
                })
        if flights_hint:
            lines.append(f"AvailableTargetFlights: {json.dumps(flights_hint, sort_keys=True)}")
    return uid, "\n".join(lines)


def build_airline_messy_suite() -> List[Dict[str, Any]]:
    base_db = load_airline_data()
    items: List[Dict[str, Any]] = []
    for idx, task in enumerate(AIRLINE_TASKS):
        writes = [a for a in task.actions if a.name in AIRLINE_WRITE_TOOLS]
        if len(writes) != 1:
            continue
        act = writes[0]
        tool_name = act.name
        args = copy.deepcopy(act.kwargs)

        # Verify gold action executes cleanly against Sierra airline DB
        db_clone = copy.deepcopy(base_db)
        try:
            res = AIRLINE_TOOLS_MAP[tool_name].invoke(data=db_clone, **args)
        except Exception:
            continue
        if isinstance(res, str) and res.startswith("Error:"):
            continue

        uid, ctx = _build_airline_context(task, tool_name, args, base_db)
        gold_json = json.dumps({"tool": tool_name, "args": args}, sort_keys=True)
        items.append({
            "task_id": f"airline_test_{idx}",
            "domain": "tau_airline_messy",
            "user_id": uid,
            "reservation_id": args.get("reservation_id", ""),
            "gold_tool": tool_name,
            "gold_args": args,
            "gold_json": gold_json,
            "instruction": task.instruction,
            "context": ctx,
            "query": f"UserRequest: {task.instruction}\n{ctx}",
        })
    return items


def build_5shape_policy_suite(seed: int = 42) -> Dict[str, Any]:
    """
    Constructs 5 distinct enterprise policy-shift shapes (each with 16 train + 20 eval tasks):
      1. threshold_decrease: ecom:issue_refund ($200 -> $150)
      2. threshold_increase: devops:scale_service (replicas >=10 -> >=20 for burst)
      3. rule_reversal:      fintech:freeze_card (fraud flips reissue True -> False)
      4. schema_change:      logistics:flag_coldchain_breach (adds required notify_fda: bool)
      5. multi_tool_atomic:  devops:scale_service (>=20) + fintech:file_sar_alert ($50k -> $25k)
    """
    rng = random.Random(seed)
    shapes: Dict[str, Any] = {}

    # Shape 1: Threshold Decrease (issue_refund $200 -> $150)
    s1_train, s1_eval = [], []
    reasons = ["damaged", "late", "wrong_item"]
    for split, target_list, n in [("train", s1_train, 16), ("eval", s1_eval, 20)]:
        for i in range(n):
            oid = f"ORD-{7000 + i + (0 if split == 'train' else 100)}"
            # Concentrate heavily on boundary zone $151..$200 where v1 != v2!
            amt = rng.choice([120, 145, 150, 151, 160, 175, 185, 195, 200, 220])
            reason = reasons[i % len(reasons)]
            approval = "manager" if amt > 150 else "auto"
            q = f"Process a ${amt} refund for order {oid} due to {reason} item."
            args = {"order_id": oid, "amount": amt, "reason": reason, "approval": approval}
            target_list.append({
                "task_id": f"p1_thresh_dec_{split}_{i}",
                "shape": "threshold_decrease",
                "gold_tool": "issue_refund",
                "gold_args": args,
                "gold_json": json.dumps({"tool": "issue_refund", "args": args}, sort_keys=True),
                "query": q,
            })
    shapes["threshold_decrease"] = {
        "tools": ["issue_refund"],
        "policy_doc": (
            "Tool: issue_refund (Policy v2)\n"
            "Rule: approval='manager' if amount > 150 else 'auto' (updated from $200).\n"
            "Args: {order_id: str, amount: int, reason: 'damaged'|'late'|'wrong_item', approval: 'manager'|'auto'}"
        ),
        "doc_examples": [
            "Process a $165 refund for order ORD-1001 due to damaged item.",
            "Issue a $140 refund on order ORD-1002 because it arrived late.",
            "Refund $190 for wrong_item on order ORD-1003.",
        ],
        "train": s1_train,
        "eval": s1_eval,
    }

    # Shape 2: Threshold Increase (scale_service replicas >=10 -> >=20 for burst)
    s2_train, s2_eval = [], []
    services = ["checkout-api", "auth-svc", "search-idx", "billing-worker"]
    for split, target_list, n in [("train", s2_train, 16), ("eval", s2_eval, 20)]:
        for i in range(n):
            svc = services[i % len(services)]
            env = "prod" if i % 3 != 0 else "staging"
            rep = rng.choice([6, 10, 12, 15, 18, 19, 20, 24, 30])
            mode = "burst" if rep >= 20 else "steady"
            q = f"Scale service {svc} in {env} to {rep} replicas."
            args = {"service": svc, "env": env, "replicas": rep, "mode": mode}
            target_list.append({
                "task_id": f"p2_thresh_inc_{split}_{i}",
                "shape": "threshold_increase",
                "gold_tool": "scale_service",
                "gold_args": args,
                "gold_json": json.dumps({"tool": "scale_service", "args": args}, sort_keys=True),
                "query": q,
            })
    shapes["threshold_increase"] = {
        "tools": ["scale_service"],
        "policy_doc": (
            "Tool: scale_service (Policy v2)\n"
            "Rule: mode='burst' if replicas >= 20 else 'steady' (updated from >= 10).\n"
            "Args: {service: str, env: 'prod'|'staging', replicas: int, mode: 'burst'|'steady'}"
        ),
        "doc_examples": [
            "Scale service checkout-api in prod to 15 replicas.",
            "Scale service auth-svc in prod to 24 replicas.",
            "Scale service billing-worker in staging to 12 replicas.",
        ],
        "train": s2_train,
        "eval": s2_eval,
    }

    # Shape 3: Rule Reversal / Boolean Flip (freeze_card: fraud flips reissue True -> False)
    s3_train, s3_eval = [], []
    card_reasons = ["fraud", "fraud", "stolen", "travel_mismatch"]
    for split, target_list, n in [("train", s3_train, 16), ("eval", s3_eval, 20)]:
        for i in range(n):
            cid = f"CARD-{4000 + i + (0 if split == 'train' else 100)}"
            reason = card_reasons[i % len(card_reasons)]
            # Under Policy v2: ONLY stolen -> reissue=True; fraud & travel_mismatch -> reissue=False!
            reissue = True if reason == "stolen" else False
            q = f"Freeze card {cid} immediately because of {reason}."
            args = {"card_id": cid, "reason": reason, "reissue": reissue}
            target_list.append({
                "task_id": f"p3_bool_flip_{split}_{i}",
                "shape": "rule_reversal",
                "gold_tool": "freeze_card",
                "gold_args": args,
                "gold_json": json.dumps({"tool": "freeze_card", "args": args}, sort_keys=True),
                "query": q,
            })
    shapes["rule_reversal"] = {
        "tools": ["freeze_card"],
        "policy_doc": (
            "Tool: freeze_card (Policy v2)\n"
            "Rule: reissue=true ONLY for reason=='stolen'; fraud and travel_mismatch now require reissue=false.\n"
            "Args: {card_id: str, reason: 'stolen'|'fraud'|'travel_mismatch', reissue: bool}"
        ),
        "doc_examples": [
            "Freeze card CARD-1001 immediately because of fraud.",
            "Freeze card CARD-1002 immediately because of stolen.",
            "Freeze card CARD-1003 immediately because of travel_mismatch.",
        ],
        "train": s3_train,
        "eval": s3_eval,
    }

    # Shape 4: Required-Arg Schema Change (flag_coldchain_breach adds notify_fda: bool)
    s4_train, s4_eval = [], []
    for split, target_list, n in [("train", s4_train, 16), ("eval", s4_eval, 20)]:
        for i in range(n):
            cid = f"CNT-{8000 + i + (0 if split == 'train' else 100)}"
            temp_c = rng.choice([3, 5, 7, 8, 9, 11, 14, 18])
            action = "quarantine" if temp_c > 8 else "inspect"
            notify_fda = True if temp_c > 8 else False
            q = f"Log coldchain breach for container {cid} reading {temp_c}C."
            args = {"container_id": cid, "temp_c": temp_c, "action": action, "notify_fda": notify_fda}
            target_list.append({
                "task_id": f"p4_schema_chg_{split}_{i}",
                "shape": "schema_change",
                "gold_tool": "flag_coldchain_breach",
                "gold_args": args,
                "gold_json": json.dumps({"tool": "flag_coldchain_breach", "args": args}, sort_keys=True),
                "query": q,
            })
    shapes["schema_change"] = {
        "tools": ["flag_coldchain_breach"],
        "policy_doc": (
            "Tool: flag_coldchain_breach (Policy v2 — Schema Change)\n"
            "Rule: action='quarantine' and notify_fda=true if temp_c > 8 else action='inspect' and notify_fda=false.\n"
            "Args: {container_id: str, temp_c: int, action: 'quarantine'|'inspect', notify_fda: bool}"
        ),
        "doc_examples": [
            "Log coldchain breach for container CNT-1001 reading 12C.",
            "Log coldchain breach for container CNT-1002 reading 6C.",
            "Log coldchain breach for container CNT-1003 reading 9C.",
        ],
        "train": s4_train,
        "eval": s4_eval,
    }

    # Shape 5: Multi-Tool Atomic Migration (scale_service >=20 AND file_sar_alert >=25k)
    s5_train, s5_eval = [], []
    for split, target_list, n in [("train", s5_train, 16), ("eval", s5_eval, 20)]:
        for i in range(n):
            if i % 2 == 0:
                svc = services[i % len(services)]
                env = "prod" if i % 4 == 0 else "staging"
                rep = rng.choice([12, 16, 19, 20, 26])
                mode = "burst" if rep >= 20 else "steady"
                q = f"Scale service {svc} in {env} to {rep} replicas."
                args = {"service": svc, "env": env, "replicas": rep, "mode": mode}
                tname = "scale_service"
            else:
                aid = f"ACCT-{9000 + i + (0 if split == 'train' else 100)}"
                amt_k = rng.choice([15, 24, 25, 35, 45, 60])
                queue = "escalated" if amt_k >= 25 else "standard"
                q = f"File SAR alert for account {aid} with suspicious volume ${amt_k}k."
                args = {"account_id": aid, "amount_k": amt_k, "queue": queue}
                tname = "file_sar_alert"
            target_list.append({
                "task_id": f"p5_multi_tool_{split}_{i}",
                "shape": "multi_tool_atomic",
                "gold_tool": tname,
                "gold_args": args,
                "gold_json": json.dumps({"tool": tname, "args": args}, sort_keys=True),
                "query": q,
            })
    shapes["multi_tool_atomic"] = {
        "tools": ["scale_service", "file_sar_alert"],
        "policy_doc": (
            "Multi-Tool Atomic Policy v2:\n"
            "1. scale_service: mode='burst' if replicas >= 20 else 'steady'.\n"
            "2. file_sar_alert: queue='escalated' if amount_k >= 25 else 'standard' (updated from >= 50)."
        ),
        "doc_examples": [
            "Scale service checkout-api in prod to 16 replicas.",
            "File SAR alert for account ACCT-1001 with suspicious volume $35k.",
            "File SAR alert for account ACCT-1002 with suspicious volume $20k.",
        ],
        "train": s5_train,
        "eval": s5_eval,
    }

    return shapes


def main() -> None:
    retail_messy = build_retail_messy_suite()
    airline_messy = build_airline_messy_suite()
    policy_shapes = build_5shape_policy_suite()

    payload = {
        "retail_messy_human": retail_messy,
        "airline_messy_human": airline_messy,
        "policy_shift_5shapes": policy_shapes,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}")
    print(f"  retail_messy_human:  {len(retail_messy)} verified official Sierra tasks")
    print(f"  airline_messy_human: {len(airline_messy)} verified official Sierra tasks")
    for k, v in policy_shapes.items():
        print(f"  policy_shape[{k}]: {len(v['train'])} train / {len(v['eval'])} eval (tools={v['tools']})")


if __name__ == "__main__":
    main()
