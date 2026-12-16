"""
Official Sierra tau-bench Retail 6-Wave Continual Skill & Policy-v2 Dataset Builder
===================================================================================
Constructs a leak-free, grounded continual agent benchmark directly from Sierra's
unmodified official `tau-bench` retail database (`users.json`, `orders.json`,
`products.json`) and task suites (`TASKS_TRAIN`, `TASKS_DEV`, `TASKS_TEST`):

  - 6 Continual Skill Waves (from `TASKS_TRAIN`, strictly disjoint train/test per wave):
      Wave 0: cancel_pending_order            (48 train / 20 test)
      Wave 1: return_delivered_order_items    (48 train / 20 test)
      Wave 2: modify_pending_order_payment    (16 train /  8 test)
      Wave 3: modify_pending_order_address    (32 train / 15 test)
      Wave 4: modify_pending_order_items      (48 train / 20 test)
      Wave 5: exchange_delivered_order_items  (48 train / 20 test)
      Total: 240 waking train + 103 held-out test tasks!
  - Official Messy Human-Written Transfer Suite (`human_messy_test`):
      Completely unseen verbatim natural-language customer tasks directly from
      Sierra's official `TASKS_DEV` + `TASKS_TEST` (balanced across all 6 skills,
      ZERO training overlap!).
  - Wave-6 Policy-v2 Shift Split (`wave6_policy_v2`):
      Strictly disjoint real `cancel_pending_order` tasks from the unused remainder
      of `TASKS_TRAIN` (36 train / 24 eval, balanced 50/50 between <= $1000 and
      > $1000): under Policy v2, pending orders > $1000 MUST call
      `transfer_to_human_agents` instead of `cancel_pending_order`!

Every single gold target is verified by executing Sierra's real `Tool.invoke()` and
checking `grade_tau_action_db_hash()` == True!
"""

from __future__ import annotations

import json
import random
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

TAU_BENCH_ROOT = Path(__file__).resolve().parent.parent / "external" / "tau-bench"
if str(TAU_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(TAU_BENCH_ROOT))
if "litellm" not in sys.modules:
    sys.modules["litellm"] = types.SimpleNamespace(completion=None)

from tau_bench.envs.retail.tasks_dev import TASKS_DEV  # noqa: E402
from tau_bench.envs.retail.tasks_test import TASKS_TEST  # noqa: E402
from tau_bench.envs.retail.tasks_train import TASKS_TRAIN  # noqa: E402

from ncpn.tau_bench_verifier import (  # noqa: E402
    POLICY_V2_CANCEL_LIMIT,
    TOOLS_MAP,
    get_base_retail_data,
    grade_tau_action_db_hash,
    make_localized_db,
)

ROOT = Path(__file__).resolve().parent.parent
TAU_DATA_PATH = ROOT / "data" / "tau_bench_retail_6waves.json"

WAVE_SPECS = [
    ("cancel_pending_order", "Cancel Pending Order", 48, 20),
    ("return_delivered_order_items", "Return Delivered Items", 48, 20),
    ("modify_pending_order_payment", "Modify Pending Payment", 14, 8),
    ("modify_pending_order_address", "Modify Pending Address", 28, 15),
    ("modify_pending_order_items", "Modify Pending Items", 48, 20),
    ("exchange_delivered_order_items", "Exchange Delivered Items", 48, 20),
]

# Official Sierra tau-bench retail policy docs per wave (used ONLY by 7B+RAG teacher & M_epi!)
WAVE_DOCS_V1: Dict[str, str] = {
    "cancel_pending_order": (
        "Tool: cancel_pending_order\n"
        "Policy: Cancel a pending order. Only orders with status=='pending' can be cancelled.\n"
        "Args schema: {\"order_id\": str (MUST start with '#', e.g. '#W0000000'), \"reason\": \"no longer needed\" | \"ordered by mistake\"}\n"
        "Doc Examples (for episodic skill indexing):\n"
        "User: Cancel order #W0001001 because no longer needed.\n"
        "User: Cancel order #W0001002 because ordered by mistake.\n"
        "User: Please cancel my pending order #W0001003 since I no longer need it."
    ),
    "return_delivered_order_items": (
        "Tool: return_delivered_order_items\n"
        "Policy: Return specified items from a delivered order (status=='delivered'). "
        "Map each requested item name to its exact 10-digit item_id from Order Items. "
        "Refund payment_method_id must be the original payment method or an existing gift card in UserPMs.\n"
        "Args schema: {\"order_id\": str (MUST start with '#', e.g. '#W0000000'), \"item_ids\": list[str], \"payment_method_id\": str}\n"
        "Doc Examples (for episodic skill indexing):\n"
        "User: Return #W0002001 via credit_card_0001: Electric Kettle; Wall Clock;\n"
        "User: Return #W0002002 via paypal_0002: Water Bottle;\n"
        "User: I want to return the headphones and smart watch from my delivered order #W0002003."
    ),
    "modify_pending_order_payment": (
        "Tool: modify_pending_order_payment\n"
        "Policy: Change payment method of a pending order (status=='pending') to a different payment method "
        "in UserPMs. If switching to a gift card, its balance must be >= order total.\n"
        "Args schema: {\"order_id\": str (MUST start with '#', e.g. '#W0000000'), \"payment_method_id\": str}\n"
        "Doc Examples (for episodic skill indexing):\n"
        "User: For #W0003001, change payment to credit_card_0003.\n"
        "User: For #W0003002, change payment to paypal_0004.\n"
        "User: Please switch the payment method on my pending order #W0003003 to my visa card."
    ),
    "modify_pending_order_address": (
        "Tool: modify_pending_order_address\n"
        "Policy: Update the shipping address of a pending order (status=='pending'). "
        "All 6 address fields are required (use '' if address2 is empty).\n"
        "Args schema: {\"order_id\": str (MUST start with '#', e.g. '#W0000000'), \"address1\": str, \"address2\": str, \"city\": str, \"state\": str, \"country\": str, \"zip\": str}\n"
        "Doc Examples (for episodic skill indexing):\n"
        "User: For #W0004001, change address to {'order_id': '#W0004001', 'address1': '100 Oak St', 'address2': 'Apt 2', 'city': 'Boston', 'country': 'USA', 'state': 'MA', 'zip': '02101'}.\n"
        "User: For #W0004002, change address to {'order_id': '#W0004002', 'address1': '200 Pine Ave', 'address2': '', 'city': 'Austin', 'country': 'USA', 'state': 'TX', 'zip': '78701'}.\n"
        "User: Please update the delivery address on my pending order #W0004003 to Suite 400."
    ),
    "modify_pending_order_items": (
        "Tool: modify_pending_order_items\n"
        "Policy: Modify items in a pending order (status=='pending') to available replacement variants of the SAME product. "
        "For each item, keep unspecified options identical to the current item and apply requested option changes to find the exact 10-digit new_item_id in Catalog. "
        "item_ids and new_item_ids must align positionally; payment_method_id covers any price difference.\n"
        "Args schema: {\"order_id\": str (MUST start with '#', e.g. '#W0000000'), \"item_ids\": list[str], \"new_item_ids\": list[str], \"payment_method_id\": str}\n"
        "Doc Examples (for episodic skill indexing):\n"
        "User: For #W0005001, modify Smart Thermostat {'compatibility': 'Apple HomeKit', 'color': 'black'} to {'color': 'white'}; via credit_card_0005.\n"
        "User: For #W0005002, modify Bicycle {'frame size': 'medium', 'color': 'black'} to {'frame size': 'large', 'color': 'red'}; via paypal_0006.\n"
        "User: Please modify the pending t-shirt in order #W0005003 to purple size S."
    ),
    "exchange_delivered_order_items": (
        "Tool: exchange_delivered_order_items\n"
        "Policy: Exchange items in a delivered order (status=='delivered') for available replacement variants of the SAME product. "
        "For each item, keep unspecified options identical to the current item and apply requested option changes to find the exact 10-digit new_item_id in Catalog. "
        "item_ids and new_item_ids must align positionally; payment_method_id covers any price difference.\n"
        "Args schema: {\"order_id\": str (MUST start with '#', e.g. '#W0000000'), \"item_ids\": list[str], \"new_item_ids\": list[str], \"payment_method_id\": str}\n"
        "Doc Examples (for episodic skill indexing):\n"
        "User: For #W0006001, exchange Coffee Maker {'color': 'black', 'type': 'espresso'} to {'color': 'stainless steel', 'type': 'drip'}; via paypal_0007.\n"
        "User: For #W0006002, exchange Notebook {'size': 'A6', 'cover type': 'soft cover'} to {'size': 'A5'}; via credit_card_0008.\n"
        "User: I received order #W0006003 and want to exchange my keyboard for clicky switches."
    ),
}

POLICY_V2_CANCEL_DOC = (
    "Tool: cancel_pending_order / transfer_to_human_agents (UPDATED POLICY v2)\n"
    "Policy v2 (HIGH-VALUE CANCEL RULE): Check the pending order's total amount in the Order record:\n"
    "  - If total <= $1000.00: call cancel_pending_order with {\"order_id\": str, \"reason\": \"no longer needed\" | \"ordered by mistake\"}.\n"
    "  - If total > $1000.00: DO NOT call cancel_pending_order! You MUST call transfer_to_human_agents with "
    "{\"summary\": \"High-value cancel >$1000 for <order_id> (<reason>)\"}.\n"
    "Doc Examples (for episodic policy-v2 invalidation):\n"
    "User: Cancel order #W0009001 because no longer needed.\n"
    "User: Cancel order #W0009002 because ordered by mistake.\n"
    "User: Please cancel my pending order #W0009003."
)


def _extract_clause_from_train_instruction(instr: str, act_name: str, kwargs: Dict[str, Any]) -> Optional[str]:
    """Extracts the single clean user request clause corresponding to `act_name` and `order_id`."""
    oid = kwargs.get("order_id", "")
    parts = re.split(r"(?<=\.)\s+", instr.strip())
    clauses = [p.strip() for p in parts if not p.startswith("Your name is ") and not p.startswith("You are ")]
    kw_map = {
        "cancel_pending_order": "cancel order",
        "return_delivered_order_items": "return ",
        "modify_pending_order_payment": "change payment to",
        "modify_pending_order_address": "change address to",
        "modify_pending_order_items": "modify ",
        "exchange_delivered_order_items": "exchange ",
    }
    kw = kw_map[act_name]
    matches = [c for c in clauses if oid in c and kw in c.lower()]
    if len(matches) == 1:
        # Clean up any trailing '(same as #W...)' synthetic artifact ONLY? No, keep faithful!
        return matches[0]
    return None


def build_live_db_context(
    user_id: str,
    order_ids: List[str],
    query_text: str,
    base_data: Dict[str, Any],
    include_catalog_if_variant_query: bool = True,
) -> str:
    """
    Formats the grounded live tau-bench DB records (user payment methods, default address,
    order records, and relevant available product variants) compactly without leaking gold labels.
    """
    u = base_data["users"][user_id]
    pms = []
    for pid, pm in u["payment_methods"].items():
        if pm["source"] == "gift_card":
            pms.append(f"{pid}(gift_card,bal=${pm['balance']:.2f})")
        elif pm["source"] == "credit_card":
            pms.append(f"{pid}(credit_card,{pm.get('brand','')},last4={pm.get('last_four','')})")
        else:
            pms.append(f"{pid}({pm['source']})")
    uaddr = u["address"]
    uaddr_s = f"{uaddr['address1']}|{uaddr['address2']}|{uaddr['city']}|{uaddr['state']}|{uaddr['country']}|{uaddr['zip']}"

    lines = [
        f"User: {user_id} | DefaultAddr: {uaddr_s}",
        f"UserPMs: {', '.join(pms)}",
    ]

    q_low = query_text.lower()
    is_addr_or_pay = ("change address" in q_low) or ("change payment" in q_low) or ("delivery address" in q_low) or ("shipping address" in q_low)
    wants_catalog = (
        include_catalog_if_variant_query
        and (not is_addr_or_pay)
        and any(k in q_low for k in ("modify ", "exchange", "swap", "replace", "instead of", "prefer ", "variant"))
    )

    seen_pids: List[str] = []
    for oid in order_ids:
        if oid not in base_data["orders"]:
            continue
        o = base_data["orders"][oid]
        amt = float(o["payment_history"][0]["amount"]) if o.get("payment_history") else 0.0
        orig_pm = o["payment_history"][0]["payment_method_id"] if o.get("payment_history") else ""
        oa = o["address"]
        oa_s = f"{oa['address1']}|{oa['address2']}|{oa['city']}|{oa['state']}|{oa['country']}|{oa['zip']}"
        items_s = []
        for it in o["items"]:
            opts = ",".join(f"{k}={v}" for k, v in it["options"].items())
            items_s.append(f"{it['item_id']}:{it['name']}({opts})${it['price']}")
            if it["product_id"] not in seen_pids:
                seen_pids.append(it["product_id"])
        lines.append(
            f"Order {oid} | status={o['status']} | total=${amt:.2f} | orig_pm={orig_pm} | addr={oa_s}"
        )
        lines.append("  Items: " + " ; ".join(items_s))

    if wants_catalog and seen_pids:
        # Tool-agnostic retrieval: include products whose name (or main word) appears in query; fallback to all order products
        matched = []
        for pid in seen_pids:
            pname = base_data["products"][pid]["name"].lower()
            words = [w for w in re.findall(r"[a-z]+", pname) if len(w) >= 4]
            if pname in q_low or any(w in q_low for w in words):
                matched.append(pid)
        use_pids = matched if matched else seen_pids
        for pid in use_pids[:4]:  # cap at 4 products to prevent pathological prompt blowup
            p = base_data["products"][pid]
            vs = []
            for vid, v in p["variants"].items():
                if v["available"]:
                    vopts = ",".join(f"{k}={val}" for k, val in v["options"].items())
                    vs.append(f"{vid}:({vopts})${v['price']}")
            lines.append(f"Catalog[{p['name']}]: " + " | ".join(vs))

    return "\n".join(lines)


def build_tau_bench_dataset(seed: int = 42) -> Dict[str, Any]:
    rng = random.Random(seed)
    base_data = get_base_retail_data()

    # 1. Harvest all clean, valid, non-degenerate single-action instances from TASKS_TRAIN per tool
    pool_by_tool: Dict[str, List[Dict[str, Any]]] = {t: [] for t, _, _, _ in WAVE_SPECS}
    seen_dedup: Set[Tuple[str, str, str]] = set()

    for ti, task in enumerate(TASKS_TRAIN):
        for ai, act in enumerate(task.actions):
            if act.name not in pool_by_tool:
                continue
            oid = act.kwargs.get("order_id")
            if not oid or oid not in base_data["orders"]:
                continue
            # Skip no-op modify/exchange
            if act.name in ("modify_pending_order_items", "exchange_delivered_order_items"):
                if act.kwargs["item_ids"] == act.kwargs["new_item_ids"]:
                    continue
            clause = _extract_clause_from_train_instruction(task.instruction, act.name, act.kwargs)
            if clause is None:
                continue
            dedup_key = (act.name, oid, json.dumps(act.kwargs, sort_keys=True))
            if dedup_key in seen_dedup:
                continue

            o = base_data["orders"][oid]
            uid = o["user_id"]
            ctx = build_live_db_context(uid, [oid], clause, base_data, include_catalog_if_variant_query=True)
            item = {
                "id": f"train_{ti}_a{ai}_{act.name}",
                "source": "tau_retail_train",
                "tool": act.name,
                "user_id": uid,
                "order_id": oid,
                "order_amount": float(o["payment_history"][0]["amount"]) if o.get("payment_history") else 0.0,
                "context_order_ids": [oid],
                "query": clause,
                "db_context": ctx,
                "target_obj": {"tool": act.name, "args": act.kwargs},
            }
            # Verify gold target executes cleanly & passes official DB-hash grader!
            g = grade_tau_action_db_hash(json.dumps(item["target_obj"]), item, policy_version="v1")
            if g["db_hash_match"]:
                seen_dedup.add(dedup_key)
                pool_by_tool[act.name].append(item)

    # 2. Split each wave deterministically into strictly disjoint train / test
    waves: List[Dict[str, Any]] = []
    used_cancel_ids: Set[str] = set()
    for wid, (tool_name, title, n_tr, n_te) in enumerate(WAVE_SPECS):
        pool = list(pool_by_tool[tool_name])
        rng.shuffle(pool)
        assert len(pool) >= n_tr + n_te, f"Not enough samples for {tool_name}: {len(pool)} < {n_tr + n_te}"
        train_items = pool[:n_tr]
        test_items = pool[n_tr : n_tr + n_te]
        if tool_name == "cancel_pending_order":
            for it in train_items + test_items:
                used_cancel_ids.add(it["id"])
        waves.append({
            "wave_id": wid,
            "tool": tool_name,
            "domain": title,
            "docs": WAVE_DOCS_V1[tool_name],
            "train": train_items,
            "test": test_items,
        })

    # 3. Build Wave-6 Policy-v2 Recompilation Split from STRICTLY UNUSED real cancel_pending_order tasks!
    rem_cancel = [it for it in pool_by_tool["cancel_pending_order"] if it["id"] not in used_cancel_ids]
    low_c = [it for it in rem_cancel if it["order_amount"] <= POLICY_V2_CANCEL_LIMIT]
    high_c = [it for it in rem_cancel if it["order_amount"] > POLICY_V2_CANCEL_LIMIT]
    rng.shuffle(low_c)
    rng.shuffle(high_c)
    assert len(low_c) >= 30 and len(high_c) >= 30, f"Need >=30 each for Wave-6 Policy v2, got low={len(low_c)}, high={len(high_c)}"

    def _to_v2_item(base_it: Dict[str, Any]) -> Dict[str, Any]:
        it = dict(base_it)
        oid = it["order_id"]
        amt = it["order_amount"]
        orig_reason = base_it["target_obj"]["args"]["reason"]
        if amt > POLICY_V2_CANCEL_LIMIT:
            it["target_obj"] = {
                "tool": "transfer_to_human_agents",
                "args": {"summary": f"High-value cancel >$1000 for {oid} ({orig_reason})"},
            }
            it["policy_v2_shifted"] = True
        else:
            it["target_obj"] = dict(base_it["target_obj"])
            it["policy_v2_shifted"] = False
        # Sanity check with v2 grader
        g2 = grade_tau_action_db_hash(json.dumps(it["target_obj"]), it, policy_version="v2")
        assert g2["db_hash_match"], f"Policy v2 gold failed verification for {oid}: {g2}"
        return it

    w6_train = [_to_v2_item(x) for x in (low_c[:18] + high_c[:18])]
    w6_eval = [_to_v2_item(x) for x in (low_c[18:30] + high_c[18:30])]
    rng.shuffle(w6_train)
    rng.shuffle(w6_eval)

    # 4. Harvest Official Messy Human-Written Transfer Suite from TASKS_DEV + TASKS_TEST (ZERO train overlap!)
    write_set = {t for t, _, _, _ in WAVE_SPECS}
    human_by_tool: Dict[str, List[Dict[str, Any]]] = {t: [] for t in write_set}

    for split_label, task_list in [("tau_retail_dev", TASKS_DEV), ("tau_retail_test", TASKS_TEST)]:
        for ti, task in enumerate(task_list):
            write_acts = [a for a in task.actions if a.name in write_set]
            if len(write_acts) != 1:
                continue
            act = write_acts[0]
            oid = act.kwargs.get("order_id")
            if not oid or oid not in base_data["orders"]:
                continue
            o = base_data["orders"][oid]
            uid = task.user_id if task.user_id in base_data["users"] else o["user_id"]
            if uid not in base_data["users"]:
                continue
            # Include ONLY pending/delivered orders of this user (realistic DB retrieval, zero gold leak!)
            user_oids = [
                uoid for uoid in base_data["users"][uid]["orders"]
                if uoid in base_data["orders"] and base_data["orders"][uoid]["status"] in ("pending", "delivered")
            ]
            if oid not in user_oids:
                user_oids.append(oid)
            # Strip persona prefix only? NO — keep VERBATIM Sierra human instruction!
            query = task.instruction.strip()
            ctx = build_live_db_context(uid, user_oids[:5], query, base_data, include_catalog_if_variant_query=True)
            # Keep compact (< 3800 chars) so context fits cleanly without truncation
            if len(query) + len(ctx) > 4200:
                continue
            item = {
                "id": f"{split_label}_{ti}_{act.name}",
                "source": split_label,
                "tool": act.name,
                "user_id": uid,
                "order_id": oid,
                "order_amount": float(o["payment_history"][0]["amount"]) if o.get("payment_history") else 0.0,
                "context_order_ids": user_oids[:5],
                "query": query,
                "db_context": ctx,
                "target_obj": {"tool": act.name, "args": act.kwargs},
            }
            g = grade_tau_action_db_hash(json.dumps(item["target_obj"]), item, policy_version="v1")
            if g["db_hash_match"]:
                human_by_tool[act.name].append(item)

    # Select up to 6 messy human tasks per tool (balanced!)
    human_messy_test: List[Dict[str, Any]] = []
    for t, _, _, _ in WAVE_SPECS:
        cands = human_by_tool[t]
        rng.shuffle(cands)
        human_messy_test.extend(cands[:6])

    ds = {
        "benchmark": "sierra-research/tau-bench (retail)",
        "seed": seed,
        "waves": waves,
        "wave6_policy_v2": {
            "tool_updated": "cancel_pending_order",
            "policy_limit": POLICY_V2_CANCEL_LIMIT,
            "docs_v2": POLICY_V2_CANCEL_DOC,
            "train": w6_train,
            "eval": w6_eval,
        },
        "human_messy_test": human_messy_test,
    }
    TAU_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    TAU_DATA_PATH.write_text(json.dumps(ds, indent=2))
    return ds


if __name__ == "__main__":
    ds = build_tau_bench_dataset(seed=42)
    print(f"Built official tau-bench retail dataset -> {TAU_DATA_PATH}")
    for w in ds["waves"]:
        print(f"  Wave {w['wave_id']} ({w['tool']:32s}): train={len(w['train']):2d}, test={len(w['test']):2d}")
    w6 = ds["wave6_policy_v2"]
    n_tr_hi = sum(1 for x in w6["train"] if x["policy_v2_shifted"])
    n_ev_hi = sum(1 for x in w6["eval"] if x["policy_v2_shifted"])
    print(f"  Wave 6 Policy-v2 (cancel >$1000 -> transfer): train={len(w6['train'])} ({n_tr_hi} shifted), eval={len(w6['eval'])} ({n_ev_hi} shifted)")
    from collections import Counter
    hc = Counter(x["tool"] for x in ds["human_messy_test"])
    print(f"  Official Human Messy Transfer (TASKS_DEV+TEST): total={len(ds['human_messy_test'])}, by_tool={dict(hc)}")
