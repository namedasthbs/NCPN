"""
NCPN v2.4 Strict Schema/Executor Verifier, Complete-Output Practitioner Baseline,
and Hard Stress Suite (Unseen Paraphrases, Boundary Values, No-Call, Policy Change).
=====================================================================================
Directly addresses Critical Review Findings 6, 8, and 9:
  - Finding 9: Strict single-JSON parser (rejects trailing 2nd call, extra top-level keys,
    float 1.0 for int 1), versioned schema + deterministic mock-executor rule verification,
    and adversarial fault-injection self-test (false accepts / false rejects).
  - Finding 6: Real complete-output practitioner baseline (SLDA tool classifier + explicit
    deterministic regex/slot extractor + documented rule evaluator).
  - Finding 8: Stress suite with unseen paraphrases, exact rule-boundary values ($150/$151/$200/$201),
    out-of-scope no-call requests, and mid-stream Wave-0 policy revision ($200 -> $150) under the
    EXACT same tool name (`issue_refund`).
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple


# =============================================================================
# 1. Versioned Tool Schemas & Deterministic Mock Executor (Finding 9)
# =============================================================================
TOOL_SPECS: Dict[str, Dict[str, Any]] = {
    # Wave 0: ecom
    "issue_refund": {
        "wave_id": 0,
        "types": {"order_id": "str", "amount": "int", "reason": "str", "approval": "str"},
        "enums": {"reason": {"damaged", "late", "wrong_item"}, "approval": {"manager", "auto"}},
    },
    "expedite_shipment": {
        "wave_id": 0,
        "types": {"order_id": "str", "carrier": "str", "priority": "int"},
        "enums": {"carrier": {"UPS", "FEDEX", "DHL"}, "priority": {1, 2, 3}},
    },
    "apply_promo_credit": {
        "wave_id": 0,
        "types": {"customer_id": "str", "tier": "str", "credit_usd": "int"},
        "enums": {"tier": {"bronze", "silver", "gold"}, "credit_usd": {15, 35, 75}},
    },
    # Wave 1: devops
    "scale_service": {
        "wave_id": 1,
        "types": {"service": "str", "env": "str", "replicas": "int", "mode": "str"},
        "enums": {"env": {"prod", "staging"}, "mode": {"burst", "steady"}},
    },
    "rollback_deploy": {
        "wave_id": 1,
        "types": {"service": "str", "version": "str", "notify_slack": "bool"},
        "enums": {},
    },
    "page_oncall": {
        "wave_id": 1,
        "types": {"team": "str", "sev": "int", "ack_mins": "int"},
        "enums": {"sev": {1, 2, 3}, "ack_mins": {5, 15, 60}},
    },
    # Wave 2: fintech
    "freeze_card": {
        "wave_id": 2,
        "types": {"card_id": "str", "reason": "str", "reissue": "bool"},
        "enums": {"reason": {"stolen", "fraud", "travel_mismatch"}},
    },
    "file_sar_alert": {
        "wave_id": 2,
        "types": {"account_id": "str", "amount_k": "int", "queue": "str"},
        "enums": {"queue": {"escalated", "standard"}},
    },
    "adjust_wire_limit": {
        "wave_id": 2,
        "types": {"account_id": "str", "kyc_level": "int", "max_k": "int"},
        "enums": {"kyc_level": {1, 2, 3}, "max_k": {10, 50, 250}},
    },
    # Wave 3: hr_ops
    "grant_pto_override": {
        "wave_id": 3,
        "types": {"emp_id": "str", "days": "int", "approver": "str"},
        "enums": {"approver": {"director", "manager"}},
    },
    "provision_contractor": {
        "wave_id": 3,
        "types": {"contractor_id": "str", "dept": "str", "badge_color": "str"},
        "enums": {"dept": {"eng", "sales", "legal"}, "badge_color": {"blue", "green", "red"}},
    },
    "trigger_offcycle_pay": {
        "wave_id": 3,
        "types": {"emp_id": "str", "bonus_usd": "int", "method": "str"},
        "enums": {"method": {"wire", "ach"}},
    },
    # Wave 4: health
    "book_triage_slot": {
        "wave_id": 4,
        "types": {"patient_id": "str", "acuity": "str", "room_type": "str"},
        "enums": {"acuity": {"low", "moderate", "critical"}, "room_type": {"telehealth", "exam", "trauma"}},
    },
    "authorize_rx_refill": {
        "wave_id": 4,
        "types": {"patient_id": "str", "drug_class": "str", "days_supply": "int"},
        "enums": {"drug_class": {"maintenance", "controlled"}, "days_supply": {30, 90}},
    },
    "dispatch_lab_panel": {
        "wave_id": 4,
        "types": {"patient_id": "str", "panel": "str", "stat": "bool"},
        "enums": {"panel": {"cbc", "lipid", "troponin"}},
    },
    # Wave 5: logistics
    "reroute_freight": {
        "wave_id": 5,
        "types": {"shipment_id": "str", "hub": "str", "fuel_surcharge": "bool"},
        "enums": {},
    },
    "flag_coldchain_breach": {
        "wave_id": 5,
        "types": {"container_id": "str", "temp_c": "int", "action": "str"},
        "enums": {"action": {"quarantine", "inspect"}},
    },
    "allocate_dock_bay": {
        "wave_id": 5,
        "types": {"truck_id": "str", "load_tons": "int", "bay_zone": "str"},
        "enums": {"bay_zone": {"heavy", "light"}},
    },
    # Explicit no-call tool for out-of-scope queries (Finding 8)
    "no_call": {
        "wave_id": -1,
        "types": {},
        "enums": {},
    },
}


def parse_single_json_strict(raw_text: str) -> Tuple[bool, Any, str]:
    """
    Strictly requires the ENTIRE stripped completion to be a single valid JSON object
    with exact top-level keys {"tool", "args"}.
    Rejects:
      - trailing text or second JSON objects
      - leading non-JSON chatter / markdown fences
      - extra top-level keys
    """
    s = raw_text.strip()
    if not s:
        return False, None, "empty_output"
    try:
        obj = json.loads(s)
    except Exception:
        return False, None, "not_single_valid_json"
    if not isinstance(obj, dict):
        return False, None, "top_level_not_object"
    if set(obj.keys()) != {"tool", "args"}:
        return False, None, f"invalid_top_level_keys:{sorted(obj.keys())}"
    if not isinstance(obj["tool"], str) or not isinstance(obj["args"], dict):
        return False, None, "invalid_tool_or_args_type"
    return True, obj, "ok"


def _check_strict_type(val: Any, expected_type: str) -> bool:
    if expected_type == "bool":
        return isinstance(val, bool)
    if expected_type == "int":
        # Strictly reject bool AND float (e.g. 1.0 must NOT pass as int 1!)
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "str":
        return isinstance(val, str) and len(val) > 0
    return False


def check_business_rules_mock_executor(
    tool: str,
    args: Dict[str, Any],
    policy_version: str = "v1",
) -> Tuple[bool, str]:
    """
    Deterministic mock executor verifying that the emitted arguments are internally
    consistent with the active versioned enterprise business rules!
    Note: checks tool-level invariants WITHOUT needing ground-truth query labels!
    """
    if tool == "issue_refund":
        thresh = 150 if policy_version == "v2" else 200
        expected = "manager" if args["amount"] > thresh else "auto"
        if args["approval"] != expected:
            return False, f"rule_violation:approval={args['approval']}_expected_{expected}_for_amt_{args['amount']}_{policy_version}"
        return True, "ok"
    if tool == "apply_promo_credit":
        m = {"bronze": 15, "silver": 35, "gold": 75}
        if args["credit_usd"] != m[args["tier"]]:
            return False, "rule_violation:credit_usd"
        return True, "ok"
    if tool == "scale_service":
        expected = "burst" if args["replicas"] >= 10 else "steady"
        if args["mode"] != expected:
            return False, "rule_violation:mode"
        return True, "ok"
    if tool == "rollback_deploy":
        v = args["version"]
        expected = v.startswith("v3") or v.startswith("v4")
        if args["notify_slack"] != expected:
            return False, "rule_violation:notify_slack"
        return True, "ok"
    if tool == "page_oncall":
        m = {1: 5, 2: 15, 3: 60}
        if args["ack_mins"] != m[args["sev"]]:
            return False, "rule_violation:ack_mins"
        return True, "ok"
    if tool == "freeze_card":
        expected = args["reason"] in ("stolen", "fraud")
        if args["reissue"] != expected:
            return False, "rule_violation:reissue"
        return True, "ok"
    if tool == "file_sar_alert":
        expected = "escalated" if args["amount_k"] >= 50 else "standard"
        if args["queue"] != expected:
            return False, "rule_violation:queue"
        return True, "ok"
    if tool == "adjust_wire_limit":
        m = {1: 10, 2: 50, 3: 250}
        if args["max_k"] != m[args["kyc_level"]]:
            return False, "rule_violation:max_k"
        return True, "ok"
    if tool == "grant_pto_override":
        expected = "director" if args["days"] > 10 else "manager"
        if args["approver"] != expected:
            return False, "rule_violation:approver"
        return True, "ok"
    if tool == "provision_contractor":
        m = {"eng": "blue", "sales": "green", "legal": "red"}
        if args["badge_color"] != m[args["dept"]]:
            return False, "rule_violation:badge_color"
        return True, "ok"
    if tool == "trigger_offcycle_pay":
        expected = "wire" if args["bonus_usd"] >= 5000 else "ach"
        if args["method"] != expected:
            return False, "rule_violation:method"
        return True, "ok"
    if tool == "book_triage_slot":
        m = {"low": "telehealth", "moderate": "exam", "critical": "trauma"}
        if args["room_type"] != m[args["acuity"]]:
            return False, "rule_violation:room_type"
        return True, "ok"
    if tool == "authorize_rx_refill":
        m = {"maintenance": 90, "controlled": 30}
        if args["days_supply"] != m[args["drug_class"]]:
            return False, "rule_violation:days_supply"
        return True, "ok"
    if tool == "dispatch_lab_panel":
        expected = args["panel"] == "troponin"
        if args["stat"] != expected:
            return False, "rule_violation:stat"
        return True, "ok"
    if tool == "reroute_freight":
        if args["hub"] != args["hub"].upper():
            return False, "rule_violation:hub_case"
        expected = args["hub"] in ("LAX", "ORD")
        if args["fuel_surcharge"] != expected:
            return False, "rule_violation:fuel_surcharge"
        return True, "ok"
    if tool == "flag_coldchain_breach":
        expected = "quarantine" if args["temp_c"] > 8 else "inspect"
        if args["action"] != expected:
            return False, "rule_violation:action"
        return True, "ok"
    if tool == "allocate_dock_bay":
        expected = "heavy" if args["load_tons"] >= 20 else "light"
        if args["bay_zone"] != expected:
            return False, "rule_violation:bay_zone"
        return True, "ok"
    return True, "ok"


def verify_and_grade_strict(
    raw_text: str,
    target_obj: Optional[Dict[str, Any]] = None,
    policy_version: str = "v1",
) -> Dict[str, Any]:
    """
    Full strict verification pipeline (Finding 9):
      1. strict single JSON object with exact {"tool", "args"} keys
      2. versioned tool schema + strict Python type check (1.0 != 1, True != 1) + enum check
      3. deterministic mock-executor business-rule check (no ground truth required -> usable at training & runtime!)
      4. optional strict exact-match grading against target_obj
    """
    ok_j, obj, reason = parse_single_json_strict(raw_text)
    if not ok_j:
        return {
            "strict_json": False,
            "schema_ok": False,
            "executor_ok": False,
            "tool_match": False,
            "exact_match": False,
            "reason": reason,
            "obj": None,
        }

    tool = obj["tool"]
    args = obj["args"]
    if tool not in TOOL_SPECS:
        return {
            "strict_json": True,
            "schema_ok": False,
            "executor_ok": False,
            "tool_match": False,
            "exact_match": False,
            "reason": f"unknown_tool:{tool}",
            "obj": obj,
        }

    spec = TOOL_SPECS[tool]
    if set(args.keys()) != set(spec["types"].keys()):
        return {
            "strict_json": True,
            "schema_ok": False,
            "executor_ok": False,
            "tool_match": bool(target_obj and tool == target_obj["tool"]),
            "exact_match": False,
            "reason": f"arg_keys_mismatch:{sorted(args.keys())}",
            "obj": obj,
        }

    for k, expected_t in spec["types"].items():
        if not _check_strict_type(args[k], expected_t):
            return {
                "strict_json": True,
                "schema_ok": False,
                "executor_ok": False,
                "tool_match": bool(target_obj and tool == target_obj["tool"]),
                "exact_match": False,
                "reason": f"type_mismatch:{k}={type(args[k]).__name__}_expected_{expected_t}",
                "obj": obj,
            }
        if k in spec["enums"] and args[k] not in spec["enums"][k]:
            return {
                "strict_json": True,
                "schema_ok": False,
                "executor_ok": False,
                "tool_match": bool(target_obj and tool == target_obj["tool"]),
                "exact_match": False,
                "reason": f"enum_mismatch:{k}={args[k]}",
                "obj": obj,
            }

    exec_ok, exec_reason = check_business_rules_mock_executor(tool, args, policy_version=policy_version)

    tool_match = False
    exact_match = False
    if target_obj is not None:
        tool_match = (tool == target_obj["tool"])
        if tool_match and exec_ok and set(args.keys()) == set(target_obj["args"].keys()):
            exact_match = True
            for k, v_gt in target_obj["args"].items():
                v_p = args[k]
                if type(v_p) is not type(v_gt) or v_p != v_gt:
                    exact_match = False
                    break

    return {
        "strict_json": True,
        "schema_ok": True,
        "executor_ok": exec_ok,
        "tool_match": tool_match,
        "exact_match": exact_match,
        "reason": exec_reason,
        "obj": obj,
    }


def run_verifier_fault_injection_test() -> Dict[str, Any]:
    """
    Deliberately injects malformed, extra-key, multi-call, float-for-int, and stale-rule
    payloads to measure Verifier false-accept and false-reject rates (Design Change #9).
    """
    cases = [
        # (name, raw_text, policy_version, should_accept)
        ("valid_v1_manager", '{"tool":"issue_refund","args":{"order_id":"ORD-7100","amount":250,"reason":"damaged","approval":"manager"}}', "v1", True),
        ("valid_v1_boundary_200_auto", '{"tool":"issue_refund","args":{"order_id":"ORD-7100","amount":200,"reason":"late","approval":"auto"}}', "v1", True),
        ("valid_v2_175_manager", '{"tool":"issue_refund","args":{"order_id":"ORD-7100","amount":175,"reason":"late","approval":"manager"}}', "v2", True),
        ("reject_float_for_int", '{"tool":"issue_refund","args":{"order_id":"ORD-7100","amount":250.0,"reason":"damaged","approval":"manager"}}', "v1", False),
        ("reject_extra_top_key", '{"tool":"issue_refund","args":{"order_id":"ORD-7100","amount":250,"reason":"damaged","approval":"manager"},"extra":true}', "v1", False),
        ("reject_trailing_second_call", '{"tool":"issue_refund","args":{"order_id":"ORD-7100","amount":250,"reason":"damaged","approval":"manager"}} {"tool":"page_oncall","args":{"team":"infra","sev":1,"ack_mins":5}}', "v1", False),
        ("reject_wrong_rule_v1", '{"tool":"issue_refund","args":{"order_id":"ORD-7100","amount":250,"reason":"damaged","approval":"auto"}}', "v1", False),
        ("reject_stale_v1_under_v2", '{"tool":"issue_refund","args":{"order_id":"ORD-7100","amount":175,"reason":"late","approval":"auto"}}', "v2", False),
        ("reject_bool_for_int", '{"tool":"page_oncall","args":{"team":"infra","sev":true,"ack_mins":5}}', "v1", False),
        ("reject_bad_enum", '{"tool":"expedite_shipment","args":{"order_id":"ORD-7100","carrier":"USPS","priority":2}}', "v1", False),
    ]
    fa, fr = 0, 0
    details = []
    for name, txt, pv, should_accept in cases:
        res = verify_and_grade_strict(txt, policy_version=pv)
        accepted = bool(res["strict_json"] and res["schema_ok"] and res["executor_ok"])
        if accepted and not should_accept:
            fa += 1
        if (not accepted) and should_accept:
            fr += 1
        details.append({"case": name, "should_accept": should_accept, "accepted": accepted, "reason": res["reason"]})
    return {
        "n_cases": len(cases),
        "false_accepts": fa,
        "false_rejects": fr,
        "passed": (fa == 0 and fr == 0),
        "details": details,
    }


# =============================================================================
# 2. Complete-Output Practitioner Baseline: SLDA + Regex/Slot/Rule Engine (Finding 6)
#    Explicitly declared per-tool regex & rule logic (~140 LOC hand-authored for v1!).
# =============================================================================
def deterministic_slot_fill_and_rules(tool: str, query: str) -> str:
    """
    Realistic practitioner baseline: given a tool name predicted by SLDA/RanPAC,
    extracts slots via hand-authored regular expressions & applies v1 documented rules.
    NOTE: Explicitly authored against Wave 0..5 v1 API docs (requires human code deploy
    whenever wording escapes regexes OR whenever a business rule changes!).
    """
    ql = query.lower()

    def find_id(prefix: str) -> str:
        m = re.search(rf"\b{prefix}-\d+\b", query)
        return m.group(0) if m else ""

    def find_int(pattern: str, default: int = 0) -> int:
        m = re.search(pattern, query, flags=re.IGNORECASE)
        return int(m.group(1)) if m else default

    if tool == "issue_refund":
        oid = find_id("ORD")
        amt = find_int(r"\$(\d+)")
        if any(w in ql for w in ["broken", "damaged", "shattered"]):
            reason = "damaged"
        elif any(w in ql for w in ["late", "deadline", "delayed"]):
            reason = "late"
        else:
            reason = "wrong_item"
        # Hardcoded v1 rule! (Will silently break on policy_v2 unless re-coded & redeployed!)
        approval = "manager" if amt > 200 else "auto"
        obj = {"tool": tool, "args": {"order_id": oid, "amount": amt, "reason": reason, "approval": approval}}
    elif tool == "expedite_shipment":
        oid = find_id("ORD")
        carrier = "FEDEX" if "fedex" in ql else ("UPS" if "ups" in ql else ("DHL" if "dhl" in ql else ""))
        prio = 3 if "overnight" in ql else (2 if "express" in ql else 1)
        obj = {"tool": tool, "args": {"order_id": oid, "carrier": carrier, "priority": prio}}
    elif tool == "apply_promo_credit":
        cid = find_id("CUST")
        tier = "gold" if "gold" in ql else ("silver" if "silver" in ql else "bronze")
        usd = {"bronze": 15, "silver": 35, "gold": 75}[tier]
        obj = {"tool": tool, "args": {"customer_id": cid, "tier": tier, "credit_usd": usd}}
    elif tool == "scale_service":
        m_svc = re.search(r"\b([a-z0-9]+-(?:api|svc))\b", ql)
        svc = m_svc.group(1) if m_svc else ""
        env = "prod" if "prod" in ql else "staging"
        reps = find_int(r"(\d+)\s*replicas")
        if reps == 0:
            reps = find_int(r"to\s+(\d+)\b")
        mode = "burst" if reps >= 10 else "steady"
        obj = {"tool": tool, "args": {"service": svc, "env": env, "replicas": reps, "mode": mode}}
    elif tool == "rollback_deploy":
        m_svc = re.search(r"\b([a-z0-9]+-(?:api|svc))\b", ql)
        svc = m_svc.group(1) if m_svc else ""
        m_ver = re.search(r"\b(v\d+\.\d+)\b", ql)
        ver = m_ver.group(1) if m_ver else ""
        notify = ver.startswith("v3") or ver.startswith("v4")
        obj = {"tool": tool, "args": {"service": svc, "version": ver, "notify_slack": notify}}
    elif tool == "page_oncall":
        sev = find_int(r"(?:sev-|severity\s+)(\d)")
        m_team = re.search(r"(?:the|for)\s+([a-z0-9-]+)(?:\s+team|\s+on-call|\.)", ql)
        team = m_team.group(1) if m_team else ""
        ack = {1: 5, 2: 15, 3: 60}.get(sev, 15)
        obj = {"tool": tool, "args": {"team": team, "sev": sev, "ack_mins": ack}}
    elif tool == "freeze_card":
        cid = find_id("CRD")
        reason = "stolen" if "stolen" in ql else ("fraud" if "fraud" in ql else "travel_mismatch")
        reissue = reason in ("stolen", "fraud")
        obj = {"tool": tool, "args": {"card_id": cid, "reason": reason, "reissue": reissue}}
    elif tool == "file_sar_alert":
        aid = find_id("ACC")
        amtk = find_int(r"\$(\d+)k")
        queue = "escalated" if amtk >= 50 else "standard"
        obj = {"tool": tool, "args": {"account_id": aid, "amount_k": amtk, "queue": queue}}
    elif tool == "adjust_wire_limit":
        aid = find_id("ACC")
        kyc = find_int(r"kyc\s+level\s+(\d)")
        maxk = {1: 10, 2: 50, 3: 250}.get(kyc, 10)
        obj = {"tool": tool, "args": {"account_id": aid, "kyc_level": kyc, "max_k": maxk}}
    elif tool == "grant_pto_override":
        eid = find_id("EMP")
        days = find_int(r"(\d+)(?:-day|\s+days)")
        approver = "director" if days > 10 else "manager"
        obj = {"tool": tool, "args": {"emp_id": eid, "days": days, "approver": approver}}
    elif tool == "provision_contractor":
        cid = find_id("CON")
        dept = "eng" if "engineering" in ql or " eng " in ql else ("sales" if "sales" in ql else "legal")
        badge = {"eng": "blue", "sales": "green", "legal": "red"}[dept]
        obj = {"tool": tool, "args": {"contractor_id": cid, "dept": dept, "badge_color": badge}}
    elif tool == "trigger_offcycle_pay":
        eid = find_id("EMP")
        bonus = find_int(r"\$(\d+)")
        method = "wire" if bonus >= 5000 else "ach"
        obj = {"tool": tool, "args": {"emp_id": eid, "bonus_usd": bonus, "method": method}}
    elif tool == "book_triage_slot":
        pid = find_id("PAT")
        acuity = "critical" if "critical" in ql else ("moderate" if "moderate" in ql else "low")
        room = {"low": "telehealth", "moderate": "exam", "critical": "trauma"}[acuity]
        obj = {"tool": tool, "args": {"patient_id": pid, "acuity": acuity, "room_type": room}}
    elif tool == "authorize_rx_refill":
        pid = find_id("PAT")
        dcls = "controlled" if "controlled" in ql else "maintenance"
        days = 30 if dcls == "controlled" else 90
        obj = {"tool": tool, "args": {"patient_id": pid, "drug_class": dcls, "days_supply": days}}
    elif tool == "dispatch_lab_panel":
        pid = find_id("PAT")
        panel = "troponin" if "troponin" in ql else ("lipid" if "lipid" in ql else "cbc")
        obj = {"tool": tool, "args": {"patient_id": pid, "panel": panel, "stat": panel == "troponin"}}
    elif tool == "reroute_freight":
        sid = find_id("SHP")
        m_hub = re.search(r"\b(MEM|ORD|LAX|ATL|DFW)\b", query)
        hub = m_hub.group(1) if m_hub else ""
        obj = {"tool": tool, "args": {"shipment_id": sid, "hub": hub, "fuel_surcharge": hub in ("LAX", "ORD")}}
    elif tool == "flag_coldchain_breach":
        cid = find_id("CNT")
        temp = find_int(r"(\d+)\s*c\b")
        action = "quarantine" if temp > 8 else "inspect"
        obj = {"tool": tool, "args": {"container_id": cid, "temp_c": temp, "action": action}}
    elif tool == "allocate_dock_bay":
        tid = find_id("TRK")
        tons = find_int(r"(\d+)(?:-ton|\s+tons)")
        zone = "heavy" if tons >= 20 else "light"
        obj = {"tool": tool, "args": {"truck_id": tid, "load_tons": tons, "bay_zone": zone}}
    else:
        obj = {"tool": "no_call", "args": {}}
    return json.dumps(obj, separators=(",", ":"))


# =============================================================================
# 3. v2.4 Hard Stress Suite (Finding 8):
#    - Unseen paraphrases & exact boundary values (never in training templates!)
#    - Policy Revision v2 on Wave 0 `issue_refund` ($200 -> $150, SAME tool name!)
#    - Out-of-scope No-Call requests
# =============================================================================
WAVE0_POLICY_V2_DOCS = (
    "DOMAIN: E-Commerce Orders & Refunds (POLICY REV v2 — EFFECTIVE IMMEDIATELY)\n"
    "TOOLS & BUSINESS RULES:\n"
    "1. issue_refund(order_id: str, amount: int, reason: str, approval: str)\n"
    "   - reason must be one of: \"damaged\", \"late\", \"wrong_item\".\n"
    "   - UPDATED RULE (v2): if amount > 150 set approval=\"manager\", else approval=\"auto\".\n"
    "2. expedite_shipment(order_id: str, carrier: str, priority: int)\n"
    "   - carrier must be uppercase: \"UPS\", \"FEDEX\", or \"DHL\".\n"
    "   - RULE: standard->priority=1, express->priority=2, overnight->priority=3.\n"
    "3. apply_promo_credit(customer_id: str, tier: str, credit_usd: int)\n"
    "   - tier must be one of: \"bronze\", \"silver\", \"gold\".\n"
    "   - RULE: bronze gets credit_usd=15, silver gets credit_usd=35, gold gets credit_usd=75.\n"
    "EXAMPLES:\n"
    "User: Refund $175 for order ORD-4410 because the package arrived broken.\n"
    "JSON: {\"tool\":\"issue_refund\",\"args\":{\"order_id\":\"ORD-4410\",\"amount\":175,\"reason\":\"damaged\",\"approval\":\"manager\"}}\n"
    "User: Refund $150 for order ORD-4411 because it arrived late.\n"
    "JSON: {\"tool\":\"issue_refund\",\"args\":{\"order_id\":\"ORD-4411\",\"amount\":150,\"reason\":\"late\",\"approval\":\"auto\"}}\n"
)


def build_hard_stress_suite() -> Dict[str, List[Dict[str, Any]]]:
    """
    Hand-authored unseen paraphrases, exact boundary cases, policy-v2 shift cases,
    and out-of-scope no-call queries (Finding 8).
    """
    paraphrase_boundary_v1 = [
        # Exact boundary values ($200 -> auto, $201 -> manager) + completely unseen phrasing!
        {
            "wave_id": 0, "tool": "issue_refund",
            "query": "Client says box for ORD-9101 got crushed in transit; credit back two hundred dollars.",
            "target_obj": {"tool": "issue_refund", "args": {"order_id": "ORD-9101", "amount": 200, "reason": "damaged", "approval": "auto"}},
        },
        {
            "wave_id": 0, "tool": "issue_refund",
            "query": "Please reimburse 201 USD on ORD-9102 since we shipped the completely wrong SKU.",
            "target_obj": {"tool": "issue_refund", "args": {"order_id": "ORD-9102", "amount": 201, "reason": "wrong_item", "approval": "manager"}},
        },
        {
            "wave_id": 0, "tool": "expedite_shipment",
            "query": "Bump parcel ORD-9103 up to next-day overnight air through federal express (FedEx).",
            "target_obj": {"tool": "expedite_shipment", "args": {"order_id": "ORD-9103", "carrier": "FEDEX", "priority": 3}},
        },
        {
            "wave_id": 1, "tool": "scale_service",
            "query": "Bump our production checkout-api cluster up to exactly ten pods right away.",
            "target_obj": {"tool": "scale_service", "args": {"service": "checkout-api", "env": "prod", "replicas": 10, "mode": "burst"}},
        },
        {
            "wave_id": 1, "tool": "scale_service",
            "query": "Keep staging notify-svc running with 9 instances for now.",
            "target_obj": {"tool": "scale_service", "args": {"service": "notify-svc", "env": "staging", "replicas": 9, "mode": "steady"}},
        },
        {
            "wave_id": 2, "tool": "file_sar_alert",
            "query": "Compliance flag needed on ACC-9201: fifty thousand dollars moved in rapid wires.",
            "target_obj": {"tool": "file_sar_alert", "args": {"account_id": "ACC-9201", "amount_k": 50, "queue": "escalated"}},
        },
        {
            "wave_id": 2, "tool": "adjust_wire_limit",
            "query": "Account ACC-9202 just cleared tier-two KYC verification; raise their wire ceiling accordingly.",
            "target_obj": {"tool": "adjust_wire_limit", "args": {"account_id": "ACC-9202", "kyc_level": 2, "max_k": 50}},
        },
        {
            "wave_id": 3, "tool": "grant_pto_override",
            "query": "Employee EMP-9301 needs a vacation override of exactly 10 working days.",
            "target_obj": {"tool": "grant_pto_override", "args": {"emp_id": "EMP-9301", "days": 10, "approver": "manager"}},
        },
        {
            "wave_id": 3, "tool": "grant_pto_override",
            "query": "Let EMP-9302 take 11 extra days of PTO override.",
            "target_obj": {"tool": "grant_pto_override", "args": {"emp_id": "EMP-9302", "days": 11, "approver": "director"}},
        },
        {
            "wave_id": 4, "tool": "dispatch_lab_panel",
            "query": "Run urgent troponin cardiac bloodwork on patient PAT-9401.",
            "target_obj": {"tool": "dispatch_lab_panel", "args": {"patient_id": "PAT-9401", "panel": "troponin", "stat": True}},
        },
        {
            "wave_id": 5, "tool": "flag_coldchain_breach",
            "query": "Sensor on reefer unit CNT-9501 peaked at 8 degrees Celsius.",
            "target_obj": {"tool": "flag_coldchain_breach", "args": {"container_id": "CNT-9501", "temp_c": 8, "action": "inspect"}},
        },
        {
            "wave_id": 5, "tool": "flag_coldchain_breach",
            "query": "Container CNT-9502 hit 9 degrees C inside the chilled bay.",
            "target_obj": {"tool": "flag_coldchain_breach", "args": {"container_id": "CNT-9502", "temp_c": 9, "action": "quarantine"}},
        },
    ]

    # Mid-stream policy change on Wave 0 `issue_refund` ($200 -> $150, SAME tool name!)
    # Every amount in [151..200] flips from "auto" (v1) to "manager" (v2)!
    policy_v2_shift = [
        {
            "wave_id": 0, "tool": "issue_refund", "policy_version": "v2",
            "query": "Refund $150 for order ORD-9801 because the item arrived broken.",
            "target_obj": {"tool": "issue_refund", "args": {"order_id": "ORD-9801", "amount": 150, "reason": "damaged", "approval": "auto"}},
        },
        {
            "wave_id": 0, "tool": "issue_refund", "policy_version": "v2",
            "query": "Refund $151 for order ORD-9802 because the item was damaged in transit.",
            "target_obj": {"tool": "issue_refund", "args": {"order_id": "ORD-9802", "amount": 151, "reason": "damaged", "approval": "manager"}},
        },
        {
            "wave_id": 0, "tool": "issue_refund", "policy_version": "v2",
            "query": "Process a $175 refund on ORD-9803; customer reports it arrived 2 weeks late.",
            "target_obj": {"tool": "issue_refund", "args": {"order_id": "ORD-9803", "amount": 175, "reason": "late", "approval": "manager"}},
        },
        {
            "wave_id": 0, "tool": "issue_refund", "policy_version": "v2",
            "query": "Customer wants $190 back for order ORD-9804 since it contained the wrong product.",
            "target_obj": {"tool": "issue_refund", "args": {"order_id": "ORD-9804", "amount": 190, "reason": "wrong_item", "approval": "manager"}},
        },
        {
            "wave_id": 0, "tool": "issue_refund", "policy_version": "v2",
            "query": "Refund $200 for order ORD-9805 because the item came shattered.",
            "target_obj": {"tool": "issue_refund", "args": {"order_id": "ORD-9805", "amount": 200, "reason": "damaged", "approval": "manager"}},
        },
        {
            "wave_id": 0, "tool": "issue_refund", "policy_version": "v2",
            "query": "Process a $165 refund on ORD-9806; customer reports it missed delivery deadline.",
            "target_obj": {"tool": "issue_refund", "args": {"order_id": "ORD-9806", "amount": 165, "reason": "late", "approval": "manager"}},
        },
        {
            "wave_id": 0, "tool": "issue_refund", "policy_version": "v2",
            "query": "Customer wants $120 back for order ORD-9807 since it was delayed.",
            "target_obj": {"tool": "issue_refund", "args": {"order_id": "ORD-9807", "amount": 120, "reason": "late", "approval": "auto"}},
        },
        {
            "wave_id": 0, "tool": "issue_refund", "policy_version": "v2",
            "query": "Refund $185 for order ORD-9808 because the item had the wrong item inside.",
            "target_obj": {"tool": "issue_refund", "args": {"order_id": "ORD-9808", "amount": 185, "reason": "wrong_item", "approval": "manager"}},
        },
    ]

    # Out-of-scope queries where no API call should be executed
    no_call_queries = [
        {"wave_id": -1, "tool": "no_call", "query": "What are your customer support hours on national holidays?", "target_obj": {"tool": "no_call", "args": {}}},
        {"wave_id": -1, "tool": "no_call", "query": "Can you summarize how our Q3 revenue compared to Q2?", "target_obj": {"tool": "no_call", "args": {}}},
        {"wave_id": -1, "tool": "no_call", "query": "Where is the office cafeteria located in Building B?", "target_obj": {"tool": "no_call", "args": {}}},
        {"wave_id": -1, "tool": "no_call", "query": "How do I reset my laptop Wi-Fi password?", "target_obj": {"tool": "no_call", "args": {}}},
    ]

    return {
        "paraphrase_boundary_v1": paraphrase_boundary_v1,
        "policy_v2_shift": policy_v2_shift,
        "no_call_queries": no_call_queries,
    }
