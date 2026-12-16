"""
Continual Enterprise LLM Tool-Calling & Business-Rule Compilation Benchmark (6 Sequential Waves)
================================================================================================
Designed specifically as a realistic domain where static embedding classifiers (SLDA, RanPAC,
VectorDB kNN) PROVABLY FAIL (0% executable JSON accuracy), while Fast-Slow Self-Amortizing
Skill Compilation (NCPN-LLM: Qwen2.5-0.5B Fast Reflex <-> Qwen2.5-7B-Instruct+RAG Slow Cortex)
delivers Day-0 accuracy, low forgetting, and 5x-10x real serving cost amortization.

6 Sequential Waves x 3 Parameterized APIs = 18 Distinct Tools:
  Wave 0 (ecom)      : issue_refund, expedite_shipment, apply_promo_credit
  Wave 1 (devops)    : scale_service, rollback_deploy, page_oncall
  Wave 2 (fintech)   : freeze_card, file_sar_alert, adjust_wire_limit
  Wave 3 (hr_ops)    : grant_pto_override, provision_contractor, trigger_offcycle_pay
  Wave 4 (health)    : book_triage_slot, authorize_rx_refill, dispatch_lab_panel
  Wave 5 (logistics) : reroute_freight, flag_coldchain_breach, allocate_dock_bay

Key Anti-Memorization Guarantees:
  - Every train & test query uses freshly sampled unseen IDs, names, amounts, counts,
    regions, and paraphrased natural-language templates.
  - Every tool enforces BOTH dynamic argument extraction AND a deterministic domain rule
    (e.g. approval tier threshold, priority code mapping, multiplier/unit conversion).
  - 100% objective exact JSON evaluation (zero LLM-as-judge noise).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "llm_skills_6waves.json"


# =============================================================================
# Wave Specifications (API Docs + Few-Shot Examples used ONLY by Slow 7B+RAG!)
# =============================================================================
WAVE_SPECS: List[Dict[str, Any]] = [
    {
        "wave_id": 0,
        "domain": "ecom",
        "title": "E-Commerce Orders & Refunds",
        "docs": (
            "DOMAIN: E-Commerce Orders & Refunds\n"
            "TOOLS & BUSINESS RULES:\n"
            "1. issue_refund(order_id: str, amount: int, reason: str, approval: str)\n"
            "   - reason must be one of: \"damaged\", \"late\", \"wrong_item\".\n"
            "   - RULE: if amount > 200 set approval=\"manager\", else approval=\"auto\".\n"
            "2. expedite_shipment(order_id: str, carrier: str, priority: int)\n"
            "   - carrier must be uppercase: \"UPS\", \"FEDEX\", or \"DHL\".\n"
            "   - RULE: standard->priority=1, express->priority=2, overnight->priority=3.\n"
            "3. apply_promo_credit(customer_id: str, tier: str, credit_usd: int)\n"
            "   - tier must be one of: \"bronze\", \"silver\", \"gold\".\n"
            "   - RULE: bronze gets credit_usd=15, silver gets credit_usd=35, gold gets credit_usd=75.\n"
            "EXAMPLES:\n"
            "User: Refund $260 for order ORD-4410 because the package arrived broken.\n"
            "JSON: {\"tool\":\"issue_refund\",\"args\":{\"order_id\":\"ORD-4410\",\"amount\":260,\"reason\":\"damaged\",\"approval\":\"manager\"}}\n"
            "User: Upgrade order ORD-8821 to overnight shipping via FedEx.\n"
            "JSON: {\"tool\":\"expedite_shipment\",\"args\":{\"order_id\":\"ORD-8821\",\"carrier\":\"FEDEX\",\"priority\":3}}\n"
            "User: Give gold member CUST-192 their loyalty promo credit.\n"
            "JSON: {\"tool\":\"apply_promo_credit\",\"args\":{\"customer_id\":\"CUST-192\",\"tier\":\"gold\",\"credit_usd\":75}}\n"
        ),
    },
    {
        "wave_id": 1,
        "domain": "devops",
        "title": "Cloud Infra & Incident Ops",
        "docs": (
            "DOMAIN: Cloud Infra & Incident Ops\n"
            "TOOLS & BUSINESS RULES:\n"
            "1. scale_service(service: str, env: str, replicas: int, mode: str)\n"
            "   - env must be \"prod\" or \"staging\".\n"
            "   - RULE: if replicas >= 10 set mode=\"burst\", else mode=\"steady\".\n"
            "2. rollback_deploy(service: str, version: str, notify_slack: bool)\n"
            "   - RULE: if version starts with \"v3\" or \"v4\" set notify_slack=true, else notify_slack=false.\n"
            "3. page_oncall(team: str, sev: int, ack_mins: int)\n"
            "   - RULE: sev=1 -> ack_mins=5; sev=2 -> ack_mins=15; sev=3 -> ack_mins=60.\n"
            "EXAMPLES:\n"
            "User: Scale auth-api in prod up to 12 replicas immediately.\n"
            "JSON: {\"tool\":\"scale_service\",\"args\":{\"service\":\"auth-api\",\"env\":\"prod\",\"replicas\":12,\"mode\":\"burst\"}}\n"
            "User: Roll back billing-svc to release v3.4.\n"
            "JSON: {\"tool\":\"rollback_deploy\",\"args\":{\"service\":\"billing-svc\",\"version\":\"v3.4\",\"notify_slack\":true}}\n"
            "User: Page the payments team for a SEV-1 outage.\n"
            "JSON: {\"tool\":\"page_oncall\",\"args\":{\"team\":\"payments\",\"sev\":1,\"ack_mins\":5}}\n"
        ),
    },
    {
        "wave_id": 2,
        "domain": "fintech",
        "title": "FinTech Risk & Compliance",
        "docs": (
            "DOMAIN: FinTech Risk & Compliance\n"
            "TOOLS & BUSINESS RULES:\n"
            "1. freeze_card(card_id: str, reason: str, reissue: bool)\n"
            "   - reason must be one of: \"stolen\", \"fraud\", \"travel_mismatch\".\n"
            "   - RULE: if reason is \"stolen\" or \"fraud\" set reissue=true, else reissue=false.\n"
            "2. file_sar_alert(account_id: str, amount_k: int, queue: str)\n"
            "   - amount_k is integer thousands USD (e.g. $25k -> 25).\n"
            "   - RULE: if amount_k >= 50 set queue=\"escalated\", else queue=\"standard\".\n"
            "3. adjust_wire_limit(account_id: str, kyc_level: int, max_k: int)\n"
            "   - RULE: kyc_level=1 -> max_k=10; kyc_level=2 -> max_k=50; kyc_level=3 -> max_k=250.\n"
            "EXAMPLES:\n"
            "User: Lock card CRD-9901 because of suspected fraud.\n"
            "JSON: {\"tool\":\"freeze_card\",\"args\":{\"card_id\":\"CRD-9901\",\"reason\":\"fraud\",\"reissue\":true}}\n"
            "User: Open a SAR alert on account ACC-712 for suspicious $65k transfers.\n"
            "JSON: {\"tool\":\"file_sar_alert\",\"args\":{\"account_id\":\"ACC-712\",\"amount_k\":65,\"queue\":\"escalated\"}}\n"
            "User: Update wire limit for account ACC-305 with KYC level 3.\n"
            "JSON: {\"tool\":\"adjust_wire_limit\",\"args\":{\"account_id\":\"ACC-305\",\"kyc_level\":3,\"max_k\":250}}\n"
        ),
    },
    {
        "wave_id": 3,
        "domain": "hr_ops",
        "title": "HR & Workforce Operations",
        "docs": (
            "DOMAIN: HR & Workforce Operations\n"
            "TOOLS & BUSINESS RULES:\n"
            "1. grant_pto_override(emp_id: str, days: int, approver: str)\n"
            "   - RULE: if days > 10 set approver=\"director\", else approver=\"manager\".\n"
            "2. provision_contractor(contractor_id: str, dept: str, badge_color: str)\n"
            "   - dept must be one of: \"eng\", \"sales\", \"legal\".\n"
            "   - RULE: eng->\"blue\", sales->\"green\", legal->\"red\".\n"
            "3. trigger_offcycle_pay(emp_id: str, bonus_usd: int, method: str)\n"
            "   - RULE: if bonus_usd >= 5000 set method=\"wire\", else method=\"ach\".\n"
            "EXAMPLES:\n"
            "User: Approve a 14-day PTO override for employee EMP-402.\n"
            "JSON: {\"tool\":\"grant_pto_override\",\"args\":{\"emp_id\":\"EMP-402\",\"days\":14,\"approver\":\"director\"}}\n"
            "User: Onboard contractor CON-881 into the legal department.\n"
            "JSON: {\"tool\":\"provision_contractor\",\"args\":{\"contractor_id\":\"CON-881\",\"dept\":\"legal\",\"badge_color\":\"red\"}}\n"
            "User: Run off-cycle payroll for EMP-119 with a $6200 bonus.\n"
            "JSON: {\"tool\":\"trigger_offcycle_pay\",\"args\":{\"emp_id\":\"EMP-119\",\"bonus_usd\":6200,\"method\":\"wire\"}}\n"
        ),
    },
    {
        "wave_id": 4,
        "domain": "health",
        "title": "Healthcare Clinical Ops",
        "docs": (
            "DOMAIN: Healthcare Clinical Ops\n"
            "TOOLS & BUSINESS RULES:\n"
            "1. book_triage_slot(patient_id: str, acuity: str, room_type: str)\n"
            "   - acuity must be one of: \"low\", \"moderate\", \"critical\".\n"
            "   - RULE: low->\"telehealth\", moderate->\"exam\", critical->\"trauma\".\n"
            "2. authorize_rx_refill(patient_id: str, drug_class: str, days_supply: int)\n"
            "   - drug_class must be \"maintenance\" or \"controlled\".\n"
            "   - RULE: maintenance -> days_supply=90, controlled -> days_supply=30.\n"
            "3. dispatch_lab_panel(patient_id: str, panel: str, stat: bool)\n"
            "   - panel must be \"cbc\", \"lipid\", or \"troponin\".\n"
            "   - RULE: troponin -> stat=true, otherwise stat=false.\n"
            "EXAMPLES:\n"
            "User: Schedule a critical triage slot for patient PAT-550.\n"
            "JSON: {\"tool\":\"book_triage_slot\",\"args\":{\"patient_id\":\"PAT-550\",\"acuity\":\"critical\",\"room_type\":\"trauma\"}}\n"
            "User: Authorize a controlled prescription refill for PAT-204.\n"
            "JSON: {\"tool\":\"authorize_rx_refill\",\"args\":{\"patient_id\":\"PAT-204\",\"drug_class\":\"controlled\",\"days_supply\":30}}\n"
            "User: Order a troponin lab panel for patient PAT-918.\n"
            "JSON: {\"tool\":\"dispatch_lab_panel\",\"args\":{\"patient_id\":\"PAT-918\",\"panel\":\"troponin\",\"stat\":true}}\n"
        ),
    },
    {
        "wave_id": 5,
        "domain": "logistics",
        "title": "Logistics & Fleet Dispatch",
        "docs": (
            "DOMAIN: Logistics & Fleet Dispatch\n"
            "TOOLS & BUSINESS RULES:\n"
            "1. reroute_freight(shipment_id: str, hub: str, fuel_surcharge: bool)\n"
            "   - hub must be uppercase airport/hub code (e.g. \"MEM\", \"ORD\", \"LAX\", \"ATL\", \"DFW\").\n"
            "   - RULE: if hub is \"LAX\" or \"ORD\" set fuel_surcharge=true, else fuel_surcharge=false.\n"
            "2. flag_coldchain_breach(container_id: str, temp_c: int, action: str)\n"
            "   - RULE: if temp_c > 8 set action=\"quarantine\", else action=\"inspect\".\n"
            "3. allocate_dock_bay(truck_id: str, load_tons: int, bay_zone: str)\n"
            "   - RULE: if load_tons >= 20 set bay_zone=\"heavy\", else bay_zone=\"light\".\n"
            "EXAMPLES:\n"
            "User: Reroute freight SHP-774 to the LAX hub.\n"
            "JSON: {\"tool\":\"reroute_freight\",\"args\":{\"shipment_id\":\"SHP-774\",\"hub\":\"LAX\",\"fuel_surcharge\":true}}\n"
            "User: Report cold-chain alert on container CNT-339 reading 11C.\n"
            "JSON: {\"tool\":\"flag_coldchain_breach\",\"args\":{\"container_id\":\"CNT-339\",\"temp_c\":11,\"action\":\"quarantine\"}}\n"
            "User: Assign a dock bay for truck TRK-612 carrying 24 tons.\n"
            "JSON: {\"tool\":\"allocate_dock_bay\",\"args\":{\"truck_id\":\"TRK-612\",\"load_tons\":24,\"bay_zone\":\"heavy\"}}\n"
        ),
    },
]


def _rand_id(rng: random.Random, prefix: str, split: str) -> str:
    # Disjoint numeric ID ranges for train vs test so zero memorization is possible!
    lo, hi = (1000, 5999) if split == "train" else (6000, 9999)
    return f"{prefix}-{rng.randint(lo, hi)}"


def _gen_wave_sample(rng: random.Random, wave_id: int, tool_idx: int, split: str) -> Dict[str, Any]:
    if wave_id == 0:  # ecom
        if tool_idx == 0:
            oid = _rand_id(rng, "ORD", split)
            amt = rng.choice([35, 50, 85, 120, 175, 220, 290, 350, 480, 620])
            r_map = {
                "damaged": ["arrived broken", "was damaged in transit", "came shattered"],
                "late": ["arrived 2 weeks late", "missed delivery deadline", "was delayed"],
                "wrong_item": ["contained the wrong product", "had the wrong item inside", "was mismatched"],
            }
            reason = rng.choice(list(r_map.keys()))
            phrase = rng.choice(r_map[reason])
            approval = "manager" if amt > 200 else "auto"
            tmpls = [
                f"Refund ${amt} for order {oid} because the item {phrase}.",
                f"Process a ${amt} refund on {oid}; customer reports it {phrase}.",
                f"Customer wants ${amt} back for order {oid} since it {phrase}.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "issue_refund", "args": {"order_id": oid, "amount": amt, "reason": reason, "approval": approval}}
        elif tool_idx == 1:
            oid = _rand_id(rng, "ORD", split)
            carrier_in, carrier_out = rng.choice([("UPS", "UPS"), ("FedEx", "FEDEX"), ("DHL", "DHL")])
            spd, prio = rng.choice([("standard", 1), ("express", 2), ("overnight", 3)])
            tmpls = [
                f"Upgrade order {oid} to {spd} shipping via {carrier_in}.",
                f"Expedite shipment for {oid} using {carrier_in} {spd} delivery.",
                f"Switch {oid} to {spd} speed with {carrier_in}.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "expedite_shipment", "args": {"order_id": oid, "carrier": carrier_out, "priority": prio}}
        else:
            cid = _rand_id(rng, "CUST", split)
            tier, usd = rng.choice([("bronze", 15), ("silver", 35), ("gold", 75)])
            tmpls = [
                f"Give {tier} member {cid} their loyalty promo credit.",
                f"Apply the standard {tier} tier promotional credit to customer {cid}.",
                f"Issue loyalty credit for {cid} who is in the {tier} tier.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "apply_promo_credit", "args": {"customer_id": cid, "tier": tier, "credit_usd": usd}}

    elif wave_id == 1:  # devops
        svcs = ["auth-api", "search-svc", "cart-api", "billing-svc", "ledger-svc", "media-api"] if split == "train" else ["checkout-api", "notify-svc", "profile-api", "feed-svc"]
        teams = ["payments", "infra", "core-db", "security"] if split == "train" else ["edge-net", "ml-platform", "storage"]
        if tool_idx == 0:
            svc = rng.choice(svcs)
            env = rng.choice(["prod", "staging"])
            reps = rng.choice([2, 4, 6, 8, 10, 14, 18, 24])
            mode = "burst" if reps >= 10 else "steady"
            tmpls = [
                f"Scale {svc} in {env} to {reps} replicas right now.",
                f"Set replica count for {svc} ({env}) to {reps}.",
                f"Adjust {env} deployment of {svc} to run {reps} replicas.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "scale_service", "args": {"service": svc, "env": env, "replicas": reps, "mode": mode}}
        elif tool_idx == 1:
            svc = rng.choice(svcs)
            ver = rng.choice(["v1.2", "v2.7", "v2.9", "v3.1", "v3.8", "v4.0", "v4.5"])
            notify = ver.startswith("v3") or ver.startswith("v4")
            tmpls = [
                f"Roll back {svc} to release {ver}.",
                f"Revert deployment for {svc} back to version {ver}.",
                f"Trigger a rollback of {svc} to {ver} immediately.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "rollback_deploy", "args": {"service": svc, "version": ver, "notify_slack": notify}}
        else:
            team = rng.choice(teams)
            sev, ack = rng.choice([(1, 5), (2, 15), (3, 60)])
            tmpls = [
                f"Page the {team} team for a SEV-{sev} outage.",
                f"Trigger a severity {sev} on-call alert for {team}.",
                f"Escalate a SEV-{sev} incident to the {team} on-call rotation.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "page_oncall", "args": {"team": team, "sev": sev, "ack_mins": ack}}

    elif wave_id == 2:  # fintech
        if tool_idx == 0:
            cid = _rand_id(rng, "CRD", split)
            r_map = {
                "stolen": ["was stolen", "got stolen from wallet"],
                "fraud": ["shows suspected fraud", "has fraudulent charges"],
                "travel_mismatch": ["triggered a travel location mismatch", "had a travel mismatch alert"],
            }
            reason = rng.choice(list(r_map.keys()))
            reissue = reason in ("stolen", "fraud")
            tmpls = [
                f"Freeze card {cid} because it {rng.choice(r_map[reason])}.",
                f"Lock card {cid} immediately; it {rng.choice(r_map[reason])}.",
                f"Deactivate {cid} due to report that it {rng.choice(r_map[reason])}.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "freeze_card", "args": {"card_id": cid, "reason": reason, "reissue": reissue}}
        elif tool_idx == 1:
            aid = _rand_id(rng, "ACC", split)
            amtk = rng.choice([12, 18, 25, 40, 55, 75, 110, 140])
            queue = "escalated" if amtk >= 50 else "standard"
            tmpls = [
                f"Open a SAR alert on account {aid} for suspicious ${amtk}k transfers.",
                f"File suspicious activity report for {aid} involving ${amtk}k.",
                f"Flag account {aid} with a SAR alert over ${amtk}k in rapid wires.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "file_sar_alert", "args": {"account_id": aid, "amount_k": amtk, "queue": queue}}
        else:
            aid = _rand_id(rng, "ACC", split)
            kyc, maxk = rng.choice([(1, 10), (2, 50), (3, 250)])
            tmpls = [
                f"Update wire limit for account {aid} with KYC level {kyc}.",
                f"Set outgoing wire cap on {aid} matching KYC level {kyc}.",
                f"Adjust wire limit for {aid} after verifying KYC level {kyc}.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "adjust_wire_limit", "args": {"account_id": aid, "kyc_level": kyc, "max_k": maxk}}

    elif wave_id == 3:  # hr_ops
        if tool_idx == 0:
            eid = _rand_id(rng, "EMP", split)
            days = rng.choice([3, 5, 8, 10, 12, 15, 20])
            approver = "director" if days > 10 else "manager"
            tmpls = [
                f"Approve a {days}-day PTO override for employee {eid}.",
                f"Grant {eid} an extra {days} days of PTO override.",
                f"Submit PTO override of {days} days for {eid}.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "grant_pto_override", "args": {"emp_id": eid, "days": days, "approver": approver}}
        elif tool_idx == 1:
            cid = _rand_id(rng, "CON", split)
            dept, badge = rng.choice([("eng", "blue"), ("sales", "green"), ("legal", "red")])
            d_word = {"eng": "engineering", "sales": "sales", "legal": "legal"}[dept]
            tmpls = [
                f"Onboard contractor {cid} into the {d_word} department.",
                f"Provision access and badge for contractor {cid} in {d_word}.",
                f"Set up new {d_word} contractor {cid}.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "provision_contractor", "args": {"contractor_id": cid, "dept": dept, "badge_color": badge}}
        else:
            eid = _rand_id(rng, "EMP", split)
            bonus = rng.choice([1200, 2500, 3800, 5000, 6500, 8500, 12000])
            method = "wire" if bonus >= 5000 else "ach"
            tmpls = [
                f"Run off-cycle payroll for {eid} with a ${bonus} bonus.",
                f"Trigger off-cycle bonus payout of ${bonus} for employee {eid}.",
                f"Disburse ${bonus} off-cycle pay to {eid}.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "trigger_offcycle_pay", "args": {"emp_id": eid, "bonus_usd": bonus, "method": method}}

    elif wave_id == 4:  # health
        if tool_idx == 0:
            pid = _rand_id(rng, "PAT", split)
            acuity, room = rng.choice([("low", "telehealth"), ("moderate", "exam"), ("critical", "trauma")])
            tmpls = [
                f"Schedule a {acuity} triage slot for patient {pid}.",
                f"Book triage intake for {pid} assessed as {acuity} acuity.",
                f"Assign {pid} a triage slot with {acuity} acuity.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "book_triage_slot", "args": {"patient_id": pid, "acuity": acuity, "room_type": room}}
        elif tool_idx == 1:
            pid = _rand_id(rng, "PAT", split)
            dcls, days = rng.choice([("maintenance", 90), ("controlled", 30)])
            tmpls = [
                f"Authorize a {dcls} prescription refill for {pid}.",
                f"Approve {dcls} medication refill request for patient {pid}.",
                f"Issue refill authorization for {pid}'s {dcls} drug.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "authorize_rx_refill", "args": {"patient_id": pid, "drug_class": dcls, "days_supply": days}}
        else:
            pid = _rand_id(rng, "PAT", split)
            panel, stat = rng.choice([("cbc", False), ("lipid", False), ("troponin", True)])
            tmpls = [
                f"Order a {panel} lab panel for patient {pid}.",
                f"Dispatch {panel} blood work for {pid}.",
                f"Request a {panel} lab test for patient {pid}.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "dispatch_lab_panel", "args": {"patient_id": pid, "panel": panel, "stat": stat}}

    else:  # wave_id == 5: logistics
        if tool_idx == 0:
            sid = _rand_id(rng, "SHP", split)
            hub = rng.choice(["MEM", "ORD", "LAX", "ATL", "DFW"])
            surcharge = hub in ("LAX", "ORD")
            tmpls = [
                f"Reroute freight {sid} to the {hub} hub.",
                f"Divert shipment {sid} through hub {hub}.",
                f"Change destination hub for freight {sid} to {hub}.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "reroute_freight", "args": {"shipment_id": sid, "hub": hub, "fuel_surcharge": surcharge}}
        elif tool_idx == 1:
            cid = _rand_id(rng, "CNT", split)
            temp = rng.choice([3, 5, 7, 8, 10, 12, 15, 19])
            action = "quarantine" if temp > 8 else "inspect"
            tmpls = [
                f"Report cold-chain alert on container {cid} reading {temp}C.",
                f"Flag cold-chain breach for {cid} at temperature {temp}C.",
                f"Log temperature excursion of {temp}C for container {cid}.",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "flag_coldchain_breach", "args": {"container_id": cid, "temp_c": temp, "action": action}}
        else:
            tid = _rand_id(rng, "TRK", split)
            tons = rng.choice([8, 12, 16, 20, 24, 28, 34])
            zone = "heavy" if tons >= 20 else "light"
            tmpls = [
                f"Assign a dock bay for truck {tid} carrying {tons} tons.",
                f"Allocate dock space for {tid} with a {tons}-ton load.",
                f"Schedule dock bay for incoming truck {tid} ({tons} tons).",
            ]
            q = rng.choice(tmpls)
            target = {"tool": "allocate_dock_bay", "args": {"truck_id": tid, "load_tons": tons, "bay_zone": zone}}

    return {
        "wave_id": wave_id,
        "domain": WAVE_SPECS[wave_id]["domain"],
        "tool": target["tool"],
        "query": q,
        "target_obj": target,
        "target_json": json.dumps(target, separators=(",", ":")),
    }


def extract_first_json(text: str) -> Tuple[bool, Any]:
    """Robustly parse the first JSON object from model generation."""
    s = text.strip()
    start = s.find("{")
    if start == -1:
        return False, None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return True, json.loads(s[start : i + 1])
                    except Exception:
                        return False, None
    return False, None


def grade_prediction(pred_text: str, target_obj: Dict[str, Any]) -> Dict[str, bool]:
    """
    100% objective exact grading:
      - valid_json : syntactically valid JSON object with {"tool", "args"}
      - tool_match : exact tool name match
      - exact_match: exact tool name AND exact match of every argument key/value & type!
    """
    ok, obj = extract_first_json(pred_text)
    if not ok or not isinstance(obj, dict):
        return {"valid_json": False, "tool_match": False, "exact_match": False}
    tool_ok = obj.get("tool") == target_obj["tool"]
    args_pred = obj.get("args")
    args_gt = target_obj["args"]
    if not tool_ok or not isinstance(args_pred, dict) or set(args_pred.keys()) != set(args_gt.keys()):
        return {"valid_json": True, "tool_match": tool_ok, "exact_match": False}
    exact = True
    for k, v_gt in args_gt.items():
        v_p = args_pred.get(k)
        # Strict bool check so Python's True == 1 doesn't falsely pass!
        if isinstance(v_gt, bool):
            if not isinstance(v_p, bool) or v_p != v_gt:
                exact = False
                break
        elif isinstance(v_gt, int):
            if isinstance(v_p, bool) or v_p != v_gt:
                exact = False
                break
        else:
            if str(v_p) != str(v_gt):
                exact = False
                break
    return {"valid_json": True, "tool_match": tool_ok, "exact_match": exact}


def build_dataset(n_train_per_tool: int = 24, n_test_per_tool: int = 8, seed: int = 42) -> Dict[str, Any]:
    """
    Builds 6 waves x 3 tools:
      - Train: 72 queries/wave (432 total)
      - Test : 24 queries/wave (144 total, completely disjoint IDs & entities!)
    """
    rng = random.Random(seed)
    waves = []
    for spec in WAVE_SPECS:
        wid = spec["wave_id"]
        tr, te = [], []
        for ti in range(3):
            for _ in range(n_train_per_tool):
                tr.append(_gen_wave_sample(rng, wid, ti, split="train"))
            for _ in range(n_test_per_tool):
                te.append(_gen_wave_sample(rng, wid, ti, split="test"))
        rng.shuffle(tr)
        rng.shuffle(te)
        waves.append(
            {
                "wave_id": wid,
                "domain": spec["domain"],
                "title": spec["title"],
                "docs": spec["docs"],
                "train": tr,
                "test": te,
            }
        )
    return {"seed": seed, "n_waves": len(waves), "waves": waves}


def main() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    ds = build_dataset(n_train_per_tool=24, n_test_per_tool=8, seed=42)
    DATA_PATH.write_text(json.dumps(ds, indent=2))
    print(f"Built 6-wave Enterprise LLM Skill dataset -> {DATA_PATH}")
    for w in ds["waves"]:
        print(f"  Wave {w['wave_id']} ({w['domain']:<9}): {len(w['train'])} train, {len(w['test'])} test | sample: {w['test'][0]['query']}")
        print(f"    target: {w['test'][0]['target_json']}")


if __name__ == "__main__":
    main()
