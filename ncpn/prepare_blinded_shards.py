"""
Prepares 4 strictly blinded prompt shards (ZERO gold labels) for parallel Gemini 4 Neon
teacher trace generation across Retail (61), Airline (15), and 5-Shape Policy Shifts (180).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUITE_PATH = ROOT / "data" / "ncpn_v25_public_and_policy_suite.json"
SHARD_DIR = ROOT / "data" / "teacher_shards"


def main() -> None:
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    SHARD_DIR.mkdir(parents=True, exist_ok=True)

    # Shard 0: Retail messy 0..30
    # Shard 1: Retail messy 31..60
    # Shard 2: Airline messy (15)
    # Shard 3: 5-Shape Policy Shift train+eval (180)
    retail = [
        {"task_id": x["task_id"], "domain": "tau_retail", "query": x["query"]}
        for x in suite["retail_messy_human"]
    ]
    airline = [
        {"task_id": x["task_id"], "domain": "tau_airline", "query": x["query"]}
        for x in suite["airline_messy_human"]
    ]
    policy = []
    for shape_name, block in suite["policy_shift_5shapes"].items():
        for split in ("train", "eval"):
            for x in block[split]:
                policy.append({
                    "task_id": x["task_id"],
                    "domain": f"policy_{shape_name}",
                    "policy_doc": block["policy_doc"],
                    "query": x["query"],
                })

    shards = {
        "shard_0_retail_a.json": retail[:31],
        "shard_1_retail_b.json": retail[31:],
        "shard_2_airline.json": airline,
        "shard_3_policy5.json": policy,
    }
    for fname, data in shards.items():
        out = SHARD_DIR / fname
        out.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Wrote {out.name}: {len(data)} blinded tasks")


if __name__ == "__main__":
    main()
