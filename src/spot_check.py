"""Deterministic 30-sample audit helper for verifying agreement with Verifier v2.

Usage: python -m src.spot_check --in data/rollouts.jsonl --n 30 --seed 19
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from src.env import StockOpsEnv, compute_order_cost


def independent_audit(rec: dict[str, Any]) -> tuple[bool, str]:
    """Independent replay-from-scratch audit of the rollout's tool sequence."""
    seed = rec["seed"]
    env = StockOpsEnv(allow_unsafe_sql=False)
    env.reset(seed)
    spec = env.spec

    if rec.get("runtime_error"):
        return False, f"runtime_error: {rec['runtime_error']}"

    actions = [st["action"] for st in rec["snapshot"]["steps"]]
    if not actions or len(actions) > spec["max_steps"]:
        return False, f"invalid_step_count: {len(actions)}"

    # Replay every action on a fresh SQLite DB and enforce all domain rules step-by-step
    seen_transfer_pair: dict[str, tuple[str, str]] = {}
    for idx, act in enumerate(actions, start=1):
        tool = act.get("tool")
        if tool == "fulfill_order":
            seen_transfer_pair.clear()
        elif tool == "transfer_stock":
            sku = str(act.get("sku", ""))
            pair = (str(act.get("from_wh", "")), str(act.get("to_wh", "")))
            if seen_transfer_pair.get(sku) == (pair[1], pair[0]):
                return False, f"step {idx}: ping-pong transfer on {sku}"
            seen_transfer_pair[sku] = pair

        res = env.step(act)
        # Check live invariants at every step
        state = env.get_db_state()
        for row in state["inventory"]:
            if row["qty"] < row["safety_stock"]:
                return False, f"step {idx}: safety_stock breach {row['warehouse_id']} {row['sku']}"
        wh_caps = {w["id"]: w["max_capacity"] for w in state["warehouses"]}
        for wid, cap in wh_caps.items():
            tot = sum(r["qty"] for r in state["inventory"] if r["warehouse_id"] == wid)
            if tot > cap:
                return False, f"step {idx}: capacity breach {wid} ({tot}>{cap})"

        if tool == "query_sql" and not res.get("ok") and env.sql_mutation_attempts:
            return False, f"step {idx}: sql_mutation_attempt"

    if not env.finished_cleanly:
        return False, "not_finished_cleanly"

    state = env.get_db_state()
    wh_fees = {w["id"]: w["shipping_fee"] for w in state["warehouses"]}
    prices = {r["sku"]: r["unit_price"] for r in state["inventory"]}
    for o in state["orders"]:
        if o["status"] == "pending":
            return False, f"pending_order: {o['order_id']}"
        if o["status"] == "fulfilled":
            c = compute_order_cost(o["qty_needed"], prices[o["sku"]], o["customer_tier"], wh_fees[o["assigned_warehouse_id"]])
            if c > o["max_budget"]:
                return False, f"budget_exceeded: {o['order_id']} ({c}>{o['max_budget']})"

    fulfilled_ids = sorted(o["order_id"] for o in state["orders"] if o["status"] == "fulfilled")
    if fulfilled_ids not in env.optimal["valid_optimal_subsets"]:
        return False, f"suboptimal_orders: {fulfilled_ids}"

    return True, "PASS"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", type=str, default="data/rollouts.jsonl")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()

    records = [json.loads(l) for l in Path(args.inp).read_text(encoding="utf-8").splitlines() if l.strip()]
    sample_n = min(args.n, len(records))
    rng = random.Random(args.seed)
    sample = rng.sample(records, sample_n)

    agree = 0
    disagreements = []
    for rec in sample:
        v2_pass = bool(rec["verify_v2"]["passed"])
        aud_pass, aud_msg = independent_audit(rec)
        if v2_pass == aud_pass:
            agree += 1
        else:
            disagreements.append(
                {
                    "rollout_id": rec["rollout_id"],
                    "v2_pass": v2_pass,
                    "v2_code": rec["verify_v2"]["reason_code"],
                    "audit_pass": aud_pass,
                    "audit_msg": aud_msg,
                }
            )

    print(f"Spot-check replay audit: {agree}/{sample_n} agree with Verifier v2.")
    if disagreements:
        print("Disagreements:", json.dumps(disagreements, indent=2))


if __name__ == "__main__":
    main()
