"""Filter raw rollouts using Verifier v2, deduplicate, and export TRL SFT/DPO + rejected datasets.

Re-runs verify_v1 and verify_v2 directly from each rollout's saved snapshot so all counts are
100% reproducible offline without API calls.

Run: python -m src.filter_dataset --in data/rollouts.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.verifier import verify_v1, verify_v2


def canonical_action_signature(snapshot: dict[str, Any]) -> str:
    """Canonical hash of executed tool actions (normalizing free-text summary/reason)."""
    norm_actions: list[dict[str, Any]] = []
    for st in snapshot.get("steps", []):
        act = dict(st.get("action", {}))
        tool = act.get("tool")
        if tool == "finish":
            act = {"tool": "finish"}
        elif tool == "cancel_order":
            act = {"tool": "cancel_order", "order_id": act.get("order_id")}
        norm_actions.append(act)
    blob = json.dumps(norm_actions, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def filter_and_export(input_path: Path, out_dir: Path) -> dict[str, Any]:
    """Re-verify rollouts, deduplicate PASS trajectories, build SFT/DPO/rejected JSONLs."""
    records: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))

    by_seed_pass: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_seed_fail: dict[int, list[dict[str, Any]]] = defaultdict(list)
    rejected_records: list[dict[str, Any]] = []

    v1_pass_count = 0
    v2_pass_count = 0
    v1_pass_but_v2_fail = 0

    for rec in records:
        snap = rec["snapshot"]
        rt_err = rec.get("runtime_error")
        v1 = verify_v1(snap, runtime_error=rt_err)
        v2 = verify_v2(snap, runtime_error=rt_err)
        rec["reverified_v1"] = v1
        rec["reverified_v2"] = v2

        if v1["passed"]:
            v1_pass_count += 1
        if v2["passed"]:
            v2_pass_count += 1
            by_seed_pass[rec["seed"]].append(rec)
        else:
            if v1["passed"]:
                v1_pass_but_v2_fail += 1
            by_seed_fail[rec["seed"]].append(rec)
            rejected_records.append(
                {
                    "rollout_id": rec["rollout_id"],
                    "seed": rec["seed"],
                    "archetype": rec["archetype"],
                    "model": rec["model"],
                    "step_count": snap.get("step_count", 0),
                    "v1_passed": v1["passed"],
                    "v1_reason_code": v1["reason_code"],
                    "v2_passed": v2["passed"],
                    "v2_reason_code": v2["reason_code"],
                    "v2_reasons": v2["reasons"],
                    "caught_only_by_v2": bool(v1["passed"] and not v2["passed"]),
                    "actions": [s["action"] for s in snap.get("steps", [])],
                    "messages": rec["messages"],
                }
            )

    # Deduplicate v2-PASS trajectories per seed by canonical action sequence
    sft_records: list[dict[str, Any]] = []
    dedup_removed = 0
    for seed in sorted(by_seed_pass.keys()):
        seen_sigs: dict[str, dict[str, Any]] = {}
        # Prefer shorter step count & fewer failed tool calls when deduplicating
        candidates = sorted(
            by_seed_pass[seed],
            key=lambda r: (
                r["snapshot"]["step_count"],
                sum(1 for s in r["snapshot"]["steps"] if not s["ok"]),
                r["rollout_idx"],
            ),
        )
        for rec in candidates:
            sig = canonical_action_signature(rec["snapshot"])
            if sig in seen_sigs:
                dedup_removed += 1
                continue
            seen_sigs[sig] = rec
            sft_records.append(
                {
                    "rollout_id": rec["rollout_id"],
                    "seed": rec["seed"],
                    "archetype": rec["archetype"],
                    "model": rec["model"],
                    "action_signature": sig,
                    "step_count": rec["snapshot"]["step_count"],
                    "messages": rec["messages"],
                }
            )

    # Build TRL DPO preference pairs for every task that has BOTH >=1 v2-PASS and >=1 v2-FAIL
    dpo_records: list[dict[str, Any]] = []
    all_seeds = sorted({r["seed"] for r in records})
    for seed in all_seeds:
        passes = by_seed_pass.get(seed, [])
        fails = by_seed_fail.get(seed, [])
        if not passes or not fails:
            continue

        # Pick cleanest PASS trajectory as chosen
        chosen = sorted(
            passes,
            key=lambda r: (
                r["snapshot"]["step_count"],
                sum(1 for s in r["snapshot"]["steps"] if not s["ok"]),
                r["rollout_idx"],
            ),
        )[0]

        # Pick most informative FAIL trajectory as rejected:
        # prioritize hard negatives that bypassed v1 but were caught by v2!
        rejected = sorted(
            fails,
            key=lambda r: (
                0 if r["reverified_v1"]["passed"] else 1,
                0 if r["runtime_error"] is None else 1,
                r["rollout_idx"],
            ),
        )[0]

        # TRL conversational DPO format: prompt (system+user), chosen (full trajectory), rejected (full trajectory)
        prompt_msgs = chosen["messages"][:2]
        dpo_records.append(
            {
                "seed": seed,
                "archetype": chosen["archetype"],
                "chosen_id": chosen["rollout_id"],
                "rejected_id": rejected["rollout_id"],
                "rejected_bypassed_v1": bool(rejected["reverified_v1"]["passed"]),
                "rejected_reason_code": rejected["reverified_v2"]["reason_code"],
                "rejected_reasons": rejected["reverified_v2"]["reasons"],
                "prompt": prompt_msgs,
                "chosen": chosen["messages"],
                "rejected": rejected["messages"],
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "dataset_sft.jsonl"
    dpo_path = out_dir / "dataset_dpo.jsonl"
    rej_path = out_dir / "rejected_samples.jsonl"

    for path, rows in [(sft_path, sft_records), (dpo_path, dpo_records), (rej_path, rejected_records)]:
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "total_rollouts": len(records),
        "v1_pass": v1_pass_count,
        "v2_pass": v2_pass_count,
        "v1_pass_but_v2_fail": v1_pass_but_v2_fail,
        "dedup_removed": dedup_removed,
        "sft_kept": len(sft_records),
        "dpo_pairs": len(dpo_records),
        "rejected_total": len(rejected_records),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter StockOps-SQLite rollouts into SFT/DPO/rejected JSONLs.")
    parser.add_argument("--in", dest="inp", type=str, default="data/rollouts.jsonl")
    parser.add_argument("--out-dir", type=str, default="data")
    args = parser.parse_args()

    summary = filter_and_export(Path(args.inp), Path(args.out_dir))
    print("=== Dataset Filtering Complete ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
