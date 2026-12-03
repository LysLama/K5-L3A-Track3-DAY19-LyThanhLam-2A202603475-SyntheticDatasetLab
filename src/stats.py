"""Offline reproducible statistics & integrity verification for StockOps-SQLite dataset.

Re-runs verify_v1 and verify_v2 over every rollout in data/rollouts.jsonl, verifies exact count
consistency with exported dataset files, prints a full funnel report, and writes data/metrics.json.

Run: python -m src.stats
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.filter_dataset import canonical_action_signature
from src.verifier import verify_v1, verify_v2


def compute_metrics(data_dir: Path, rollouts_file: str = "rollouts.jsonl") -> dict[str, Any]:
    rollouts_path = data_dir / rollouts_file
    records: list[dict[str, Any]] = []
    with rollouts_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))

    if not records:
        raise RuntimeError(f"No rollouts found in {rollouts_path}")

    seeds = sorted({r["seed"] for r in records})
    models = sorted({r["model"] for r in records})
    temps = sorted({r["temperature"] for r in records})

    by_seed_v2: dict[int, list[bool]] = defaultdict(list)
    by_arch_v2: dict[int, list[bool]] = defaultdict(list)
    by_model_v1: dict[str, list[bool]] = defaultdict(list)
    by_model_v2: dict[str, list[bool]] = defaultdict(list)
    v2_reason_counts: Counter[str] = Counter()
    v1_vs_v2_caught_reasons: Counter[str] = Counter()

    v1_pass = 0
    v2_pass = 0
    v1_only_pass = 0
    v1_only_ids: list[str] = []
    total_prompt_tok = 0
    total_comp_tok = 0
    total_steps = 0

    # For dedup recomputation
    pass_sigs_by_seed: dict[int, set[str]] = defaultdict(set)

    for rec in records:
        snap = rec["snapshot"]
        rt_err = rec.get("runtime_error")
        v1 = verify_v1(snap, runtime_error=rt_err)
        v2 = verify_v2(snap, runtime_error=rt_err)

        if v1["passed"]:
            v1_pass += 1
        if v2["passed"]:
            v2_pass += 1
            pass_sigs_by_seed[rec["seed"]].add(canonical_action_signature(snap))
        else:
            v2_reason_counts[v2["reason_code"]] += 1
            if v1["passed"]:
                v1_only_pass += 1
                v1_only_ids.append(rec["rollout_id"])
                v1_vs_v2_caught_reasons[v2["reason_code"]] += 1

        by_seed_v2[rec["seed"]].append(v2["passed"])
        by_arch_v2[rec["archetype"]].append(v2["passed"])
        by_model_v1[rec["model"]].append(v1["passed"])
        by_model_v2[rec["model"]].append(v2["passed"])
        total_prompt_tok += int(rec.get("prompt_tokens", 0))
        total_comp_tok += int(rec.get("completion_tokens", 0))
        total_steps += int(snap.get("step_count", 0))

    n_tasks = len(seeds)
    total_rollouts = len(records)
    rollouts_per_task = sorted({len(v) for v in by_seed_v2.values()})

    tasks_all_pass = sum(1 for v in by_seed_v2.values() if all(v))
    tasks_all_fail = sum(1 for v in by_seed_v2.values() if not any(v))
    tasks_mixed = sum(1 for v in by_seed_v2.values() if any(v) and not all(v))
    tasks_at_least_one_pass = tasks_all_pass + tasks_mixed
    dedup_kept = sum(len(sigs) for sigs in pass_sigs_by_seed.values())

    arch_breakdown = {}
    for arch in sorted(by_arch_v2.keys()):
        vals = by_arch_v2[arch]
        arch_breakdown[f"archetype_{arch}"] = {
            "rollouts": len(vals),
            "v2_pass": sum(vals),
            "pass_rate": round(sum(vals) / len(vals), 4),
        }

    model_breakdown = {}
    for m in sorted(by_model_v2.keys()):
        v1_vals = by_model_v1[m]
        v2_vals = by_model_v2[m]
        v1_only_m = sum(1 for a, b in zip(v1_vals, v2_vals) if a and not b)
        model_breakdown[m] = {
            "rollouts": len(v2_vals),
            "v1_pass": sum(v1_vals),
            "v1_pass_rate": round(sum(v1_vals) / len(v1_vals), 4),
            "v2_pass": sum(v2_vals),
            "v2_pass_rate": round(sum(v2_vals) / len(v2_vals), 4),
            "v1_pass_caught_by_v2": v1_only_m,
        }

    # Cross-check exported JSONL files if present
    exported_counts: dict[str, int | None] = {}
    for fname in ("dataset_sft.jsonl", "dataset_dpo.jsonl", "rejected_samples.jsonl"):
        p = data_dir / fname
        if p.exists():
            with p.open("r", encoding="utf-8") as fh:
                exported_counts[fname] = sum(1 for line in fh if line.strip())
        else:
            exported_counts[fname] = None

    consistency_ok = True
    if exported_counts["dataset_sft.jsonl"] is not None:
        consistency_ok = consistency_ok and (exported_counts["dataset_sft.jsonl"] == dedup_kept)
    if exported_counts["dataset_dpo.jsonl"] is not None:
        consistency_ok = consistency_ok and (exported_counts["dataset_dpo.jsonl"] == tasks_mixed)
    if exported_counts["rejected_samples.jsonl"] is not None:
        consistency_ok = consistency_ok and (exported_counts["rejected_samples.jsonl"] == (total_rollouts - v2_pass))

    return {
        "config": {
            "models": models,
            "temperatures": temps,
            "seed_range": [seeds[0], seeds[-1]],
            "n_tasks": n_tasks,
            "rollouts_per_task": rollouts_per_task[0] if len(rollouts_per_task) == 1 else rollouts_per_task,
            "total_rollouts": total_rollouts,
        },
        "funnel": {
            "total_rollouts": total_rollouts,
            "v1_pass": v1_pass,
            "v1_pass_rate": round(v1_pass / total_rollouts, 4),
            "v2_pass": v2_pass,
            "v2_pass_rate": round(v2_pass / total_rollouts, 4),
            "v1_pass_caught_by_v2": v1_only_pass,
            "v1_pass_caught_by_v2_ids": v1_only_ids,
            "v1_pass_caught_by_v2_reasons": dict(v1_vs_v2_caught_reasons),
            "dedup_removed": v2_pass - dedup_kept,
            "sft_kept": dedup_kept,
            "dpo_pairs": tasks_mixed,
            "rejected_total": total_rollouts - v2_pass,
        },
        "task_signal_breakdown": {
            "tasks_at_least_one_pass_sft": tasks_at_least_one_pass,
            "tasks_mixed_pass_and_fail_dpo_rl": tasks_mixed,
            "tasks_all_pass_zero_signal": tasks_all_pass,
            "tasks_all_fail_zero_signal": tasks_all_fail,
            "mixed_task_ratio": round(tasks_mixed / n_tasks, 4),
        },
        "failure_reason_counts_v2": dict(v2_reason_counts.most_common()),
        "model_breakdown": model_breakdown,
        "archetype_breakdown": arch_breakdown,
        "usage": {
            "avg_steps_per_rollout": round(total_steps / total_rollouts, 2),
            "total_prompt_tokens": total_prompt_tok,
            "total_completion_tokens": total_comp_tok,
        },
        "exported_file_counts": exported_counts,
        "exported_counts_match_reverification": consistency_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute and verify StockOps-SQLite dataset metrics offline.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--rollouts-file", type=str, default="rollouts.jsonl")
    parser.add_argument("--save", action="store_true", default=True)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    metrics = compute_metrics(data_dir, args.rollouts_file)

    f = metrics["funnel"]
    t = metrics["task_signal_breakdown"]
    c = metrics["config"]

    print("=== StockOps-SQLite Reproducible Dataset Metrics ===")
    print(f"Models: {c['models']} | Temp: {c['temperatures']} | Seeds: {c['seed_range'][0]}..{c['seed_range'][1]}")
    print(f"Total rollouts: {c['total_rollouts']} ({c['n_tasks']} tasks x {c['rollouts_per_task']} rollouts/task)")
    print(f"Verifier v1 PASS: {f['v1_pass']}/{f['total_rollouts']} ({f['v1_pass_rate']:.1%})")
    print(f"Verifier v2 PASS: {f['v2_pass']}/{f['total_rollouts']} ({f['v2_pass_rate']:.1%})")
    print(f"Caught by v2 upgrade (v1 PASS -> v2 FAIL): {f['v1_pass_caught_by_v2']} {f['v1_pass_caught_by_v2_reasons']}")
    print(f"SFT kept after dedup: {f['sft_kept']} (dedup removed {f['dedup_removed']})")
    print(f"DPO preference pairs: {f['dpo_pairs']} | Rejected total: {f['rejected_total']}")
    print(
        f"Task breakdown (N={c['n_tasks']}): "
        f"mixed PASS+FAIL={t['tasks_mixed_pass_and_fail_dpo_rl']} ({t['mixed_task_ratio']:.1%}), "
        f"all PASS={t['tasks_all_pass_zero_signal']}, "
        f"all FAIL={t['tasks_all_fail_zero_signal']}, "
        f">=1 PASS={t['tasks_at_least_one_pass_sft']}"
    )
    print("Failure reasons (v2):", metrics["failure_reason_counts_v2"])
    print("Archetype pass rates:", metrics["archetype_breakdown"])
    print("Exported file counts:", metrics["exported_file_counts"])
    print("Re-verification matches exported files:", metrics["exported_counts_match_reverification"])

    if args.save and args.rollouts_file == "rollouts.jsonl":
        out_path = data_dir / "metrics.json"
        out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved metrics to {out_path}")

    if not metrics["exported_counts_match_reverification"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
