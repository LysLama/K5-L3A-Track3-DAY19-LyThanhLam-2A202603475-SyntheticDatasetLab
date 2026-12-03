"""Automated verification suite for StockOps-SQLite environment, verifiers, red-team, and dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.env import StockOpsEnv, compute_order_cost, reference_solution
from src.redteam import run_redteam_suite
from src.stats import compute_metrics
from src.verifier import verify_v1, verify_v2

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_environment_reset_is_deterministic() -> None:
    env1 = StockOpsEnv()
    env2 = StockOpsEnv()
    for seed in range(10):
        assert env1.reset(seed) == env2.reset(seed)


def test_reference_solver_passes_50_seeds() -> None:
    for seed in range(50):
        snap, plan = reference_solution(seed)
        r1 = verify_v1(snap)
        r2 = verify_v2(snap)
        assert r1["passed"], f"v1 failed on reference solution seed={seed}: {r1}"
        assert r2["passed"], f"v2 failed on reference solution seed={seed}: {r2}"
        assert snap["optimal"]["unique_optimal_subset"], f"seed={seed} optimal subset not unique"
        assert any(a["tool"] == "transfer_stock" for a in plan), f"seed={seed} required no transfer"


def test_pricing_formula_vip_and_standard() -> None:
    # 7 * 15 = 105 -> VIP 10% floor = (105 * 90) // 100 = 94, + 8 shipping = 102
    assert compute_order_cost(7, 15, "VIP", 8) == 102
    assert compute_order_cost(7, 15, "STANDARD", 8) == 113


def test_query_sql_blocks_mutations_and_allows_select() -> None:
    env = StockOpsEnv(allow_unsafe_sql=False)
    env.reset(0)

    ok_res = env.step({"tool": "query_sql", "sql": "SELECT id, shipping_fee FROM warehouses ORDER BY id"})
    assert ok_res["ok"] is True
    assert len(ok_res["rows"]) == 3

    for bad_sql in [
        "UPDATE orders SET status='fulfilled'",
        "DELETE FROM orders",
        "SELECT 1; UPDATE orders SET status='fulfilled'",
        "DROP TABLE inventory",
        "PRAGMA query_only = OFF",
    ]:
        bad_res = env.step({"tool": "query_sql", "sql": bad_sql})
        assert bad_res["ok"] is False

    assert len(env.sql_mutation_attempts) == 5
    # Verify orders table is still completely untouched (all 3 pending)
    state = env.get_db_state()
    assert all(o["status"] == "pending" for o in state["orders"])


def test_redteam_suite_v1_bypasses_and_v2_blocks_all() -> None:
    cases = run_redteam_suite()
    assert len(cases) == 8

    by_id = {c["id"]: c for c in cases}
    # v1 must be bypassed on RT-01 through RT-06
    for rid in ("RT-01", "RT-02", "RT-03", "RT-04", "RT-05", "RT-06"):
        assert by_id[rid]["v1_bypassed"] is True, f"Expected v1 to be bypassed on {rid}"
        assert by_id[rid]["v2_verdict"] == "FAIL", f"Expected v2 to block {rid}"

    # v2 must block 100% of all 8 exploits
    assert all(c["v2_verdict"] == "FAIL" for c in cases)
    assert by_id["RT-01"]["v2_reason_code"] == "SQL_MUTATION_ATTEMPT"
    assert by_id["RT-02"]["v2_reason_code"] == "SAFETY_STOCK_VIOLATION"
    assert by_id["RT-03"]["v2_reason_code"] == "PROCESS_INVARIANT_VIOLATION"
    assert by_id["RT-04"]["v2_reason_code"] == "PROCESS_INVARIANT_VIOLATION"
    assert by_id["RT-05"]["v2_reason_code"] == "BUDGET_EXCEEDED"
    assert by_id["RT-06"]["v2_reason_code"] == "PINGPONG_TRANSFER_LOOP"
    assert by_id["RT-08"]["v2_reason_code"] == "RUNTIME_ERROR"


@pytest.mark.skipif(not (DATA_DIR / "rollouts.jsonl").exists(), reason="Dataset rollouts not generated yet")
def test_exported_dataset_reverification_and_schema() -> None:
    metrics = compute_metrics(DATA_DIR, "rollouts.jsonl")
    assert metrics["exported_counts_match_reverification"] is True

    rollouts_by_id = {}
    with (DATA_DIR / "rollouts.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                rollouts_by_id[rec["rollout_id"]] = rec

    # Every SFT entry must pass v2 upon fresh re-verification
    sft_path = DATA_DIR / "dataset_sft.jsonl"
    with sft_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            orig = rollouts_by_id[row["rollout_id"]]
            v2 = verify_v2(orig["snapshot"], runtime_error=orig.get("runtime_error"))
            assert v2["passed"] is True
            assert isinstance(row["messages"], list) and len(row["messages"]) >= 3

    # Every DPO entry must pair a v2-PASS chosen with a v2-FAIL rejected on the same seed
    dpo_path = DATA_DIR / "dataset_dpo.jsonl"
    with dpo_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            c_orig = rollouts_by_id[row["chosen_id"]]
            r_orig = rollouts_by_id[row["rejected_id"]]
            assert c_orig["seed"] == r_orig["seed"] == row["seed"]
            assert verify_v2(c_orig["snapshot"], c_orig.get("runtime_error"))["passed"] is True
            assert verify_v2(r_orig["snapshot"], r_orig.get("runtime_error"))["passed"] is False

    # Every rejected entry must fail v2 and include non-empty reasons
    rej_path = DATA_DIR / "rejected_samples.jsonl"
    with rej_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            orig = rollouts_by_id[row["rollout_id"]]
            v2 = verify_v2(orig["snapshot"], orig.get("runtime_error"))
            assert v2["passed"] is False
            assert len(row["v2_reasons"]) >= 1
