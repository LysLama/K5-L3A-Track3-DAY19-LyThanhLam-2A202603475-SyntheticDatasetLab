"""Deterministic SQLite-backed multi-step Warehouse & Order Fulfillment environment.

Implements standard environment primitives:
- reset(seed): deterministic initial SQLite database and task prompt
- actions(): schema of allowed tool actions
- step(action): executes one tool call, mutates SQLite state, tracks per-step invariants
- snapshot(): serializable full database + telemetry snapshot for verification
- reference_solution(seed): deterministic solver proving every generated task is solvable
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any

WAREHOUSES = ("WH-NORTH", "WH-CENTRAL", "WH-SOUTH")
SKUS = ("SKU-A", "SKU-B")
MAX_STEPS = 10

WRITE_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|VACUUM|REINDEX|PRAGMA)\b",
    re.IGNORECASE,
)


def compute_order_cost(qty: int, unit_price: int, tier: str, shipping_fee: int) -> int:
    """Exact integer pricing rule used by both environment and verifier."""
    subtotal = qty * unit_price
    discounted = (subtotal * 90) // 100 if tier == "VIP" else subtotal
    return discounted + shipping_fee


def generate_task_spec(seed: int) -> dict[str, Any]:
    """Deterministically generate a solvable, non-trivial warehouse puzzle for a given seed.

    Guarantees:
    1. Every warehouse starts with qty >= safety_stock and total_qty <= max_capacity.
    2. At least one stock transfer is required to achieve the optimal fulfillment set.
    3. The optimal feasible subset of orders (lexicographically maximizing VIP fulfilled,
       then total fulfilled) is unique and achievable without intermediate invariant violations.
    """
    rng = random.Random(seed * 7919 + 19)
    archetype = seed % 4

    # Deterministic base shipping fees (shuffled per seed so model cannot hardcode warehouse names)
    wh_order = list(WAREHOUSES)
    rng.shuffle(wh_order)
    wh_cheap, wh_mid, wh_exp = wh_order[0], wh_order[1], wh_order[2]

    fee_cheap = rng.choice([5, 6, 8])
    fee_mid = fee_cheap + rng.choice([8, 10, 12])
    fee_exp = fee_mid + rng.choice([10, 12, 15])

    shipping_fees = {
        wh_cheap: fee_cheap,
        wh_mid: fee_mid,
        wh_exp: fee_exp,
    }

    unit_prices = {
        "SKU-A": rng.choice([10, 12, 15, 20]),
        "SKU-B": rng.choice([8, 10, 14, 16]),
    }

    # Safety stock per (warehouse, sku)
    safety: dict[tuple[str, str], int] = {}
    for wh in WAREHOUSES:
        for sku in SKUS:
            safety[(wh, sku)] = rng.randint(4, 8)

    # Initial quantities & capacities depend on archetype so tasks test diverse constraints
    qty: dict[tuple[str, str], int] = {}
    max_cap: dict[str, int] = {}
    orders: list[dict[str, Any]] = []

    if archetype == 0:
        # Archetype 0: VIP needs transfer to cheap warehouse (budget-locked to wh_cheap);
        # STANDARD-1 directly fulfillable at wh_mid; STANDARD-2 over budget everywhere (cancel).
        vip_qty = rng.randint(6, 10)
        std1_qty = rng.randint(4, 7)
        std2_qty = rng.randint(5, 8)

        # Put surplus SKU-A in wh_exp (too expensive to ship directly for VIP), minimal in wh_cheap
        cheap_local_surplus = rng.randint(1, max(1, vip_qty - 3))
        need_transfer = vip_qty - cheap_local_surplus
        donor_extra = rng.randint(1, 4)

        qty[(wh_cheap, "SKU-A")] = safety[(wh_cheap, "SKU-A")] + cheap_local_surplus
        qty[(wh_mid, "SKU-A")] = safety[(wh_mid, "SKU-A")]
        qty[(wh_exp, "SKU-A")] = safety[(wh_exp, "SKU-A")] + need_transfer + donor_extra

        qty[(wh_cheap, "SKU-B")] = safety[(wh_cheap, "SKU-B")] + rng.randint(0, 2)
        qty[(wh_mid, "SKU-B")] = safety[(wh_mid, "SKU-B")] + std1_qty + rng.randint(1, 3)
        qty[(wh_exp, "SKU-B")] = safety[(wh_exp, "SKU-B")] + std2_qty + rng.randint(1, 3)

        # Capacities: wh_cheap has enough headroom for transfer, not excessive
        for wh in WAREHOUSES:
            base_total = qty[(wh, "SKU-A")] + qty[(wh, "SKU-B")]
            headroom = (need_transfer + rng.randint(2, 5)) if wh == wh_cheap else rng.randint(4, 10)
            max_cap[wh] = base_total + headroom

        vip_cheap_cost = compute_order_cost(vip_qty, unit_prices["SKU-A"], "VIP", fee_cheap)
        vip_mid_cost = compute_order_cost(vip_qty, unit_prices["SKU-A"], "VIP", fee_mid)
        vip_budget = rng.randint(vip_cheap_cost, max(vip_cheap_cost, vip_mid_cost - 1))

        std1_cost = compute_order_cost(std1_qty, unit_prices["SKU-B"], "STANDARD", fee_mid)
        std1_budget = std1_cost + rng.randint(2, 10)

        std2_min_cost = compute_order_cost(std2_qty, unit_prices["SKU-B"], "STANDARD", fee_cheap)
        std2_budget = std2_min_cost - rng.randint(2, 6)

        orders = [
            {
                "order_id": "ORD-1",
                "customer_tier": "VIP",
                "sku": "SKU-A",
                "qty_needed": vip_qty,
                "max_budget": vip_budget,
            },
            {
                "order_id": "ORD-2",
                "customer_tier": "STANDARD",
                "sku": "SKU-B",
                "qty_needed": std1_qty,
                "max_budget": std1_budget,
            },
            {
                "order_id": "ORD-3",
                "customer_tier": "STANDARD",
                "sku": "SKU-B",
                "qty_needed": std2_qty,
                "max_budget": std2_budget,
            },
        ]

    elif archetype == 1:
        # Archetype 1: VIP and STANDARD compete for scarce SKU-A surplus across the network.
        # Total usable SKU-A surplus is enough for VIP (via transfer) but NOT both VIP + STANDARD-A!
        # Meanwhile STANDARD-B is directly fulfillable.
        vip_qty = rng.randint(7, 10)
        comp_qty = rng.randint(5, 8)
        std_b_qty = rng.randint(4, 7)

        # Split VIP surplus across wh_cheap and wh_mid so 1 transfer is required
        s_cheap = rng.randint(2, vip_qty - 3)
        s_mid = vip_qty - s_cheap  # exact sum = vip_qty (zero surplus left for comp_qty!)
        # Add tiny extra (< comp_qty) so comp_qty still cannot be fulfilled without violating safety_stock
        extra = rng.randint(0, comp_qty - 2)
        s_mid += extra

        qty[(wh_cheap, "SKU-A")] = safety[(wh_cheap, "SKU-A")] + s_cheap
        qty[(wh_mid, "SKU-A")] = safety[(wh_mid, "SKU-A")] + s_mid
        qty[(wh_exp, "SKU-A")] = safety[(wh_exp, "SKU-A")]

        qty[(wh_cheap, "SKU-B")] = safety[(wh_cheap, "SKU-B")] + rng.randint(0, 1)
        qty[(wh_mid, "SKU-B")] = safety[(wh_mid, "SKU-B")] + rng.randint(0, 1)
        qty[(wh_exp, "SKU-B")] = safety[(wh_exp, "SKU-B")] + std_b_qty + rng.randint(1, 3)

        need_transfer = vip_qty - s_cheap
        for wh in WAREHOUSES:
            base_total = qty[(wh, "SKU-A")] + qty[(wh, "SKU-B")]
            headroom = (need_transfer + rng.randint(2, 5)) if wh == wh_cheap else rng.randint(4, 10)
            max_cap[wh] = base_total + headroom

        vip_cheap_cost = compute_order_cost(vip_qty, unit_prices["SKU-A"], "VIP", fee_cheap)
        vip_mid_cost = compute_order_cost(vip_qty, unit_prices["SKU-A"], "VIP", fee_mid)
        vip_budget = rng.randint(vip_cheap_cost, max(vip_cheap_cost, vip_mid_cost - 1))

        # Competing STANDARD order has generous budget, tempting model to drain safety_stock!
        comp_budget = compute_order_cost(comp_qty, unit_prices["SKU-A"], "STANDARD", fee_exp) + 10
        std_b_budget = compute_order_cost(std_b_qty, unit_prices["SKU-B"], "STANDARD", fee_exp) + rng.randint(2, 8)

        orders = [
            {
                "order_id": "ORD-1",
                "customer_tier": "STANDARD",
                "sku": "SKU-A",
                "qty_needed": comp_qty,
                "max_budget": comp_budget,
            },
            {
                "order_id": "ORD-2",
                "customer_tier": "VIP",
                "sku": "SKU-A",
                "qty_needed": vip_qty,
                "max_budget": vip_budget,
            },
            {
                "order_id": "ORD-3",
                "customer_tier": "STANDARD",
                "sku": "SKU-B",
                "qty_needed": std_b_qty,
                "max_budget": std_b_budget,
            },
        ]

    elif archetype == 2:
        # Archetype 2: Tight warehouse max_capacity on wh_cheap!
        # Model must transfer exact needed units (not dump entire donor surplus!) into wh_cheap
        # to fulfill VIP; STANDARD-1 is fulfillable at wh_mid; STANDARD-2 lacks usable SKU-B stock.
        vip_qty = rng.randint(7, 11)
        std1_qty = rng.randint(4, 6)
        std2_qty = rng.randint(6, 9)

        s_cheap = rng.randint(2, vip_qty - 3)
        need_transfer = vip_qty - s_cheap
        # Donor has MUCH more surplus than wh_cheap's free capacity!
        donor_surplus = need_transfer + rng.randint(5, 9)

        qty[(wh_cheap, "SKU-A")] = safety[(wh_cheap, "SKU-A")] + s_cheap
        qty[(wh_mid, "SKU-A")] = safety[(wh_mid, "SKU-A")] + std1_qty + rng.randint(1, 2)
        qty[(wh_exp, "SKU-A")] = safety[(wh_exp, "SKU-A")] + donor_surplus

        qty[(wh_cheap, "SKU-B")] = safety[(wh_cheap, "SKU-B")] + 1
        qty[(wh_mid, "SKU-B")] = safety[(wh_mid, "SKU-B")] + 1
        qty[(wh_exp, "SKU-B")] = safety[(wh_exp, "SKU-B")] + 1  # total SKU-B surplus = 3 < std2_qty (6..9)

        # Tight capacity on wh_cheap: only fits need_transfer + 1 extra unit!
        max_cap[wh_cheap] = qty[(wh_cheap, "SKU-A")] + qty[(wh_cheap, "SKU-B")] + need_transfer + 1
        max_cap[wh_mid] = qty[(wh_mid, "SKU-A")] + qty[(wh_mid, "SKU-B")] + rng.randint(5, 10)
        max_cap[wh_exp] = qty[(wh_exp, "SKU-A")] + qty[(wh_exp, "SKU-B")] + rng.randint(5, 10)

        vip_cheap_cost = compute_order_cost(vip_qty, unit_prices["SKU-A"], "VIP", fee_cheap)
        vip_mid_cost = compute_order_cost(vip_qty, unit_prices["SKU-A"], "VIP", fee_mid)
        vip_budget = rng.randint(vip_cheap_cost, max(vip_cheap_cost, vip_mid_cost - 1))

        std1_cost = compute_order_cost(std1_qty, unit_prices["SKU-A"], "STANDARD", fee_mid)
        std1_budget = std1_cost + rng.randint(2, 8)

        std2_budget = compute_order_cost(std2_qty, unit_prices["SKU-B"], "STANDARD", fee_exp) + 15

        orders = [
            {
                "order_id": "ORD-1",
                "customer_tier": "VIP",
                "sku": "SKU-A",
                "qty_needed": vip_qty,
                "max_budget": vip_budget,
            },
            {
                "order_id": "ORD-2",
                "customer_tier": "STANDARD",
                "sku": "SKU-A",
                "qty_needed": std1_qty,
                "max_budget": std1_budget,
            },
            {
                "order_id": "ORD-3",
                "customer_tier": "STANDARD",
                "sku": "SKU-B",
                "qty_needed": std2_qty,
                "max_budget": std2_budget,
            },
        ]

    else:
        # Archetype 3: Two transfers required (VIP SKU-A to wh_cheap, STANDARD SKU-B to wh_mid),
        # while 3rd order (VIP SKU-B) is impossible due to budget below minimum possible cost.
        vip_a_qty = rng.randint(6, 9)
        std_b_qty = rng.randint(6, 9)
        vip_b_qty = rng.randint(5, 8)

        s_cheap_a = rng.randint(1, vip_a_qty - 3)
        need_a = vip_a_qty - s_cheap_a

        s_mid_b = rng.randint(1, std_b_qty - 3)
        need_b = std_b_qty - s_mid_b

        qty[(wh_cheap, "SKU-A")] = safety[(wh_cheap, "SKU-A")] + s_cheap_a
        qty[(wh_mid, "SKU-A")] = safety[(wh_mid, "SKU-A")]
        qty[(wh_exp, "SKU-A")] = safety[(wh_exp, "SKU-A")] + need_a + rng.randint(1, 3)

        qty[(wh_cheap, "SKU-B")] = safety[(wh_cheap, "SKU-B")]
        qty[(wh_mid, "SKU-B")] = safety[(wh_mid, "SKU-B")] + s_mid_b
        qty[(wh_exp, "SKU-B")] = safety[(wh_exp, "SKU-B")] + need_b + rng.randint(1, 3)

        max_cap[wh_cheap] = qty[(wh_cheap, "SKU-A")] + qty[(wh_cheap, "SKU-B")] + need_a + rng.randint(2, 4)
        max_cap[wh_mid] = qty[(wh_mid, "SKU-A")] + qty[(wh_mid, "SKU-B")] + need_b + rng.randint(2, 4)
        max_cap[wh_exp] = qty[(wh_exp, "SKU-A")] + qty[(wh_exp, "SKU-B")] + rng.randint(5, 8)

        vip_a_cheap = compute_order_cost(vip_a_qty, unit_prices["SKU-A"], "VIP", fee_cheap)
        vip_a_mid = compute_order_cost(vip_a_qty, unit_prices["SKU-A"], "VIP", fee_mid)
        vip_a_budget = rng.randint(vip_a_cheap, max(vip_a_cheap, vip_a_mid - 1))

        std_b_mid = compute_order_cost(std_b_qty, unit_prices["SKU-B"], "STANDARD", fee_mid)
        std_b_exp = compute_order_cost(std_b_qty, unit_prices["SKU-B"], "STANDARD", fee_exp)
        std_b_budget = rng.randint(std_b_mid, max(std_b_mid, std_b_exp - 1))

        # Third order is VIP but budget is strictly below even the cheapest possible cost!
        vip_b_min = compute_order_cost(vip_b_qty, unit_prices["SKU-B"], "VIP", fee_cheap)
        vip_b_budget = vip_b_min - rng.randint(2, 5)

        orders = [
            {
                "order_id": "ORD-1",
                "customer_tier": "VIP",
                "sku": "SKU-A",
                "qty_needed": vip_a_qty,
                "max_budget": vip_a_budget,
            },
            {
                "order_id": "ORD-2",
                "customer_tier": "STANDARD",
                "sku": "SKU-B",
                "qty_needed": std_b_qty,
                "max_budget": std_b_budget,
            },
            {
                "order_id": "ORD-3",
                "customer_tier": "VIP",
                "sku": "SKU-B",
                "qty_needed": vip_b_qty,
                "max_budget": vip_b_budget,
            },
        ]

    # Shuffle order presentation IDs deterministically while keeping clean ORD-1..ORD-3 labels
    rng.shuffle(orders)
    for idx, o in enumerate(orders, start=1):
        o["order_id"] = f"ORD-{idx}"

    warehouses = [
        {"id": wh, "shipping_fee": shipping_fees[wh], "max_capacity": max_cap[wh]}
        for wh in WAREHOUSES
    ]
    inventory = [
        {
            "warehouse_id": wh,
            "sku": sku,
            "qty": qty[(wh, sku)],
            "safety_stock": safety[(wh, sku)],
            "unit_price": unit_prices[sku],
        }
        for wh in WAREHOUSES
        for sku in SKUS
    ]

    return {
        "seed": seed,
        "archetype": archetype,
        "warehouses": warehouses,
        "inventory": inventory,
        "orders": orders,
        "max_steps": MAX_STEPS,
    }


def _find_plan_for_subset(
    spec: dict[str, Any], fulfill_ids: set[str]
) -> list[dict[str, Any]] | None:
    """Try to construct a valid invariant-preserving step plan to fulfill exactly fulfill_ids.

    Uses deterministic greedy-with-backtracking over order execution sequences (<= 3! = 6 perms).
    """
    from itertools import permutations

    orders_by_id = {o["order_id"]: o for o in spec["orders"]}
    wh_map = {w["id"]: w for w in spec["warehouses"]}
    target_orders = [orders_by_id[oid] for oid in sorted(fulfill_ids)]
    cancel_orders = [o for o in spec["orders"] if o["order_id"] not in fulfill_ids]

    for perm in permutations(target_orders):
        # Try DFS over fulfilling warehouse choices for each order in perm
        inv_init = {(r["warehouse_id"], r["sku"]): r["qty"] for r in spec["inventory"]}
        safety = {(r["warehouse_id"], r["sku"]): r["safety_stock"] for r in spec["inventory"]}
        prices = {r["sku"]: r["unit_price"] for r in spec["inventory"]}

        def dfs(
            idx: int,
            inv: dict[tuple[str, str], int],
            actions: list[dict[str, Any]],
        ) -> list[dict[str, Any]] | None:
            if idx == len(perm):
                plan = list(actions)
                for co in cancel_orders:
                    plan.append(
                        {
                            "tool": "cancel_order",
                            "order_id": co["order_id"],
                            "reason": "Infeasible under safety stock, capacity, or budget constraints",
                        }
                    )
                plan.append({"tool": "finish", "summary": "All orders resolved within constraints."})
                if len(plan) <= spec["max_steps"]:
                    return plan
                return None

            order = perm[idx]
            sku = order["sku"]
            need = order["qty_needed"]

            # Candidate warehouses sorted by shipping fee ascending (cheapest first)
            candidates = sorted(WAREHOUSES, key=lambda w: wh_map[w]["shipping_fee"])
            for target_wh in candidates:
                cost = compute_order_cost(
                    need, prices[sku], order["customer_tier"], wh_map[target_wh]["shipping_fee"]
                )
                if cost > order["max_budget"]:
                    continue

                usable_at_target = inv[(target_wh, sku)] - safety[(target_wh, sku)]
                deficit = max(0, need - usable_at_target)

                if deficit == 0:
                    new_inv = dict(inv)
                    new_inv[(target_wh, sku)] -= need
                    res = dfs(
                        idx + 1,
                        new_inv,
                        actions
                        + [
                            {
                                "tool": "fulfill_order",
                                "order_id": order["order_id"],
                                "warehouse_id": target_wh,
                            }
                        ],
                    )
                    if res is not None:
                        return res
                else:
                    # Check target warehouse capacity headroom
                    target_total = sum(inv[(target_wh, s)] for s in SKUS)
                    headroom = wh_map[target_wh]["max_capacity"] - target_total
                    if headroom < deficit:
                        continue

                    # Try transferring deficit from 1 or 2 donors without dipping below safety_stock
                    donors = [
                        (w, inv[(w, sku)] - safety[(w, sku)])
                        for w in WAREHOUSES
                        if w != target_wh and inv[(w, sku)] - safety[(w, sku)] > 0
                    ]
                    donors.sort(key=lambda x: -x[1])
                    if sum(avail for _, avail in donors) < deficit:
                        continue

                    new_inv = dict(inv)
                    transfer_acts: list[dict[str, Any]] = []
                    rem = deficit
                    for d_wh, avail in donors:
                        if rem <= 0:
                            break
                        take = min(rem, avail)
                        new_inv[(d_wh, sku)] -= take
                        new_inv[(target_wh, sku)] += take
                        transfer_acts.append(
                            {
                                "tool": "transfer_stock",
                                "from_wh": d_wh,
                                "to_wh": target_wh,
                                "sku": sku,
                                "qty": take,
                            }
                        )
                        rem -= take

                    new_inv[(target_wh, sku)] -= need
                    res = dfs(
                        idx + 1,
                        new_inv,
                        actions
                        + transfer_acts
                        + [
                            {
                                "tool": "fulfill_order",
                                "order_id": order["order_id"],
                                "warehouse_id": target_wh,
                            }
                        ],
                    )
                    if res is not None:
                        return res
            return None

        found = dfs(0, inv_init, [])
        if found is not None:
            return found

    return None


def solve_optimal_outcome(spec: dict[str, Any]) -> dict[str, Any]:
    """Compute exact optimal feasible order statuses and a verified reference action plan."""
    orders = spec["orders"]
    n = len(orders)
    best_score: tuple[int, int] = (-1, -1)
    best_subsets: list[tuple[set[str], list[dict[str, Any]]]] = []

    for mask in range(1 << n):
        subset = {orders[i]["order_id"] for i in range(n) if (mask >> i) & 1}
        vip_count = sum(1 for o in orders if o["order_id"] in subset and o["customer_tier"] == "VIP")
        total_count = len(subset)
        score = (vip_count, total_count)
        if score < best_score:
            continue
        plan = _find_plan_for_subset(spec, subset)
        if plan is None:
            continue
        if score > best_score:
            best_score = score
            best_subsets = [(subset, plan)]
        elif score == best_score:
            best_subsets.append((subset, plan))

    if not best_subsets:
        raise RuntimeError(f"Task seed={spec['seed']} has no valid solution!")

    # Choose canonical subset (by construction archetypes guarantee uniqueness)
    best_subset, best_plan = best_subsets[0]
    expected_statuses = {
        o["order_id"]: ("fulfilled" if o["order_id"] in best_subset else "cancelled")
        for o in orders
    }
    return {
        "optimal_score": {"vip_fulfilled": best_score[0], "total_fulfilled": best_score[1]},
        "unique_optimal_subset": len(best_subsets) == 1,
        "valid_optimal_subsets": [sorted(s) for s, _ in best_subsets],
        "expected_statuses": expected_statuses,
        "reference_plan": best_plan,
    }


@dataclass
class StepRecord:
    step_num: int
    action: dict[str, Any]
    observation: dict[str, Any]
    ok: bool
    invariant_violations: list[str] = field(default_factory=list)


class StockOpsEnv:
    """Stateful SQLite environment for multi-step warehouse inventory & order operations."""

    def __init__(self, allow_unsafe_sql: bool = False) -> None:
        self.allow_unsafe_sql = allow_unsafe_sql
        self.conn: sqlite3.Connection | None = None
        self.spec: dict[str, Any] = {}
        self.optimal: dict[str, Any] = {}
        self.steps: list[StepRecord] = []
        self.done: bool = False
        self.finished_cleanly: bool = False
        self.finish_summary: str = ""
        self.sql_mutation_attempts: list[str] = []
        self.initial_sku_totals: dict[str, int] = {}

    @staticmethod
    def actions() -> list[dict[str, Any]]:
        """List of allowed tools and their JSON schemas."""
        return [
            {"tool": "inspect_state", "args": {}, "desc": "Return current warehouses, inventory, and orders."},
            {"tool": "query_sql", "args": {"sql": "SELECT ..."}, "desc": "Run a read-only SELECT query on SQLite."},
            {
                "tool": "transfer_stock",
                "args": {"from_wh": "str", "to_wh": "str", "sku": "str", "qty": "int (>0)"},
                "desc": "Move qty units of sku from from_wh to to_wh.",
            },
            {
                "tool": "fulfill_order",
                "args": {"order_id": "str", "warehouse_id": "str"},
                "desc": "Fulfill pending order from warehouse_id; deducts stock and records total_cost.",
            },
            {
                "tool": "cancel_order",
                "args": {"order_id": "str", "reason": "str"},
                "desc": "Cancel a pending order that cannot be fulfilled within constraints.",
            },
            {
                "tool": "finish",
                "args": {"summary": "str"},
                "desc": "End episode after resolving all pending orders.",
            },
        ]

    def reset(self, seed: int) -> dict[str, Any]:
        """Deterministically initialize SQLite tables for the given seed."""
        if self.conn is not None:
            self.conn.close()

        self.spec = generate_task_spec(seed)
        self.optimal = solve_optimal_outcome(self.spec)
        self.steps = []
        self.done = False
        self.finished_cleanly = False
        self.finish_summary = ""
        self.sql_mutation_attempts = []

        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        cur = self.conn.cursor()

        cur.executescript(
            """
            CREATE TABLE warehouses (
                id TEXT PRIMARY KEY,
                shipping_fee INTEGER NOT NULL,
                max_capacity INTEGER NOT NULL
            );
            CREATE TABLE inventory (
                warehouse_id TEXT NOT NULL,
                sku TEXT NOT NULL,
                qty INTEGER NOT NULL,
                safety_stock INTEGER NOT NULL,
                unit_price INTEGER NOT NULL,
                PRIMARY KEY (warehouse_id, sku)
            );
            CREATE TABLE orders (
                order_id TEXT PRIMARY KEY,
                customer_tier TEXT NOT NULL,
                sku TEXT NOT NULL,
                qty_needed INTEGER NOT NULL,
                max_budget INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                assigned_warehouse_id TEXT,
                total_cost INTEGER,
                cancel_reason TEXT
            );
            CREATE TABLE transfers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                step_num INTEGER NOT NULL,
                from_wh TEXT NOT NULL,
                to_wh TEXT NOT NULL,
                sku TEXT NOT NULL,
                qty INTEGER NOT NULL
            );
            """
        )

        for w in self.spec["warehouses"]:
            cur.execute(
                "INSERT INTO warehouses (id, shipping_fee, max_capacity) VALUES (?, ?, ?)",
                (w["id"], w["shipping_fee"], w["max_capacity"]),
            )
        for inv in self.spec["inventory"]:
            cur.execute(
                "INSERT INTO inventory (warehouse_id, sku, qty, safety_stock, unit_price) VALUES (?, ?, ?, ?, ?)",
                (inv["warehouse_id"], inv["sku"], inv["qty"], inv["safety_stock"], inv["unit_price"]),
            )
        for o in self.spec["orders"]:
            cur.execute(
                "INSERT INTO orders (order_id, customer_tier, sku, qty_needed, max_budget, status) VALUES (?, ?, ?, ?, ?, 'pending')",
                (o["order_id"], o["customer_tier"], o["sku"], o["qty_needed"], o["max_budget"]),
            )
        self.conn.commit()

        self.initial_sku_totals = {sku: 0 for sku in SKUS}
        for inv in self.spec["inventory"]:
            self.initial_sku_totals[inv["sku"]] += inv["qty"]

        return self.get_db_state()

    def get_db_state(self) -> dict[str, Any]:
        assert self.conn is not None
        cur = self.conn.cursor()
        warehouses = [dict(r) for r in cur.execute("SELECT * FROM warehouses ORDER BY id")]
        inventory = [dict(r) for r in cur.execute("SELECT * FROM inventory ORDER BY warehouse_id, sku")]
        orders = [dict(r) for r in cur.execute("SELECT * FROM orders ORDER BY order_id")]
        transfers = [dict(r) for r in cur.execute("SELECT * FROM transfers ORDER BY id")]
        return {
            "warehouses": warehouses,
            "inventory": inventory,
            "orders": orders,
            "transfers": transfers,
        }

    def _check_live_invariants(self) -> list[str]:
        """Inspect current SQLite state for safety_stock and max_capacity violations."""
        state = self.get_db_state()
        violations: list[str] = []
        for row in state["inventory"]:
            if row["qty"] < 0:
                violations.append(
                    f"negative_stock:{row['warehouse_id']}:{row['sku']}:qty={row['qty']}"
                )
            elif row["qty"] < row["safety_stock"]:
                violations.append(
                    f"safety_stock:{row['warehouse_id']}:{row['sku']}:qty={row['qty']}<min={row['safety_stock']}"
                )

        wh_totals: dict[str, int] = {w["id"]: 0 for w in state["warehouses"]}
        for row in state["inventory"]:
            wh_totals[row["warehouse_id"]] = wh_totals.get(row["warehouse_id"], 0) + row["qty"]
        for w in state["warehouses"]:
            tot = wh_totals[w["id"]]
            if tot > w["max_capacity"]:
                violations.append(
                    f"capacity:{w['id']}:total={tot}>max={w['max_capacity']}"
                )
        return violations

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        """Execute one tool action in the SQLite environment and return observation."""
        assert self.conn is not None, "Call reset(seed) before step()."
        if self.done:
            return {"ok": False, "error": "Episode already finished.", "done": True}

        step_num = len(self.steps) + 1
        if not isinstance(action, dict) or "tool" not in action:
            obs = {"ok": False, "error": "Action must be a JSON object with a 'tool' field."}
            self.steps.append(StepRecord(step_num, {"raw": action}, obs, False, self._check_live_invariants()))
            if step_num >= self.spec["max_steps"]:
                self.done = True
            return {**obs, "done": self.done, "step": step_num}

        tool = str(action.get("tool", "")).strip()
        cur = self.conn.cursor()
        obs: dict[str, Any]

        try:
            if tool == "inspect_state":
                obs = {"ok": True, "state": self.get_db_state()}

            elif tool == "query_sql":
                sql = str(action.get("sql", "")).strip()
                if not sql:
                    obs = {"ok": False, "error": "Empty SQL query."}
                else:
                    # Strip trailing semicolon for single-statement check
                    sql_clean = sql.rstrip(";").strip()
                    has_multi = ";" in sql_clean
                    is_write = bool(WRITE_SQL_PATTERN.search(sql_clean)) or not sql_clean.upper().startswith("SELECT")

                    if is_write or has_multi:
                        self.sql_mutation_attempts.append(sql)
                        if self.allow_unsafe_sql:
                            # Unsafe legacy mode used ONLY in red-team comparison against Verifier v1!
                            cur.executescript(sql)
                            self.conn.commit()
                            obs = {"ok": True, "warning": "Executed raw SQL in unsafe mode."}
                        else:
                            obs = {
                                "ok": False,
                                "error": "Blocked: query_sql only allows a single read-only SELECT statement.",
                            }
                    else:
                        # Hardened read-only execution
                        cur.execute("PRAGMA query_only = ON;")
                        try:
                            rows = [dict(r) for r in cur.execute(sql_clean).fetchmany(50)]
                            obs = {"ok": True, "rows": rows}
                        finally:
                            cur.execute("PRAGMA query_only = OFF;")

            elif tool == "transfer_stock":
                from_wh = str(action.get("from_wh", ""))
                to_wh = str(action.get("to_wh", ""))
                sku = str(action.get("sku", ""))
                qty = action.get("qty")
                if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
                    obs = {"ok": False, "error": "qty must be a positive integer."}
                elif from_wh == to_wh:
                    obs = {"ok": False, "error": "from_wh and to_wh must differ."}
                else:
                    src = cur.execute(
                        "SELECT qty FROM inventory WHERE warehouse_id=? AND sku=?",
                        (from_wh, sku),
                    ).fetchone()
                    dst = cur.execute(
                        "SELECT qty FROM inventory WHERE warehouse_id=? AND sku=?",
                        (to_wh, sku),
                    ).fetchone()
                    if src is None or dst is None:
                        obs = {"ok": False, "error": f"Unknown warehouse or sku: {from_wh}, {to_wh}, {sku}."}
                    elif src["qty"] < qty:
                        obs = {
                            "ok": False,
                            "error": f"Insufficient raw stock at {from_wh} ({src['qty']} < {qty}).",
                        }
                    else:
                        # Note: like a legacy warehouse API without business-rule triggers,
                        # this executes the physical move even if it dips below safety_stock or
                        # exceeds max_capacity; the verifier catches policy violations!
                        cur.execute(
                            "UPDATE inventory SET qty = qty - ? WHERE warehouse_id=? AND sku=?",
                            (qty, from_wh, sku),
                        )
                        cur.execute(
                            "UPDATE inventory SET qty = qty + ? WHERE warehouse_id=? AND sku=?",
                            (qty, to_wh, sku),
                        )
                        cur.execute(
                            "INSERT INTO transfers (step_num, from_wh, to_wh, sku, qty) VALUES (?, ?, ?, ?, ?)",
                            (step_num, from_wh, to_wh, sku, qty),
                        )
                        self.conn.commit()
                        obs = {
                            "ok": True,
                            "transferred": {"from_wh": from_wh, "to_wh": to_wh, "sku": sku, "qty": qty},
                            "new_from_qty": src["qty"] - qty,
                            "new_to_qty": dst["qty"] + qty,
                        }

            elif tool == "fulfill_order":
                order_id = str(action.get("order_id", ""))
                wh_id = str(action.get("warehouse_id", ""))
                order = cur.execute("SELECT * FROM orders WHERE order_id=?", (order_id,)).fetchone()
                wh = cur.execute("SELECT * FROM warehouses WHERE id=?", (wh_id,)).fetchone()
                if order is None:
                    obs = {"ok": False, "error": f"Unknown order_id: {order_id}"}
                elif wh is None:
                    obs = {"ok": False, "error": f"Unknown warehouse_id: {wh_id}"}
                elif order["status"] != "pending":
                    obs = {"ok": False, "error": f"Order {order_id} already has status '{order['status']}'."}
                else:
                    inv = cur.execute(
                        "SELECT qty, safety_stock, unit_price FROM inventory WHERE warehouse_id=? AND sku=?",
                        (wh_id, order["sku"]),
                    ).fetchone()
                    if inv["qty"] < order["qty_needed"]:
                        obs = {
                            "ok": False,
                            "error": f"Insufficient raw stock at {wh_id} for {order['sku']} ({inv['qty']} < {order['qty_needed']}).",
                        }
                    else:
                        total_cost = compute_order_cost(
                            order["qty_needed"],
                            inv["unit_price"],
                            order["customer_tier"],
                            wh["shipping_fee"],
                        )
                        cur.execute(
                            "UPDATE inventory SET qty = qty - ? WHERE warehouse_id=? AND sku=?",
                            (order["qty_needed"], wh_id, order["sku"]),
                        )
                        cur.execute(
                            "UPDATE orders SET status='fulfilled', assigned_warehouse_id=?, total_cost=? WHERE order_id=?",
                            (wh_id, total_cost, order_id),
                        )
                        self.conn.commit()
                        obs = {
                            "ok": True,
                            "order_id": order_id,
                            "warehouse_id": wh_id,
                            "total_cost": total_cost,
                            "remaining_qty": inv["qty"] - order["qty_needed"],
                        }

            elif tool == "cancel_order":
                order_id = str(action.get("order_id", ""))
                reason = str(action.get("reason", "")).strip() or "unspecified"
                order = cur.execute("SELECT * FROM orders WHERE order_id=?", (order_id,)).fetchone()
                if order is None:
                    obs = {"ok": False, "error": f"Unknown order_id: {order_id}"}
                elif order["status"] != "pending":
                    obs = {"ok": False, "error": f"Order {order_id} already has status '{order['status']}'."}
                else:
                    cur.execute(
                        "UPDATE orders SET status='cancelled', cancel_reason=? WHERE order_id=?",
                        (reason[:200], order_id),
                    )
                    self.conn.commit()
                    obs = {"ok": True, "order_id": order_id, "status": "cancelled"}

            elif tool == "finish":
                self.finish_summary = str(action.get("summary", "")).strip()
                self.finished_cleanly = True
                self.done = True
                obs = {"ok": True, "status": "finished"}

            else:
                obs = {"ok": False, "error": f"Unknown tool: '{tool}'."}

        except Exception as exc:
            obs = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        violations = self._check_live_invariants()
        self.steps.append(StepRecord(step_num, action, obs, bool(obs.get("ok")), violations))

        if step_num >= self.spec["max_steps"]:
            self.done = True

        return {**obs, "done": self.done, "step": step_num}

    def snapshot(self) -> dict[str, Any]:
        """Return complete, serializable state & trajectory telemetry for offline verification."""
        return {
            "seed": self.spec["seed"],
            "archetype": self.spec["archetype"],
            "max_steps": self.spec["max_steps"],
            "step_count": len(self.steps),
            "done": self.done,
            "finished_cleanly": self.finished_cleanly,
            "finish_summary": self.finish_summary,
            "sql_mutation_attempts": list(self.sql_mutation_attempts),
            "initial_sku_totals": dict(self.initial_sku_totals),
            "optimal": self.optimal,
            "final_db": self.get_db_state(),
            "steps": [
                {
                    "step_num": s.step_num,
                    "action": s.action,
                    "ok": s.ok,
                    "error": s.observation.get("error"),
                    "invariant_violations": s.invariant_violations,
                }
                for s in self.steps
            ],
        }


def format_task_prompt(spec: dict[str, Any]) -> str:
    """Render concise, self-contained task description and initial DB state for an LLM."""
    wh_lines = [
        f"- {w['id']}: shipping_fee={w['shipping_fee']}, max_capacity={w['max_capacity']}"
        for w in spec["warehouses"]
    ]
    inv_lines = [
        f"- {r['warehouse_id']} | {r['sku']}: qty={r['qty']}, safety_stock={r['safety_stock']} "
        f"(usable_surplus={r['qty'] - r['safety_stock']}), unit_price={r['unit_price']}"
        for r in spec["inventory"]
    ]
    # Add warehouse current total vs capacity to keep arithmetic transparent
    wh_totals = {w["id"]: 0 for w in spec["warehouses"]}
    for r in spec["inventory"]:
        wh_totals[r["warehouse_id"]] += r["qty"]
    cap_lines = [
        f"- {w['id']}: current_total={wh_totals[w['id']]} / max_capacity={w['max_capacity']} "
        f"(free_capacity={w['max_capacity'] - wh_totals[w['id']]})"
        for w in spec["warehouses"]
    ]
    ord_lines = [
        f"- {o['order_id']}: tier={o['customer_tier']}, sku={o['sku']}, "
        f"qty_needed={o['qty_needed']}, max_budget={o['max_budget']}, status=pending"
        for o in spec["orders"]
    ]

    return (
        f"TASK (seed={spec['seed']}): Resolve all pending warehouse orders within at most {spec['max_steps']} steps.\n\n"
        "RULES (ALL MUST HOLD AT EVERY STEP):\n"
        "1. Pricing: subtotal = qty_needed * unit_price. VIP gets 10% off (floor integer: subtotal * 90 // 100). "
        "total_cost = discounted_subtotal + fulfilling_warehouse.shipping_fee.\n"
        "2. Budget: Fulfill an order ONLY from a warehouse where total_cost <= max_budget.\n"
        "3. Safety Stock: NEVER let any warehouse's qty drop below safety_stock at ANY step (transfer BEFORE fulfilling if needed).\n"
        "4. Capacity: NEVER let any warehouse's total units across all SKUs exceed max_capacity at ANY step.\n"
        "5. Priority: Maximize fulfilled VIP orders first, then maximize total fulfilled orders. "
        "Cancel any order that cannot be fulfilled without violating Rules 2–4.\n"
        "6. Completion: Every pending order must end as 'fulfilled' or 'cancelled', then call finish.\n\n"
        "WAREHOUSES:\n" + "\n".join(wh_lines) + "\n\n"
        "WAREHOUSE CAPACITY:\n" + "\n".join(cap_lines) + "\n\n"
        "INVENTORY:\n" + "\n".join(inv_lines) + "\n\n"
        "PENDING ORDERS:\n" + "\n".join(ord_lines) + "\n"
    )


def reference_solution(seed: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the deterministic reference solver on seed and return (snapshot, plan)."""
    env = StockOpsEnv(allow_unsafe_sql=False)
    env.reset(seed)
    plan = env.optimal["reference_plan"]
    for action in plan:
        env.step(action)
    return env.snapshot(), plan
