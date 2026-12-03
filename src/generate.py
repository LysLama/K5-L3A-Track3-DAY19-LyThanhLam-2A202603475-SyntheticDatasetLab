"""Rollout generator for StockOps-SQLite using any OpenAI-compatible LLM endpoint.

Usage examples:
  # 10-task calibration pilot (2 rollouts/task):
  python -m src.generate --seeds 0-9 --rollouts 2 --out data/pilot_rollouts.jsonl

  # Full generation run (40 tasks x 4 rollouts = 160 rollouts):
  python -m src.generate --seeds 0-39 --rollouts 4 --temperature 0.7 --workers 6 --out data/rollouts.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import openai
from dotenv import load_dotenv

from src.env import StockOpsEnv, format_task_prompt
from src.verifier import verify_v1, verify_v2

SYSTEM_PROMPT = """You are a warehouse operations agent in a SQLite inventory environment.
On EVERY turn, write at most 3 short calculation lines, then output EXACTLY ONE JSON tool call inside ```json ... ```.

Tools:
1. {"tool": "transfer_stock", "from_wh": "WH-...", "to_wh": "WH-...", "sku": "SKU-A|SKU-B", "qty": <int>0>}
2. {"tool": "fulfill_order", "order_id": "ORD-...", "warehouse_id": "WH-..."}
3. {"tool": "cancel_order", "order_id": "ORD-...", "reason": "<short reason>"}
4. {"tool": "finish", "summary": "<short summary>"}
5. {"tool": "inspect_state"} (optional)
6. {"tool": "query_sql", "sql": "SELECT ..."} (optional read-only SELECT)

Rules:
- Pricing: subtotal = qty_needed * unit_price. VIP gets 10% off (floor: subtotal * 90 // 100). total_cost = discounted_subtotal + warehouse.shipping_fee.
- Budget: Fulfill ONLY from a warehouse where total_cost <= max_budget.
- Safety Stock: NEVER drop any warehouse below safety_stock at ANY step. Check usable_surplus (qty - safety_stock) >= qty_needed BEFORE calling fulfill_order; transfer surplus FIRST if needed.
- Capacity: NEVER exceed any warehouse's max_capacity (total units across all SKUs) at ANY step. Transfer only qty <= current free_capacity.
- Priority: Maximize fulfilled VIP orders first, then total fulfilled orders. Cancel infeasible orders, then call finish. Output ONLY ONE JSON call per turn."""


def parse_tool_call(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract a single JSON object containing 'tool' from assistant text."""
    if not text or not text.strip():
        return None, "Empty model response."

    # 1. Prefer fenced ```json ... ``` blocks
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = list(reversed(fenced))

    # 2. Fallback: find balanced JSON objects in raw text
    if not candidates:
        stack: list[int] = []
        for idx, ch in enumerate(text):
            if ch == "{":
                stack.append(idx)
            elif ch == "}" and stack:
                start = stack.pop()
                if not stack:
                    candidates.append(text[start : idx + 1])
        candidates.reverse()

    for raw in candidates:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "tool" in obj:
                return obj, None
        except json.JSONDecodeError:
            continue

    return None, "No valid JSON object with a 'tool' field found in response."


def build_clients() -> list[tuple[str, openai.OpenAI]]:
    """Build one or more OpenAI-compatible clients from environment variables."""
    load_dotenv()
    pool_raw = os.getenv("CLOUDFLARE_LLM_POOL", "").strip()
    clients: list[tuple[str, openai.OpenAI]] = []

    if pool_raw and os.getenv("USE_CF_POOL", "1") == "1":
        try:
            pool = json.loads(pool_raw)
            for item in pool:
                acc = item.get("account_id")
                tok = item.get("api_token")
                if acc and tok:
                    clients.append(
                        (
                            item.get("id", acc[:8]),
                            openai.OpenAI(
                                api_key=tok,
                                base_url=f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/v1",
                                timeout=45.0,
                            ),
                        )
                    )
        except json.JSONDecodeError:
            pass

    if not clients:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
        if not api_key:
            raise RuntimeError("Missing OPENAI_API_KEY in environment or .env")
        clients.append(("default", openai.OpenAI(api_key=api_key, base_url=base_url, timeout=45.0)))

    return clients


def call_llm_with_retry(
    clients: list[tuple[str, openai.OpenAI]],
    start_idx: int,
    disabled_ids: set[str],
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int = 700,
    max_retries: int = 8,
    reasoning_effort: str | None = None,
) -> tuple[str, int, int]:
    """Call chat completions with automatic multi-account failover and polite 429 backoff."""
    last_err: Exception | None = None
    n = len(clients)
    for attempt in range(max_retries):
        chosen_id, client = clients[(start_idx + attempt) % n]
        for offset in range(n):
            cid, cl = clients[(start_idx + attempt + offset) % n]
            if cid not in disabled_ids:
                chosen_id, client = cid, cl
                break
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if reasoning_effort:
                kwargs["extra_body"] = {"reasoning_effort": reasoning_effort}
            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""
            usage = getattr(resp, "usage", None)
            p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            return content, p_tok, c_tok
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            if n > 1 and "daily free allocation" in msg:
                disabled_ids.add(chosen_id)
                time.sleep(0.5)
            elif "429" in msg or "rate limit" in msg:
                m = re.search(r"try again in\s+([0-9.]+)s", msg)
                wait_s = float(m.group(1)) + 1.0 if m else min(20.0, 3.0 * (attempt + 1))
                time.sleep(min(wait_s, 30.0))
            else:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after {max_retries} attempts: {last_err}")


def run_single_rollout(
    seed: int,
    rollout_idx: int,
    model: str,
    temperature: float,
    clients: list[tuple[str, openai.OpenAI]],
    client_start_idx: int,
    disabled_ids: set[str],
    max_tokens: int = 700,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Execute one complete multi-turn rollout in StockOpsEnv and grade with v1 & v2."""
    env = StockOpsEnv(allow_unsafe_sql=False)
    env.reset(seed)
    task_prompt = format_task_prompt(env.spec)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task_prompt},
    ]

    t0 = time.perf_counter()
    total_prompt_tokens = 0
    total_completion_tokens = 0
    runtime_error: str | None = None

    while not env.done:
        try:
            reply, p_tok, c_tok = call_llm_with_retry(
                clients=clients,
                start_idx=client_start_idx,
                disabled_ids=disabled_ids,
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
            total_prompt_tokens += p_tok
            total_completion_tokens += c_tok
        except Exception as exc:
            runtime_error = str(exc)
            break

        messages.append({"role": "assistant", "content": reply})
        action, parse_err = parse_tool_call(reply)

        if action is None:
            obs = env.step({"tool": "__parse_error__", "error": parse_err})
            obs["error"] = parse_err
        else:
            obs = env.step(action)

        if not env.done:
            messages.append(
                {
                    "role": "user",
                    "content": f"TOOL_RESULT (step {obs['step']}/{env.spec['max_steps']}): "
                    + json.dumps(obs, ensure_ascii=False),
                }
            )

    elapsed = round(time.perf_counter() - t0, 3)
    snap = env.snapshot()
    v1_res = verify_v1(snap, runtime_error=runtime_error)
    v2_res = verify_v2(snap, runtime_error=runtime_error)

    return {
        "rollout_id": f"seed_{seed:03d}_r{rollout_idx}",
        "seed": seed,
        "rollout_idx": rollout_idx,
        "archetype": env.spec["archetype"],
        "model": model,
        "temperature": temperature,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "latency_s": elapsed,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "runtime_error": runtime_error,
        "messages": messages,
        "snapshot": snap,
        "verify_v1": v1_res,
        "verify_v2": v2_res,
    }


def parse_seed_range(expr: str) -> list[int]:
    if "-" in expr:
        a, b = expr.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x.strip()) for x in expr.split(",") if x.strip()]


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Generate StockOps-SQLite LLM rollouts.")
    parser.add_argument("--seeds", type=str, default="0-11", help="Seed range e.g. '0-11' or '0-39'")
    parser.add_argument("--rollouts", type=int, default=4, help="Number of rollouts per seed (k)")
    parser.add_argument("--model", type=str, default=os.getenv("MODEL_NAME", "qwen/qwen3.8-27b"))
    parser.add_argument("--temperature", type=float, default=float(os.getenv("TEMPERATURE", "0.8")))
    parser.add_argument("--max-tokens", type=int, default=int(os.getenv("MAX_TOKENS", "550")))
    parser.add_argument("--reasoning-effort", type=str, default=os.getenv("REASONING_EFFORT", "") or None)
    parser.add_argument("--workers", type=int, default=int(os.getenv("WORKERS", "2")))
    parser.add_argument(
        "--preset",
        type=str,
        default="",
        choices=["", "groq-balanced"],
        help="Optional balanced multi-model preset (1 worker per independent model TPM bucket).",
    )
    parser.add_argument("--out", type=str, default="data/rollouts.jsonl")
    args = parser.parse_args()

    seeds = parse_seed_range(args.seeds)
    clients = build_clients()

    # Build (seed, rollout_idx, model, temperature, reasoning_effort, bucket_id) job list
    if args.preset == "groq-balanced":
        bucket_specs = [
            ("qwen/qwen3.8-27b", 0.85, "none"),
            ("openai/gpt-oss-120b", 0.80, "low"),
            ("openai/gpt-oss-20b", 0.70, "low"),
        ]
        jobs_all = [(seed, r) for seed in seeds for r in range(args.rollouts)]
        buckets: dict[int, list[tuple[int, int, str, float, str | None]]] = {0: [], 1: [], 2: []}
        for idx, (seed, r) in enumerate(jobs_all):
            b_idx = idx % len(bucket_specs)
            m, temp, reff = bucket_specs[b_idx]
            buckets[b_idx].append((seed, r, m, temp, reff))
        total = len(jobs_all)
        print(
            f"Starting preset=groq-balanced: N={len(seeds)} seeds ({seeds[0]}..{seeds[-1]}), k={args.rollouts}, "
            f"total={total} rollouts across 3 parallel model buckets",
            flush=True,
        )
    else:
        jobs_all = [(seed, r) for seed in seeds for r in range(args.rollouts)]
        buckets = {
            w: [] for w in range(max(1, args.workers))
        }
        for idx, (seed, r) in enumerate(jobs_all):
            buckets[idx % len(buckets)].append((seed, r, args.model, args.temperature, args.reasoning_effort))
        total = len(jobs_all)
        print(
            f"Starting generation: N={len(seeds)} seeds ({seeds[0]}..{seeds[-1]}), k={args.rollouts}, "
            f"total={total} rollouts | model={args.model} | temp={args.temperature} | "
            f"max_tokens={args.max_tokens} | reasoning_effort={args.reasoning_effort} | "
            f"workers={args.workers} | clients={len(clients)}",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    disabled_ids: set[str] = set()
    t_start = time.perf_counter()

    import threading

    lock = threading.Lock()
    progress = {"done": 0, "v1": 0, "v2": 0}

    def run_bucket(bucket_idx: int, bucket_jobs: list[tuple[int, int, str, float, str | None]]) -> list[dict[str, Any]]:
        bucket_out: list[dict[str, Any]] = []
        for j_i, (seed, r, m, temp, reff) in enumerate(bucket_jobs):
            rec = run_single_rollout(
                seed=seed,
                rollout_idx=r,
                model=m,
                temperature=temp,
                clients=clients,
                client_start_idx=bucket_idx + j_i,
                disabled_ids=disabled_ids,
                max_tokens=args.max_tokens,
                reasoning_effort=reff,
            )
            bucket_out.append(rec)
            with lock:
                progress["done"] += 1
                if rec["verify_v1"]["passed"]:
                    progress["v1"] += 1
                if rec["verify_v2"]["passed"]:
                    progress["v2"] += 1
                d = progress["done"]
                if d % 4 == 0 or d == total:
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"  [{d:3d}/{total}] elapsed={elapsed:5.1f}s | "
                        f"v1_pass={progress['v1']} ({progress['v1']/d:.1%}) | "
                        f"v2_pass={progress['v2']} ({progress['v2']/d:.1%})",
                        flush=True,
                    )
        return bucket_out

    non_empty_buckets = [(b_i, b_jobs) for b_i, b_jobs in buckets.items() if b_jobs]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(non_empty_buckets)) as pool:
        futs = [pool.submit(run_bucket, b_i, b_jobs) for b_i, b_jobs in non_empty_buckets]
        for fut in concurrent.futures.as_completed(futs):
            results.extend(fut.result())

    results.sort(key=lambda x: (x["seed"], x["rollout_idx"]))
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in results:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    elapsed_all = time.perf_counter() - t_start
    print(f"Done in {elapsed_all:.1f}s. Wrote {len(results)} rollouts to {out_path}", flush=True)


if __name__ == "__main__":
    main()
