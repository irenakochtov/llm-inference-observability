"""Eval runner using execution accuracy.

Reads evals/eval_set.jsonl, calls the agent at AGENT_URL on each question,
then compares the agent's SQL output to the gold SQL by *executed rows*
(canonicalized: sorted, stringified, None-coerced to empty).

Helpers (run_sql / canonicalize / matches) are provided. You implement
eval_one() and summarize().

Run:
    uv run python evals/run_eval.py --out results/eval_baseline.json
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_FILE = ROOT / "evals" / "eval_set.jsonl"
DEFAULT_OUT_FILE = ROOT / "results" / "eval_baseline.json"
DB_DIR = ROOT / "data" / "bird"
AGENT_URL_DEFAULT = "http://localhost:8001/answer"


# ---------- Helpers (provided) -----------------------------------------

def run_sql(db_id: str, sql: str, timeout: float = 5.0) -> tuple[bool, list[tuple] | None, str | None]:
    """Run sql against db_id in read-only mode. Returns (ok, rows, error)."""
    path = DB_DIR / f"{db_id}.sqlite"
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=timeout) as conn:
            cur = conn.execute(sql)
            rows = cur.fetchall()
            return True, rows, None
    except Exception as e:  # noqa: BLE001
        return False, None, f"{type(e).__name__}: {e}"


def canonicalize(rows: list[tuple] | None) -> list[tuple] | None:
    """Sort rows; coerce cells to str; None -> ''."""
    if rows is None:
        return None
    return sorted(tuple("" if c is None else str(c) for c in row) for row in rows)


def matches(gold_rows: list[tuple] | None, pred_rows: list[tuple] | None) -> bool:
    if gold_rows is None or pred_rows is None:
        return False
    return canonicalize(gold_rows) == canonicalize(pred_rows)


# ---------- Implement these (Phase 5) ----------------------------------

def eval_one(question: dict, agent_url: str) -> dict:
    """Score one question using execution accuracy.

    Iteration convention:
    - iteration_0 = first generated SQL
    - iteration_1 = first revised SQL
    - iteration_2 = second revised SQL
    """
    db_id = question["db_id"]
    gold_sql = question["gold_sql"]

    gold_ok, gold_rows, gold_error = run_sql(db_id, gold_sql)

    started = time.monotonic()
    agent_error: str | None = None
    agent_payload: dict = {}

    try:
        with httpx.Client(timeout=120.0) as client:
            response = client.post(
                agent_url,
                json={
                    "question": question["question"],
                    "db": db_id,
                    "tags": {
                        "phase": "phase5-eval",
                        "db_id": db_id,
                    },
                },
            )
            response.raise_for_status()
            agent_payload = response.json()
    except Exception as e:  # noqa: BLE001
        agent_error = f"{type(e).__name__}: {e}"

    latency_seconds = time.monotonic() - started

    attempts: list[dict] = []

    if agent_payload:
        for item in agent_payload.get("history", []):
            if item.get("node") in {"generate_sql", "revise"} and item.get("sql"):
                sql = item["sql"]
                pred_ok, pred_rows, pred_error = run_sql(db_id, sql)
                attempts.append({
                    "node": item.get("node"),
                    "sql": sql,
                    "exec_ok": pred_ok,
                    "exec_error": pred_error,
                    "correct": matches(gold_rows, pred_rows) if gold_ok and pred_ok else False,
                    "row_count": len(pred_rows) if pred_rows is not None else None,
                })

    final_sql = agent_payload.get("sql") if agent_payload else ""
    final_ok, final_rows, final_error = run_sql(db_id, final_sql) if final_sql else (False, None, "no final sql")
    final_correct = matches(gold_rows, final_rows) if gold_ok and final_ok else False

    return {
        "question": question["question"],
        "db_id": db_id,
        "gold_sql": gold_sql,
        "gold_exec_ok": gold_ok,
        "gold_exec_error": gold_error,
        "agent_http_error": agent_error,
        "agent_ok": agent_payload.get("ok") if agent_payload else False,
        "agent_error": agent_payload.get("error") if agent_payload else agent_error,
        "final_sql": final_sql,
        "final_exec_ok": final_ok,
        "final_exec_error": final_error,
        "final_correct": final_correct,
        "agent_iterations": agent_payload.get("iterations") if agent_payload else 0,
        "latency_seconds": latency_seconds,
        "attempts": attempts,
    }


def summarize(results: list[dict]) -> dict:
    """Aggregate overall and per-iteration pass rates."""
    total = len(results)
    if total == 0:
        return {
            "total": 0,
            "overall_pass_rate": 0.0,
            "per_iteration_pass_rate": {},
        }

    max_attempts = max((len(r.get("attempts", [])) for r in results), default=0)
    max_attempts = max(max_attempts, 1)

    final_correct_count = sum(1 for r in results if r.get("final_correct"))
    agent_ok_count = sum(1 for r in results if r.get("agent_ok"))
    final_exec_ok_count = sum(1 for r in results if r.get("final_exec_ok"))

    per_iteration: dict[str, dict] = {}

    for idx in range(max_attempts):
        correct_count = 0
        exec_ok_count = 0

        for r in results:
            attempts = r.get("attempts", [])
            if not attempts:
                attempt = None
            elif idx < len(attempts):
                attempt = attempts[idx]
            else:
                # carry-forward last emitted attempt
                attempt = attempts[-1]

            if attempt and attempt.get("exec_ok"):
                exec_ok_count += 1
            if attempt and attempt.get("correct"):
                correct_count += 1

        per_iteration[f"iteration_{idx}"] = {
            "correct": correct_count,
            "exec_ok": exec_ok_count,
            "pass_rate": correct_count / total,
            "exec_ok_rate": exec_ok_count / total,
        }

    latencies = [r.get("latency_seconds", 0.0) for r in results]
    latencies_sorted = sorted(latencies)

    def percentile(values: list[float], p: float) -> float:
        if not values:
            return 0.0
        index = min(len(values) - 1, int(round((p / 100) * (len(values) - 1))))
        return values[index]

    return {
        "total": total,
        "agent_ok": agent_ok_count,
        "agent_ok_rate": agent_ok_count / total,
        "final_exec_ok": final_exec_ok_count,
        "final_exec_ok_rate": final_exec_ok_count / total,
        "final_correct": final_correct_count,
        "overall_pass_rate": final_correct_count / total,
        "per_iteration_pass_rate": per_iteration,
        "latency_seconds": {
            "avg": sum(latencies) / total,
            "p50": percentile(latencies_sorted, 50),
            "p95": percentile(latencies_sorted, 95),
            "max": max(latencies),
        },
    }


# ---------- Main (provided) --------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_FILE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_FILE)
    parser.add_argument("--agent-url", default=AGENT_URL_DEFAULT)
    args = parser.parse_args()

    questions = [json.loads(line) for line in args.eval_set.read_text().splitlines() if line.strip()]
    print(f"Loaded {len(questions)} eval questions from {args.eval_set}")

    results: list[dict] = []
    t0 = time.monotonic()
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q['db_id']}: {q['question'][:60]}...", flush=True)
        results.append(eval_one(q, args.agent_url))
    elapsed = time.monotonic() - t0

    summary = summarize(results)
    out = {
        "summary": summary,
        "wall_clock_seconds": elapsed,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"Wrote {args.out}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
