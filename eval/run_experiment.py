"""Run the golden set through both architectures and score them.

Two modes:
  local     (default): run everything in-process, score with the custom
            evaluators, print a crew-vs-baseline table, save eval/results.json.
            Works without any LangSmith account.
  langsmith (--langsmith): push the golden set as a LangSmith Dataset and run
            each architecture as a LangSmith Experiment with the same
            evaluators, so the comparison shows up in the LangSmith UI with
            latency/cost/token charts. Requires LANGSMITH_API_KEY.

Usage (from homework/):
  python -m eval.run_experiment
  python -m eval.run_experiment --langsmith
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from app.baseline import run_baseline
from app.config import CHEAP_MODEL, SMART_MODEL
from app.crew import run_crew
from eval.evaluators import (groundedness, success, tool_selection_accuracy)
from eval.golden_set import GOLDEN

RUNNERS = {"baseline": run_baseline, "crew": run_crew}
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"

# Approximate OpenRouter prices ($ per 1M tokens) — for a relative cost compare.
# LangSmith reports authoritative cost from traces; these are clearly estimates.
PRICES = {
    CHEAP_MODEL: {"in": 1.00, "out": 5.00},   # claude-haiku-4.5
    SMART_MODEL: {"in": 3.00, "out": 15.00},  # claude-sonnet-4.6
}
# Which model each crew agent uses (for per-agent cost estimation).
CREW_AGENT_MODEL = {"coordinator": CHEAP_MODEL, "data_analyst": CHEAP_MODEL,
                    "safety": CHEAP_MODEL, "savings_advisor": SMART_MODEL}


def _cost(model: str, pt: int, ct: int) -> float:
    p = PRICES.get(model, {"in": 3.0, "out": 15.0})
    return pt / 1e6 * p["in"] + ct / 1e6 * p["out"]


def estimate_cost(result: dict) -> float:
    """Estimate $ cost. Baseline = all tokens at its model's price. Crew = sum
    over agents at each agent's model price (so cheap roles are cheap)."""
    if result["arch"] == "baseline":
        u = result["usage"]
        return _cost(result["model"], u["prompt_tokens"], u["completion_tokens"])
    total = 0.0
    for agent, b in result.get("cost_breakdown_by_agent", {}).items():
        total += _cost(CREW_AGENT_MODEL.get(agent, SMART_MODEL),
                       b["prompt_tokens"], b["completion_tokens"])
    return total


def run_local(archs=("baseline", "crew")) -> list[dict]:
    rows = []
    for task in GOLDEN:
        for arch in archs:
            res = RUNNERS[arch](task["question"])
            s = success(res, task)
            row = {
                "task": task["id"], "route": task["route"], "arch": arch,
                "success": s["score"], "success_reason": s["reason"],
                "tool_selection_accuracy": tool_selection_accuracy(res, task),
                "groundedness": groundedness(res, task),
                "latency_ms": res["latency_ms"],
                "tokens": res["usage"]["total_tokens"],
                "cost_usd": round(estimate_cost(res), 5),
                "inter_agent_overhead_pct": res.get("inter_agent_overhead_pct"),
                "answer": res["answer"],
            }
            rows.append(row)
            flag = "OK " if row["success"] else "MISS"
            print(f"[{flag}] {arch:8} {task['id']:26} "
                  f"succ={row['success']:.0f} tool={row['tool_selection_accuracy']:.0f} "
                  f"grnd={row['groundedness']:.2f} {row['latency_ms']:>6}ms "
                  f"{row['tokens']:>5}tok ${row['cost_usd']:.4f}")
    return rows


def _agg(rows: list[dict], arch: str) -> dict:
    r = [x for x in rows if x["arch"] == arch]
    lat = sorted(x["latency_ms"] for x in r)
    def pct(p):
        return lat[min(len(lat) - 1, int(p / 100 * len(lat)))] if lat else 0
    return {
        "n": len(r),
        "success_rate": round(statistics.mean(x["success"] for x in r), 3),
        "tool_selection_accuracy": round(statistics.mean(x["tool_selection_accuracy"] for x in r), 3),
        "groundedness": round(statistics.mean(x["groundedness"] for x in r), 3),
        "latency_p50_ms": pct(50), "latency_p95_ms": pct(95),
        "tokens_per_task": round(statistics.mean(x["tokens"] for x in r)),
        "cost_per_task_usd": round(statistics.mean(x["cost_usd"] for x in r), 5),
        "sla_pass_rate_10s": round(statistics.mean(1.0 if x["latency_ms"] <= 10000 else 0.0 for x in r), 3),
    }


def print_report(rows: list[dict]):
    archs = sorted({x["arch"] for x in rows})
    aggs = {a: _agg(rows, a) for a in archs}
    metrics = ["success_rate", "tool_selection_accuracy", "groundedness",
               "latency_p50_ms", "latency_p95_ms", "tokens_per_task",
               "cost_per_task_usd", "sla_pass_rate_10s"]
    print("\n" + "=" * 64 + "\nCREW vs BASELINE  (n=%d tasks)\n" % len(GOLDEN) + "=" * 64)
    print(f"{'metric':26}" + "".join(f"{a:>16}" for a in archs))
    for m in metrics:
        print(f"{m:26}" + "".join(f"{aggs[a][m]:>16}" for a in archs))
    # success by route
    print("\nsuccess_rate by route:")
    for route in sorted({x["route"] for x in rows}):
        line = f"  {route:14}"
        for a in archs:
            rr = [x["success"] for x in rows if x["arch"] == a and x["route"] == route]
            line += f"{a}={statistics.mean(rr):.2f}  " if rr else ""
        print(line)
    if "crew" in aggs:
        ov = [x["inter_agent_overhead_pct"] for x in rows if x["arch"] == "crew" and x["inter_agent_overhead_pct"] is not None]
        if ov:
            print(f"\ncrew inter_agent_overhead_pct (mean): {statistics.mean(ov):.1f}%")
    return aggs


def main_local():
    rows = run_local()
    aggs = print_report(rows)
    RESULTS_PATH.write_text(json.dumps({"rows": rows, "aggregate": aggs}, indent=2))
    print(f"\nsaved {RESULTS_PATH}")


def main_langsmith():
    """Push dataset + run both architectures as LangSmith Experiments."""
    import os
    if not os.getenv("LANGSMITH_API_KEY"):
        sys.exit("LANGSMITH_API_KEY not set — add it to homework/.env first.")
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    from langsmith import Client

    client = Client()
    ds_name = "finance-coach-golden-v1"
    if not client.has_dataset(dataset_name=ds_name):
        ds = client.create_dataset(dataset_name=ds_name,
                                    description="Personal Finance Coach golden set (16 tasks).")
        client.create_examples(
            dataset_id=ds.id,
            inputs=[{"question": t["question"]} for t in GOLDEN],
            outputs=[{"route": t["route"]} for t in GOLDEN],
            metadata=[{k: t.get(k) for k in
                       ("id", "route", "expected_tools", "expected_number",
                        "expected_substring", "tolerance", "success_criteria")}
                      for t in GOLDEN],
        )
        print(f"created dataset '{ds_name}' with {len(GOLDEN)} examples")
    else:
        print(f"dataset '{ds_name}' already exists")

    # LangSmith evaluator adapters: read the run's outputs (our result dict) and
    # the example metadata (the golden task).
    def _task(example):
        # metadata holds the golden fields; inputs holds 'question'.
        t = dict(example.metadata or {})
        t.update(example.inputs or {})
        return t

    def ev_success(run, example):
        return {"key": "success", "score": success(run.outputs, _task(example))["score"]}

    def ev_tools(run, example):
        return {"key": "tool_selection_accuracy",
                "score": tool_selection_accuracy(run.outputs, _task(example))}

    def ev_ground(run, example):
        return {"key": "groundedness", "score": groundedness(run.outputs, _task(example))}

    evaluators = [ev_success, ev_tools, ev_ground]

    for arch in ("baseline", "crew"):
        runner = RUNNERS[arch]
        target = (lambda r: (lambda inputs: r(inputs["question"])))(runner)
        print(f"running LangSmith experiment for '{arch}' ...")
        client.evaluate(target, data=ds_name, evaluators=evaluators,
                        experiment_prefix=f"finance-{arch}",
                        metadata={"arch": arch})
    print("Done — open https://smith.langchain.com to compare the two experiments.")


if __name__ == "__main__":
    if "--langsmith" in sys.argv:
        main_langsmith()
    else:
        main_local()
