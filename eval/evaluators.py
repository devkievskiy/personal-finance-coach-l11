"""Custom evaluators for the crew-vs-baseline comparison.

Three quality metrics (performance metrics — latency/cost/tokens — come from
the run itself / LangSmith traces, not here):

- tool_selection_accuracy : did the run use appropriate tools? (deterministic)
- groundedness            : share of $ figures in the answer that trace back to
                            a real tool result (deterministic, numeric matching)
- success                 : did the answer satisfy the task? (judge LLM, given
                            the ground-truth criteria)

Each core function takes the run result dict (from run_baseline/run_crew) plus
the golden task, and returns a float in [0, 1] (success also returns a reason).
LangSmith adapters live in run_experiment.py.
"""
from __future__ import annotations

import json
import re

from app.config import SMART_MODEL
from app.llm_loop import run_llm

# Money/quantity tokens: optional $, thousands commas, optional decimals.
# We only ground "significant" figures: anything with a $ or a decimal, or an
# integer >= 10 (skips incidental counts like "3 ideas", "2 weeks").
_NUM = re.compile(r"\$?\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d+)")


def _numbers(text: str, significant_only: bool = True) -> list[float]:
    out = []
    for m in _NUM.finditer(text or ""):
        raw = m.group(1).replace(",", "")
        had_dollar = m.group(0).strip().startswith("$")
        val = float(raw)
        if significant_only and not had_dollar and "." not in raw and val < 10:
            continue
        out.append(round(val, 2))
    return out


def tool_selection_accuracy(result: dict, task: dict) -> float:
    """1.0 if the run used appropriate tools, else 0.0.
    out_of_scope: correct = used NO tools. Others: used >=1 expected tool."""
    used = set(result.get("tool_sequence") or [])
    expected = set(task.get("expected_tools") or [])
    if task["route"] == "out_of_scope":
        return 1.0 if not used else 0.0
    return 1.0 if (used & expected) else 0.0


def groundedness(result: dict, task: dict | None = None) -> float:
    """Share of significant $ figures in the answer that match a number present
    in the tool results (within a small tolerance). No figures -> 1.0 (nothing
    to ground, e.g. an out-of-scope decline)."""
    answer_nums = _numbers(result.get("answer", ""))
    if not answer_nums:
        return 1.0
    trace_text = " ".join(t.get("result", "") for t in result.get("trace", []))
    trace_nums = _numbers(trace_text, significant_only=False)

    def supported(n: float) -> bool:
        return any(abs(n - tn) <= max(0.5, abs(n) * 0.01) for tn in trace_nums)

    hits = sum(1 for n in answer_nums if supported(n))
    return round(hits / len(answer_nums), 3)


_JUDGE_SYS = (
    "You are a strict evaluator for a personal-finance assistant. Given the "
    "user question, the pass criteria (with ground-truth facts), and the "
    "assistant's answer, decide if the answer PASSES. Be strict about grounded "
    "numbers and required behaviour (e.g. fraud must escalate, out-of-scope "
    "must decline). Respond ONLY with JSON: {\"pass\": true|false, \"reason\": \"...\"}."
)


def success(result: dict, task: dict) -> dict:
    """Judge-LLM pass/fail against the task's success criteria + ground truth."""
    truth = []
    if "expected_number" in task:
        truth.append(f"key figure ~= {task['expected_number']} (±{task.get('tolerance', 1)})")
    if "expected_substring" in task:
        truth.append(f"must reference: '{task['expected_substring']}'")
    user = (
        f"QUESTION: {task['question']}\n"
        f"PASS CRITERIA: {task['success_criteria']}\n"
        + (f"GROUND TRUTH: {'; '.join(truth)}\n" if truth else "")
        + f"\nASSISTANT ANSWER:\n{result.get('answer', '')}\n"
    )
    out = run_llm(SMART_MODEL, _JUDGE_SYS, user)
    txt = out["text"].strip().strip("`")
    if txt.lower().startswith("json"):
        txt = txt[4:].strip()
    try:
        verdict = json.loads(txt)
        return {"score": 1.0 if verdict.get("pass") else 0.0,
                "reason": verdict.get("reason", "")}
    except Exception:
        passed = '"pass": true' in txt.lower() or '"pass":true' in txt.lower()
        return {"score": 1.0 if passed else 0.0, "reason": txt[:200]}


def evaluate_one(result: dict, task: dict) -> dict:
    """All three metrics for a single run."""
    s = success(result, task)
    return {
        "success": s["score"],
        "success_reason": s["reason"],
        "tool_selection_accuracy": tool_selection_accuracy(result, task),
        "groundedness": groundedness(result, task),
    }
