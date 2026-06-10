"""Single-agent baseline: one LLM in a plain tool-use loop, no framework.

This is the control group for the crew comparison. It gets the SAME system
rules (prompts.py) and the SAME tools (tool_specs.py); the only thing different
from the crew is that one model does everything — routing, querying, advising,
and safety — by itself.
"""
from __future__ import annotations

import json
import time
from typing import Optional

from .config import DEFAULT_MODEL, get_client
from .prompts import build_system_prompt
from .tool_specs import TOOL_SPECS, call_tool

MAX_STEPS = 6  # tool rounds before we force a final answer (SLA guard)


def _result_preview(result: dict, n: int = 280) -> str:
    s = json.dumps(result, default=str)
    return s if len(s) <= n else s[:n] + "…"


def run_baseline(message: str, history: Optional[list[dict]] = None,
                 model: Optional[str] = None) -> dict:
    """Answer one user message.

    history: prior turns as [{"role": "user"/"assistant", "content": str}, ...]
             for multi-turn context.
    Returns a dict with the answer plus a trace (tool calls), token usage,
    latency, and the model used — the shape the API/UI and eval consume.
    """
    model = model or DEFAULT_MODEL
    client = get_client()

    messages = [{"role": "system", "content": build_system_prompt()}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": message})

    trace: list[dict] = []
    tool_sequence: list[str] = []
    prompt_tokens = completion_tokens = 0
    t0 = time.perf_counter()
    answer = ""

    for step in range(MAX_STEPS):
        resp = client.chat.completions.create(
            model=model, messages=messages, tools=TOOL_SPECS, tool_choice="auto",
        )
        if resp.usage:
            prompt_tokens += resp.usage.prompt_tokens or 0
            completion_tokens += resp.usage.completion_tokens or 0

        msg = resp.choices[0].message
        tool_calls = msg.tool_calls or []

        if not tool_calls:
            answer = msg.content or ""
            break

        # Record the assistant's tool-call turn, then execute each tool.
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in tool_calls
            ],
        })
        for tc in tool_calls:
            name = tc.function.name
            args = tc.function.arguments
            result = call_tool(name, args)
            tool_sequence.append(name)
            trace.append({"step": step, "tool": name,
                          "args": args if isinstance(args, str) else json.dumps(args),
                          "result_preview": _result_preview(result),
                          "result": json.dumps(result, default=str)})
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result, default=str)})
    else:
        # Exhausted MAX_STEPS without a final text answer — ask for a summary.
        messages.append({"role": "user",
                         "content": "Please give your final answer now using what you have."})
        resp = client.chat.completions.create(model=model, messages=messages)
        if resp.usage:
            prompt_tokens += resp.usage.prompt_tokens or 0
            completion_tokens += resp.usage.completion_tokens or 0
        answer = resp.choices[0].message.content or ""

    latency_ms = round((time.perf_counter() - t0) * 1000)
    return {
        "arch": "baseline",
        "model": model,
        "answer": answer,
        "tool_sequence": tool_sequence,
        "trace": trace,
        "usage": {"prompt_tokens": prompt_tokens,
                  "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
        "latency_ms": latency_ms,
    }


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "How much did I spend on coffee last month?"
    out = run_baseline(q)
    print(f"\nQ: {q}\n")
    print(f"A: {out['answer']}\n")
    print(f"tools: {out['tool_sequence']}")
    print(f"latency: {out['latency_ms']}ms  tokens: {out['usage']['total_tokens']}")
