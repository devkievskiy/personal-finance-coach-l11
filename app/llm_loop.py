"""Small LLM helpers shared by the crew nodes: a tool-use loop and a plain
single-shot call. Both return token usage so the crew can attribute cost per
agent. Kept separate from baseline.py on purpose — the baseline is the
"no-framework" control and owns its own loop.
"""
from __future__ import annotations

import json
from typing import Optional

from .config import get_client
from .tool_specs import TOOL_SPECS, call_tool

MAX_STEPS = 5


def _preview(result: dict, n: int = 280) -> str:
    s = json.dumps(result, default=str)
    return s if len(s) <= n else s[:n] + "…"


def run_tool_loop(model: str, system: str, user_messages: list[dict],
                  max_steps: int = MAX_STEPS) -> dict:
    """Run an LLM tool-use loop. `user_messages` are the conversation messages
    (user/assistant turns) the node should act on. Returns answer + trace +
    per-call token totals."""
    client = get_client()
    messages = [{"role": "system", "content": system}] + user_messages
    trace: list[dict] = []
    tool_sequence: list[str] = []
    pt = ct = 0
    answer = ""

    for step in range(max_steps):
        resp = client.chat.completions.create(
            model=model, messages=messages, tools=TOOL_SPECS, tool_choice="auto")
        if resp.usage:
            pt += resp.usage.prompt_tokens or 0
            ct += resp.usage.completion_tokens or 0
        msg = resp.choices[0].message
        calls = msg.tool_calls or []
        if not calls:
            answer = msg.content or ""
            break
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [
                             {"id": tc.id, "type": "function",
                              "function": {"name": tc.function.name,
                                           "arguments": tc.function.arguments}}
                             for tc in calls]})
        for tc in calls:
            result = call_tool(tc.function.name, tc.function.arguments)
            tool_sequence.append(tc.function.name)
            trace.append({"step": step, "tool": tc.function.name,
                          "args": tc.function.arguments,
                          "result_preview": _preview(result),
                          "result": json.dumps(result, default=str)})
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result, default=str)})
    else:
        messages.append({"role": "user", "content": "Give your final answer now."})
        resp = client.chat.completions.create(model=model, messages=messages)
        if resp.usage:
            pt += resp.usage.prompt_tokens or 0
            ct += resp.usage.completion_tokens or 0
        answer = resp.choices[0].message.content or ""

    return {"answer": answer, "trace": trace, "tool_sequence": tool_sequence,
            "prompt_tokens": pt, "completion_tokens": ct}


def run_llm(model: str, system: str, user: str) -> dict:
    """Single LLM call, no tools. Returns text + token usage."""
    client = get_client()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}])
    u = resp.usage
    return {"text": resp.choices[0].message.content or "",
            "prompt_tokens": (u.prompt_tokens or 0) if u else 0,
            "completion_tokens": (u.completion_tokens or 0) if u else 0}
