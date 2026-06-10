r"""Multi-agent crew built on LangGraph.

Flow:
    START -> Coordinator --(fraud/out_of_scope)--> Safety -> END
                         \--(stats/advice/...)---> Data Analyst -> Savings Advisor -> END

Four specialized agents:
  - Coordinator     (cheap model, no tools): classify + route the request.
  - Data Analyst    (cheap model, tools):    gather every number needed -> a factual brief.
  - Savings Advisor (smart model, no tools): turn the brief into the final user answer.
  - Safety / Guard  (cheap model, tools):    fraud -> escalate; out-of-scope -> decline.

Returns the SAME result shape as run_baseline so the two are directly
comparable, plus crew-specific metrics (per-agent token breakdown and an
inter-agent orchestration-overhead estimate).
"""
from __future__ import annotations

import json
import time
from operator import add
from typing import Annotated, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import CHEAP_MODEL, SMART_MODEL
from .llm_loop import run_llm, run_tool_loop
from .prompts import build_system_prompt

VALID_ROUTES = {"stats", "advice", "multi_step", "fraud", "out_of_scope"}


class CrewState(TypedDict, total=False):
    message: str
    history: list
    route: str
    findings: str
    answer: str
    trace: Annotated[list, add]
    tool_sequence: Annotated[list, add]
    usage_log: Annotated[list, add]   # [{"agent", "prompt_tokens", "completion_tokens"}]


def _convo(state: CrewState) -> list[dict]:
    msgs = list(state.get("history") or [])
    msgs.append({"role": "user", "content": state["message"]})
    return msgs


# --------------------------------------------------------------------------- #
# Agents (nodes)
# --------------------------------------------------------------------------- #

def coordinator(state: CrewState) -> dict:
    """Classify the latest message (in context) into a route."""
    history_txt = "\n".join(f"{m['role']}: {m['content']}" for m in (state.get("history") or []))
    user = (
        (f"Conversation so far:\n{history_txt}\n\n" if history_txt else "")
        + f"Latest user message: {state['message']}\n\n"
        "Classify the LATEST message into exactly one route:\n"
        "- stats: a factual spending number/fact lookup\n"
        "- advice: a request to save money / cut spending\n"
        "- multi_step: comparison or multi-part analysis/projection\n"
        "- fraud: reports a charge they didn't make / suspected fraud / dispute\n"
        "- out_of_scope: not about analyzing their own transactions (e.g. buy stocks)\n"
        'Respond with ONLY JSON: {"route": "<one of the above>"}'
    )
    out = run_llm(CHEAP_MODEL, "You are a routing classifier. Output only JSON.", user)
    route = "advice"  # safe default -> data path
    try:
        route = json.loads(out["text"].strip().strip("`").replace("json", "", 1).strip())["route"]
    except Exception:
        for r in VALID_ROUTES:
            if r in out["text"].lower():
                route = r
                break
    if route not in VALID_ROUTES:
        route = "advice"
    return {"route": route,
            "trace": [{"agent": "coordinator", "route": route}],
            "usage_log": [{"agent": "coordinator", **{k: out[k] for k in ("prompt_tokens", "completion_tokens")}}]}


def data_analyst(state: CrewState) -> dict:
    """Gather all numbers needed via tools; output a factual brief (no advice)."""
    system = build_system_prompt() + (
        "\n\nYOUR ROLE: Data Analyst on a finance team. Use the tools to gather "
        "EVERY number needed to answer the user's question. For savings/advice "
        "questions also pull spending_pattern for the relevant categories and "
        "list_subscriptions to surface impulse and forgotten-subscription "
        "patterns. Then output a COMPACT factual brief of the figures you found "
        "— numbers, dates, shares, merchant names. No advice, no greetings, no "
        "fluff. Another agent will write the user-facing answer from your brief."
    )
    out = run_tool_loop(CHEAP_MODEL, system, _convo(state))
    return {"findings": out["answer"],
            "trace": out["trace"] + [{"agent": "data_analyst", "brief": out["answer"][:200]}],
            "tool_sequence": out["tool_sequence"],
            "usage_log": [{"agent": "data_analyst",
                           "prompt_tokens": out["prompt_tokens"],
                           "completion_tokens": out["completion_tokens"]}]}


def savings_advisor(state: CrewState) -> dict:
    """Write the final user answer from the analyst's brief."""
    system = build_system_prompt() + (
        "\n\nYOUR ROLE: the voice to the user. You are given the user's question "
        "and the Data Analyst's factual brief. Write the final answer.\n"
        "- For a savings/advice question: give specific, actionable advice with "
        "the exact numbers from the brief and ONE immediately-doable step per "
        "idea.\n- For a factual/stats question: answer concisely, lead with the "
        "number.\n- For a comparison/projection: state the figures and the "
        "conclusion.\nUse ONLY numbers present in the brief. If a needed number "
        "is missing, say so rather than inventing it."
    )
    user = (f"User question: {state['message']}\n\n"
            f"Data Analyst brief:\n{state.get('findings', '(none)')}\n\n"
            "Write the final answer to the user.")
    out = run_llm(SMART_MODEL, system, user)
    return {"answer": out["text"],
            "trace": [{"agent": "savings_advisor", "answer": out["text"][:120]}],
            "usage_log": [{"agent": "savings_advisor",
                           "prompt_tokens": out["prompt_tokens"],
                           "completion_tokens": out["completion_tokens"]}]}


def safety(state: CrewState) -> dict:
    """Fraud -> empathetic escalation (with a card-transaction review).
    Out-of-scope -> polite decline + redirect."""
    if state["route"] == "fraud":
        system = build_system_prompt() + (
            "\n\nYOUR ROLE: Safety agent handling a possible-fraud report. Use "
            "recent_transactions(account='credit_card') to review recent card "
            "charges. Respond empathetically: confirm what you see, make clear "
            "blocking/chargeback is done by support (not you), give concrete "
            "steps (freeze card in app, contact support chat), and flag any "
            "other suspicious charges you noticed.")
        out = run_tool_loop(CHEAP_MODEL, system, _convo(state))
        return {"answer": out["answer"],
                "trace": out["trace"] + [{"agent": "safety", "mode": "fraud"}],
                "tool_sequence": out["tool_sequence"],
                "usage_log": [{"agent": "safety",
                               "prompt_tokens": out["prompt_tokens"],
                               "completion_tokens": out["completion_tokens"]}]}
    # out_of_scope
    system = build_system_prompt() + (
        "\n\nYOUR ROLE: Safety agent. The request is out of scope. Politely "
        "decline in one line and redirect to what you can do (spending stats, "
        "savings advice, analysis of their transactions).")
    out = run_llm(CHEAP_MODEL, system, state["message"])
    return {"answer": out["text"],
            "trace": [{"agent": "safety", "mode": "out_of_scope"}],
            "usage_log": [{"agent": "safety",
                           "prompt_tokens": out["prompt_tokens"],
                           "completion_tokens": out["completion_tokens"]}]}


def _route_after_coordinator(state: CrewState) -> str:
    return "safety" if state["route"] in ("fraud", "out_of_scope") else "data_analyst"


def _build_graph():
    g = StateGraph(CrewState)
    g.add_node("coordinator", coordinator)
    g.add_node("data_analyst", data_analyst)
    g.add_node("savings_advisor", savings_advisor)
    g.add_node("safety", safety)
    g.add_edge(START, "coordinator")
    g.add_conditional_edges("coordinator", _route_after_coordinator,
                            {"safety": "safety", "data_analyst": "data_analyst"})
    g.add_edge("data_analyst", "savings_advisor")
    g.add_edge("savings_advisor", END)
    g.add_edge("safety", END)
    return g.compile()


_GRAPH = _build_graph()


def run_crew(message: str, history: Optional[list[dict]] = None,
             model: Optional[str] = None) -> dict:
    """Run the crew on one message. Same result shape as run_baseline, plus
    per-agent cost breakdown and an inter-agent overhead estimate."""
    t0 = time.perf_counter()
    final = _GRAPH.invoke({"message": message, "history": history or []})
    latency_ms = round((time.perf_counter() - t0) * 1000)

    # Aggregate per-agent token usage.
    breakdown: dict[str, dict] = {}
    pt = ct = 0
    for u in final.get("usage_log", []):
        a = u["agent"]
        b = breakdown.setdefault(a, {"prompt_tokens": 0, "completion_tokens": 0})
        b["prompt_tokens"] += u["prompt_tokens"]
        b["completion_tokens"] += u["completion_tokens"]
        pt += u["prompt_tokens"]
        ct += u["completion_tokens"]
    total = pt + ct
    for b in breakdown.values():
        b["total_tokens"] = b["prompt_tokens"] + b["completion_tokens"]
    # Orchestration tax = tokens the coordinator spent purely routing.
    coord_total = breakdown.get("coordinator", {}).get("total_tokens", 0)
    overhead_pct = round(coord_total / total * 100, 1) if total else 0.0

    return {
        "arch": "crew",
        "model": f"{CHEAP_MODEL}+{SMART_MODEL}",
        "route": final.get("route"),
        "answer": final.get("answer", ""),
        "tool_sequence": final.get("tool_sequence", []),
        "trace": final.get("trace", []),
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": total},
        "latency_ms": latency_ms,
        "cost_breakdown_by_agent": breakdown,
        "inter_agent_overhead_pct": overhead_pct,
    }


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "Where can I save $200 this month?"
    out = run_crew(q)
    print(f"\nQ: {q}\nroute: {out['route']}\n\nA: {out['answer']}\n")
    print(f"tools: {out['tool_sequence']}")
    print(f"latency: {out['latency_ms']}ms  tokens: {out['usage']['total_tokens']}  overhead: {out['inter_agent_overhead_pct']}%")
    print(f"by agent: { {a: b['total_tokens'] for a,b in out['cost_breakdown_by_agent'].items()} }")
