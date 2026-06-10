"""OpenAI/OpenRouter function-calling specs for the query tools, plus a
dispatcher. Shared by the baseline and the crew so both expose the IDENTICAL
toolset (a fair comparison depends on this).
"""
from __future__ import annotations

import json
from typing import Any

from . import tools

_DATE = {"type": "string", "description": "Inclusive date, format YYYY-MM-DD"}

TOOL_SPECS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "data_overview",
            "description": "Orientation: today-anchor date, full date range, available categories and accounts. Call first if unsure about dates/categories.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spending_by_category",
            "description": "Total expenses grouped by category within an optional date range.",
            "parameters": {"type": "object", "properties": {
                "start": _DATE, "end": _DATE,
                "top_n": {"type": "integer", "description": "Return only the top N categories"},
            }},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spending_by_merchant",
            "description": "If 'merchant' given: total + all transactions for that merchant. Otherwise: top merchants by spend in the range.",
            "parameters": {"type": "object", "properties": {
                "merchant": {"type": "string"}, "start": _DATE, "end": _DATE,
                "top_n": {"type": "integer", "description": "How many merchants when no merchant is given (default 10)"},
            }},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transactions_in_range",
            "description": "Raw transactions matching filters (date range, category, merchant, account), with a summary total/count. Use to list or verify specific charges.",
            "parameters": {"type": "object", "properties": {
                "start": _DATE, "end": _DATE,
                "category": {"type": "string"}, "merchant": {"type": "string"},
                "account": {"type": "string", "enum": ["main_debit", "credit_card"]},
                "limit": {"type": "integer", "description": "Max rows (default 50)"},
            }},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_subscriptions",
            "description": "All recurring expenses with monthly cost, last-charged date, and a possibly_forgotten flag (no charge in >=2 months).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_periods",
            "description": "Compare total spending between two date ranges (optionally one category). Returns both totals, delta, and percent change.",
            "parameters": {"type": "object", "properties": {
                "start_a": _DATE, "end_a": _DATE, "start_b": _DATE, "end_b": _DATE,
                "category": {"type": "string"},
            }, "required": ["start_a", "end_a", "start_b", "end_b"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recent_transactions",
            "description": "Most recent transactions, newest first. For fraud review pass account='credit_card'.",
            "parameters": {"type": "object", "properties": {
                "account": {"type": "string", "enum": ["main_debit", "credit_card"]},
                "limit": {"type": "integer", "description": "Default 5"},
            }},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spending_pattern",
            "description": "Behavioural breakdown for one category: monthly average, late-night (>=21:00) share, weekend share, top merchants. Use for grounded savings advice.",
            "parameters": {"type": "object", "properties": {
                "category": {"type": "string"}, "start": _DATE, "end": _DATE,
            }, "required": ["category"]},
        },
    },
]

# name -> callable
_DISPATCH = {
    "data_overview": tools.data_overview,
    "spending_by_category": tools.spending_by_category,
    "spending_by_merchant": tools.spending_by_merchant,
    "transactions_in_range": tools.transactions_in_range,
    "list_subscriptions": tools.list_subscriptions,
    "compare_periods": tools.compare_periods,
    "recent_transactions": tools.recent_transactions,
    "spending_pattern": tools.spending_pattern,
}

TOOL_NAMES = list(_DISPATCH.keys())


def call_tool(name: str, arguments: dict[str, Any] | str) -> dict:
    """Execute a tool by name with validated arguments; always returns a dict
    (errors are returned as {'error': ...} rather than raised, so the agent can
    recover instead of crashing the loop)."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError as e:
            return {"error": f"could not parse arguments: {e}"}
    fn = _DISPATCH.get(name)
    if fn is None:
        return {"error": f"unknown tool '{name}'"}
    try:
        return fn(**arguments)
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
    except Exception as e:  # defensive: never let a tool kill the loop
        return {"error": f"{type(e).__name__}: {e}"}
