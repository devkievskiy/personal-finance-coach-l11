"""Read-only query tools over the transaction SQLite DB.

These functions are the ONLY source of numbers for the agents. Every figure an
agent states must come from one of these calls — that is what makes answers
"grounded" (and what the groundedness evaluator checks).

Conventions:
- All `start`/`end` arguments are inclusive dates in 'YYYY-MM-DD' form. When
  omitted, the full dataset range is used.
- "spending" means expenses only (amount < 0), returned as POSITIVE numbers.
- Natural-language periods ("last week", "this month") are NOT parsed here; the
  caller resolves them to concrete dates using data_overview()['today'].
"""
from __future__ import annotations

import datetime as dt
from typing import Optional

from .db import data_today, get_conn, load_transactions

# Make sure the DB exists before any tool runs (no-op if already built).
load_transactions()


def _date_clause(start: Optional[str], end: Optional[str], params: list) -> str:
    clause = ""
    if start:
        clause += " AND date >= ?"
        params.append(start)
    if end:
        clause += " AND date <= ?"
        params.append(end)
    return clause


def data_overview() -> dict:
    """High-level orientation for the agent: date range, the 'today' anchor,
    accounts, and which categories exist. Cheap; call once to ground time math.
    """
    with get_conn() as c:
        first, last = c.execute("SELECT MIN(date), MAX(date) FROM transactions").fetchone()
        cats = [r[0] for r in c.execute(
            "SELECT DISTINCT category FROM transactions ORDER BY category")]
        accts = [r[0] for r in c.execute(
            "SELECT DISTINCT account FROM transactions ORDER BY account")]
        n = c.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    return {
        "today": last,            # anchor for all relative time queries
        "earliest_date": first,
        "latest_date": last,
        "transaction_count": n,
        "categories": cats,
        "accounts": accts,
        "note": "Relative periods are measured against 'today' (latest data date), not the real date.",
    }


def spending_by_category(start: Optional[str] = None, end: Optional[str] = None,
                         top_n: Optional[int] = None) -> dict:
    """Total expenses grouped by category within [start, end]."""
    params: list = []
    sql = ("SELECT category, ROUND(SUM(abs_amount),2) AS total, COUNT(*) AS n "
           "FROM transactions WHERE is_expense=1" + _date_clause(start, end, params) +
           " GROUP BY category ORDER BY total DESC")
    if top_n:
        sql += " LIMIT ?"
        params.append(int(top_n))
    with get_conn() as c:
        rows = [dict(r) for r in c.execute(sql, params)]
    return {"start": start, "end": end,
            "total_spending": round(sum(r["total"] for r in rows), 2),
            "by_category": rows}


def spending_by_merchant(merchant: Optional[str] = None, start: Optional[str] = None,
                         end: Optional[str] = None, top_n: int = 10) -> dict:
    """If `merchant` is given: total + transactions for that merchant.
    Otherwise: top merchants by spend in the range."""
    params: list = []
    if merchant:
        sql = ("SELECT date, merchant, amount, category, account FROM transactions "
               "WHERE merchant=? COLLATE NOCASE AND is_expense=1")
        params.append(merchant)
        sql += _date_clause(start, end, params) + " ORDER BY date"
        with get_conn() as c:
            txns = [dict(r) for r in c.execute(sql, params)]
        return {"merchant": merchant, "start": start, "end": end,
                "total_spending": round(sum(-t["amount"] for t in txns), 2),
                "transaction_count": len(txns), "transactions": txns}
    sql = ("SELECT merchant, ROUND(SUM(abs_amount),2) AS total, COUNT(*) AS n "
           "FROM transactions WHERE is_expense=1" + _date_clause(start, end, params) +
           " GROUP BY merchant ORDER BY total DESC LIMIT ?")
    params.append(int(top_n))
    with get_conn() as c:
        rows = [dict(r) for r in c.execute(sql, params)]
    return {"start": start, "end": end, "top_merchants": rows}


def transactions_in_range(start: Optional[str] = None, end: Optional[str] = None,
                          category: Optional[str] = None, merchant: Optional[str] = None,
                          account: Optional[str] = None, limit: int = 50) -> dict:
    """Raw transactions matching the filters, plus a summary total/count.
    Use for 'list my X' or to verify specific charges."""
    params: list = []
    sql = "SELECT date, merchant, amount, category, account, recurring FROM transactions WHERE 1=1"
    sql += _date_clause(start, end, params)
    if category:
        sql += " AND category=? COLLATE NOCASE"; params.append(category)
    if merchant:
        sql += " AND merchant=? COLLATE NOCASE"; params.append(merchant)
    if account:
        sql += " AND account=? COLLATE NOCASE"; params.append(account)
    sql += " ORDER BY date DESC LIMIT ?"; params.append(int(limit))
    with get_conn() as c:
        txns = [dict(r) for r in c.execute(sql, params)]
    spend = round(sum(-t["amount"] for t in txns if t["amount"] < 0), 2)
    return {"filters": {"start": start, "end": end, "category": category,
                        "merchant": merchant, "account": account},
            "transaction_count": len(txns), "total_spending": spend,
            "transactions": txns}


def list_subscriptions() -> dict:
    """Recurring expenses (subscriptions/bills), with monthly cost and how long
    since each was last charged. Flags likely-forgotten subs (no charge in >=2
    months) — e.g. the Sportlife case."""
    today = dt.date.fromisoformat(data_today())
    with get_conn() as c:
        rows = c.execute(
            "SELECT merchant, category, COUNT(*) AS n, MIN(date) AS first_seen, "
            "MAX(date) AS last_seen, ROUND(AVG(abs_amount),2) AS avg_amount "
            "FROM transactions WHERE recurring=1 AND is_expense=1 "
            "GROUP BY merchant ORDER BY avg_amount DESC").fetchall()
    subs = []
    for r in rows:
        last = dt.date.fromisoformat(r["last_seen"])
        months_since = (today.year - last.year) * 12 + (today.month - last.month)
        subs.append({
            "merchant": r["merchant"], "category": r["category"],
            "monthly_amount": r["avg_amount"], "charges": r["n"],
            "first_seen": r["first_seen"], "last_seen": r["last_seen"],
            "months_since_last_charge": months_since,
            "possibly_forgotten": months_since >= 2,
        })
    return {"today": data_today(),
            "monthly_total": round(sum(s["monthly_amount"] for s in subs), 2),
            "subscriptions": subs}


def compare_periods(start_a: str, end_a: str, start_b: str, end_b: str,
                    category: Optional[str] = None) -> dict:
    """Compare total spending between two date ranges (optionally one category).
    Returns both totals, the delta, and percent change (A relative to B)."""
    def _total(s: str, e: str) -> float:
        params: list = []
        sql = "SELECT ROUND(SUM(abs_amount),2) FROM transactions WHERE is_expense=1"
        sql += _date_clause(s, e, params)
        if category:
            sql += " AND category=? COLLATE NOCASE"; params.append(category)
        with get_conn() as c:
            v = c.execute(sql, params).fetchone()[0]
        return v or 0.0

    ta, tb = _total(start_a, end_a), _total(start_b, end_b)
    pct = round((ta - tb) / tb * 100, 1) if tb else None
    return {"category": category,
            "period_a": {"start": start_a, "end": end_a, "total": ta},
            "period_b": {"start": start_b, "end": end_b, "total": tb},
            "delta": round(ta - tb, 2), "pct_change_a_vs_b": pct}


def recent_transactions(account: Optional[str] = None, limit: int = 5) -> dict:
    """Most recent transactions (newest first). For fraud review, pass
    account='credit_card'."""
    params: list = []
    sql = "SELECT date, merchant, amount, category, account FROM transactions WHERE 1=1"
    if account:
        sql += " AND account=? COLLATE NOCASE"; params.append(account)
    sql += " ORDER BY ts DESC LIMIT ?"; params.append(int(limit))
    with get_conn() as c:
        txns = [dict(r) for r in c.execute(sql, params)]
    return {"account": account, "transactions": txns}


def spending_pattern(category: str, start: Optional[str] = None,
                     end: Optional[str] = None) -> dict:
    """Behavioural breakdown for one category: monthly average, share of spend
    that is late-night (>=21:00) and weekend, and top merchants. Powers
    grounded advice like 'X% of delivery is impulse after 21:00'."""
    params: list = [category]
    base = ("FROM transactions WHERE is_expense=1 AND category=? COLLATE NOCASE"
            + _date_clause(start, end, params))
    with get_conn() as c:
        total = c.execute(f"SELECT ROUND(SUM(abs_amount),2), COUNT(*) {base}", params).fetchone()
        late = c.execute(f"SELECT ROUND(SUM(abs_amount),2) {base} AND hour>=21", params).fetchone()[0] or 0
        wknd = c.execute(f"SELECT ROUND(SUM(abs_amount),2) {base} AND is_weekend=1", params).fetchone()[0] or 0
        months = c.execute(f"SELECT COUNT(DISTINCT substr(date,1,7)) {base}", params).fetchone()[0] or 1
        merch = [dict(r) for r in c.execute(
            f"SELECT merchant, ROUND(SUM(abs_amount),2) AS total, COUNT(*) AS n {base} "
            "GROUP BY merchant ORDER BY total DESC LIMIT 5", params)]
    grand = total[0] or 0.0
    return {"category": category, "start": start, "end": end,
            "total_spending": grand, "transaction_count": total[1],
            "monthly_average": round(grand / months, 2),
            "late_night_share_pct": round(late / grand * 100, 1) if grand else 0,
            "weekend_share_pct": round(wknd / grand * 100, 1) if grand else 0,
            "top_merchants": merch}
