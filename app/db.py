"""CSV -> SQLite loader for the Personal Finance Coach.

The transaction dataset is static (842 rows, Dec 2024 - Nov 2025). We load it
once into a local SQLite file and add a few precomputed columns (hour, weekday,
is_weekend, abs_amount, is_expense) so the query tools in tools.py stay simple
and fast.

Important: the data ends 2025-11-30, so "today" for any relative query
("last week", "this month") is anchored to the latest transaction date in the
data, NOT the real wall-clock date. Use data_today() for that anchor.
"""
from __future__ import annotations

import csv
import datetime as dt
import os
import sqlite3
from pathlib import Path

_HERE = Path(__file__).resolve().parent
CSV_PATH = _HERE.parent / "starter" / "data" / "transactions.csv"
DB_PATH = _HERE.parent / "data" / "finance.db"

SCHEMA = """
CREATE TABLE transactions (
    id          INTEGER PRIMARY KEY,
    ts          TEXT NOT NULL,      -- ISO timestamp, e.g. 2025-06-01T08:14
    date        TEXT NOT NULL,      -- YYYY-MM-DD (for cheap range filters)
    merchant    TEXT NOT NULL,
    amount      REAL NOT NULL,      -- negative = expense, positive = income
    abs_amount  REAL NOT NULL,      -- always positive (handy for spending sums)
    currency    TEXT NOT NULL,
    category    TEXT NOT NULL,
    account     TEXT NOT NULL,      -- main_debit | credit_card
    recurring   INTEGER NOT NULL,   -- 0/1
    is_expense  INTEGER NOT NULL,   -- 1 if amount < 0
    hour        INTEGER NOT NULL,   -- 0-23
    weekday     INTEGER NOT NULL,   -- 0=Mon .. 6=Sun
    is_weekend  INTEGER NOT NULL    -- 1 if Sat/Sun
);
CREATE INDEX idx_date     ON transactions(date);
CREATE INDEX idx_category ON transactions(category);
CREATE INDEX idx_merchant ON transactions(merchant);
"""


def get_conn() -> sqlite3.Connection:
    """Open the SQLite DB (read-mostly). Rows come back as dict-like objects."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _parse_row(idx: int, r: dict) -> tuple:
    ts = r["date"]                       # e.g. 2024-12-01T11:14
    d = dt.datetime.fromisoformat(ts)
    amount = float(r["amount"])
    recurring = 1 if str(r["recurring"]).strip().lower() == "true" else 0
    return (
        idx,
        ts,
        d.date().isoformat(),
        r["merchant"],
        amount,
        abs(amount),
        r["currency"],
        r["category"],
        r["account"],
        recurring,
        1 if amount < 0 else 0,
        d.hour,
        d.weekday(),
        1 if d.weekday() >= 5 else 0,
    )


def load_transactions(force: bool = False) -> int:
    """(Re)build the SQLite DB from the CSV. Returns the row count.

    Idempotent: if the DB already exists and force is False, this is a no-op
    and returns the existing row count.
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists() and not force:
        with get_conn() as conn:
            n = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        return n

    if DB_PATH.exists():
        DB_PATH.unlink()

    with open(CSV_PATH, newline="") as f:
        rows = list(csv.DictReader(f))

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(SCHEMA)
        conn.executemany(
            "INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [_parse_row(i, r) for i, r in enumerate(rows)],
        )
        conn.commit()
    finally:
        conn.close()
    return len(rows)


def data_today() -> str:
    """The anchor 'today' = latest transaction date (YYYY-MM-DD).

    Relative queries ('last week', 'this month') are computed against this,
    because the dataset ends well before the real wall-clock date.
    """
    with get_conn() as conn:
        return conn.execute("SELECT MAX(date) FROM transactions").fetchone()[0]


if __name__ == "__main__":
    n = load_transactions(force=True)
    print(f"Loaded {n} transactions into {DB_PATH}")
    print(f"data_today() = {data_today()}")
