"""Long-term memory of the agent, backed by SQLite."""
from __future__ import annotations

import sqlite3
from datetime import date

import pandas as pd

from .config import DEFAULT_BUDGETS, DEFAULT_INCOME

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions(
    id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT NOT NULL, amount REAL NOT NULL,
    description TEXT NOT NULL, category TEXT NOT NULL, confidence REAL DEFAULT 1.0,
    confirmed INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS budgets(category TEXT PRIMARY KEY, monthly_limit REAL NOT NULL);
CREATE TABLE IF NOT EXISTS goals(
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, target REAL NOT NULL,
    deadline TEXT NOT NULL, saved REAL DEFAULT 0);
CREATE TABLE IF NOT EXISTS feedback(description TEXT, category TEXT);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
"""


class Memory:
    def __init__(self, path: str = "spendwise.db") -> None:
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.executescript(SCHEMA)
        if not self.conn.execute("SELECT 1 FROM budgets").fetchone():
            self.conn.executemany("INSERT INTO budgets VALUES (?,?)", DEFAULT_BUDGETS.items())
        if self.get_setting("income") is None:
            self.set_setting("income", DEFAULT_INCOME)
        self.conn.commit()

    # ---- transactions
    def add_transaction(self, d: date, amount: float, desc: str, cat: str,
                        conf: float = 1.0, confirmed: bool = False) -> int:
        cur = self.conn.execute(
            "INSERT INTO transactions(date,amount,description,category,confidence,confirmed)"
            " VALUES (?,?,?,?,?,?)", (d.isoformat(), amount, desc, cat, conf, int(confirmed)))
        self.conn.commit()
        return cur.lastrowid

    def transactions(self) -> pd.DataFrame:
        df = pd.read_sql_query("SELECT * FROM transactions ORDER BY date, id", self.conn)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
        return df

    def recategorise(self, txn_id: int, cat: str) -> None:
        row = self.conn.execute("SELECT description FROM transactions WHERE id=?", (txn_id,)).fetchone()
        self.conn.execute("UPDATE transactions SET category=?, confirmed=1 WHERE id=?", (cat, txn_id))
        if row:
            self.conn.execute("INSERT INTO feedback VALUES (?,?)", (row[0], cat))
        self.conn.commit()

    def confirm(self, txn_id: int) -> None:
        row = self.conn.execute("SELECT description,category FROM transactions WHERE id=?", (txn_id,)).fetchone()
        self.conn.execute("UPDATE transactions SET confirmed=1 WHERE id=?", (txn_id,))
        if row:
            self.conn.execute("INSERT INTO feedback VALUES (?,?)", row)
        self.conn.commit()

    def feedback(self) -> list[tuple[str, str]]:
        return [tuple(r) for r in self.conn.execute("SELECT description, category FROM feedback")]

    # ---- budgets / settings
    def budgets(self) -> dict[str, float]:
        return dict(self.conn.execute("SELECT category, monthly_limit FROM budgets"))

    def set_budget(self, cat: str, limit: float) -> None:
        self.conn.execute("INSERT OR REPLACE INTO budgets VALUES (?,?)", (cat, limit))
        self.conn.commit()

    def get_setting(self, key: str):
        r = self.conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return float(r[0]) if r else None

    def set_setting(self, key: str, value) -> None:
        self.conn.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (key, str(value)))
        self.conn.commit()

    # ---- goals
    def add_goal(self, name: str, target: float, deadline: date, saved: float = 0) -> int:
        cur = self.conn.execute("INSERT INTO goals(name,target,deadline,saved) VALUES (?,?,?,?)",
                                (name, target, deadline.isoformat(), saved))
        self.conn.commit()
        return cur.lastrowid

    def goals(self) -> list[dict]:
        cur = self.conn.execute("SELECT id,name,target,deadline,saved FROM goals")
        return [dict(zip(("id", "name", "target", "deadline", "saved"), r)) for r in cur]

    def update_goal_saved(self, goal_id: int, saved: float) -> None:
        self.conn.execute("UPDATE goals SET saved=? WHERE id=?", (saved, goal_id))
        self.conn.commit()

    def reset(self) -> None:
        for t in ("transactions", "goals", "feedback"):
            self.conn.execute(f"DELETE FROM {t}")
        self.conn.commit()
