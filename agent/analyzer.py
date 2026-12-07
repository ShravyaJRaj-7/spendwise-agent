"""Reasoning module: statistics over the agent's memory (anomalies, forecast, subscriptions)."""
from __future__ import annotations

import calendar
from datetime import date

import numpy as np
import pandas as pd

from .config import FIXED, MIN_HISTORY, ZSCORE_LIMIT


def month_df(df: pd.DataFrame, year: int, month: int) -> pd.DataFrame:
    if df.empty:
        return df
    return df[(df["date"].dt.year == year) & (df["date"].dt.month == month)]


def spent_by_category(df: pd.DataFrame, year: int, month: int) -> dict[str, float]:
    m = month_df(df, year, month)
    return m.groupby("category")["amount"].sum().to_dict() if not m.empty else {}


def prev_month(year: int, month: int) -> tuple[int, int]:
    return (year - 1, 12) if month == 1 else (year, month - 1)


def project_month_end(df: pd.DataFrame, today: date) -> dict[str, float]:
    """Forecast month-end spend per category.

    Fixed categories (rent, bills, education): max(actual so far, last month's total).
    Variable categories: actual + blended daily rate * remaining days, where the blend
    shrinks the noisy early-month rate toward last month's rate (weight = fraction of
    month elapsed). This stops one big early purchase from exploding the forecast.
    """
    y, m = today.year, today.month
    dim = calendar.monthrange(y, m)[1]
    elapsed = max(today.day, 1)
    remaining = dim - today.day
    py, pm = prev_month(y, m)
    pdim = calendar.monthrange(py, pm)[1]
    cur = spent_by_category(df, y, m)
    prev = spent_by_category(df, py, pm)
    w = elapsed / dim
    out = {}
    for cat in set(cur) | set(prev):
        s = cur.get(cat, 0.0)
        if cat in FIXED:
            out[cat] = max(s, prev.get(cat, 0.0))
        else:
            cur_rate = s / elapsed
            prev_rate = prev.get(cat, 0.0) / pdim
            rate = w * cur_rate + (1 - w) * prev_rate if prev_rate else cur_rate
            out[cat] = s + rate * remaining
    return out


def detect_anomaly(df: pd.DataFrame, category: str, amount: float, exclude_id: int | None = None,
                   description: str | None = None) -> dict | None:
    """Flag a transaction that is unusually large for its category.

    Uses z-score (robust fallback: IQR rule) on the category's earlier transactions.
    """
    hist = df[df["category"] == category]
    if exclude_id is not None:
        hist = hist[hist["id"] != exclude_id]
    if description:  # prefer the same merchant's own history when there is enough of it
        same = hist[hist["description"].str.lower() == description.lower()]
        if len(same) >= 2:
            hist = same
    x = hist["amount"].to_numpy(dtype=float)
    if len(x) < MIN_HISTORY:
        return None
    mean, std = x.mean(), x.std(ddof=1)
    q1, q3 = np.percentile(x, [25, 75])
    z = (amount - mean) / std if std > 0 else 0.0
    iqr_limit = q3 + 1.5 * (q3 - q1)
    # material AND statistically unusual: >= 2.5x the median plus (z-score or IQR rule)
    if amount >= 2.5 * np.median(x) and (z > ZSCORE_LIMIT or amount > iqr_limit):
        return {"z": round(float(z), 2), "typical": round(float(np.median(x)), 0),
                "times_typical": round(amount / float(np.median(x)), 1)}
    return None


def find_duplicates(df: pd.DataFrame, d: date, amount: float, desc: str) -> bool:
    if df.empty:
        return False
    same = df[(df["date"].dt.date == d) & (df["amount"] == amount)
              & (df["description"].str.lower() == desc.lower())]
    return len(same) > 0


def detect_subscriptions(df: pd.DataFrame) -> list[dict]:
    """Recurring charges: same description & amount in >= 3 distinct months."""
    if df.empty:
        return []
    d = df.copy()
    d["ym"] = d["date"].dt.to_period("M")
    d["key"] = d["description"].str.lower().str.strip()
    out = []
    for (key, amt), g in d.groupby(["key", "amount"]):
        if g["ym"].nunique() >= 3 and g["category"].iloc[0] != "Rent":
            out.append({"name": key.title(), "amount": float(amt),
                        "months": int(g["ym"].nunique()), "category": g["category"].iloc[0],
                        "yearly_cost": float(amt) * 12})
    return sorted(out, key=lambda s: -s["amount"])


def daily_series(df: pd.DataFrame, year: int, month: int) -> pd.Series:
    m = month_df(df, year, month)
    if m.empty:
        return pd.Series(dtype=float)
    return m.groupby(m["date"].dt.day)["amount"].sum()
