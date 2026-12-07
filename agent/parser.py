"""Perception: natural-language parsing of expense entries and chat queries."""
from __future__ import annotations

import re
from datetime import date, timedelta

AMOUNT_RE = re.compile(r"(?:₹|rs\.?|inr)?\s*(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)", re.I)


def parse_expense(text: str, today: date) -> dict | None:
    """'swiggy 450 biryani yesterday' -> {amount, description, date}."""
    t = text.strip()
    d = today
    low = t.lower()
    if "yesterday" in low:
        d = today - timedelta(days=1)
        t = re.sub(r"yesterday", "", t, flags=re.I)
    elif "today" in low:
        t = re.sub(r"today", "", t, flags=re.I)
    iso = re.search(r"\d{4}-\d{2}-\d{2}", t)
    if iso:
        try:
            d = date.fromisoformat(iso.group())
            t = t.replace(iso.group(), "")
        except ValueError:
            pass
    m = AMOUNT_RE.search(t)
    if not m:
        return None
    amount = float(m.group(1).replace(",", ""))
    if amount <= 0:
        return None
    desc = (t[:m.start()] + " " + t[m.end():]).strip()
    desc = re.sub(r"\b(spent|paid|on|for|at|to|rs|inr|₹)\b", " ", desc, flags=re.I)
    desc = " ".join(desc.split()) or "unspecified expense"
    return {"amount": amount, "description": desc, "date": d}


def parse_amount(text: str) -> float | None:
    m = AMOUNT_RE.search(text)
    return float(m.group(1).replace(",", "")) if m else None
