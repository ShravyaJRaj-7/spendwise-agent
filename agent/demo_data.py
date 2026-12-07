"""Generates realistic, reproducible demo transactions (3 past months + current month)."""
from __future__ import annotations

import random
from datetime import date, timedelta

from .agent import SpendWiseAgent
from .config import CATEGORIES

FOOD = [("Swiggy", 250, 550), ("Zomato", 220, 500), ("Starbucks coffee", 280, 450),
        ("Dominos pizza", 350, 700), ("Lunch office canteen", 120, 220), ("Haldirams", 150, 400)]
GROC = [("BigBasket", 600, 1800), ("Blinkit", 250, 700), ("DMart", 900, 2200), ("Vegetables market", 150, 400)]
TRANS = [("Uber", 150, 450), ("Ola cab", 120, 380), ("Rapido", 60, 180), ("Petrol pump", 500, 1200), ("Namma Metro", 40, 80)]
SHOP = [("Amazon", 400, 1800), ("Myntra", 700, 2200), ("Flipkart", 500, 2500)]
ENT = [("BookMyShow movie", 300, 700), ("PVR Cinemas", 350, 800)]
HEALTH = [("Apollo Pharmacy", 150, 700), ("Cult fit", 800, 1200)]


def _month_start(today: date, back: int) -> date:
    y, m = today.year, today.month - back
    while m <= 0:
        y, m = y - 1, m + 12
    return date(y, m, 1)


def load_demo(agent: SpendWiseAgent, seed: int = 7) -> int:
    rng = random.Random(seed)
    agent.mem.reset()
    n = 0

    def add(d, desc, amt):
        nonlocal n
        cat = agent.clf.predict(desc)["category"]
        agent.mem.add_transaction(d, round(amt), desc, cat, 1.0, True)
        n += 1

    for back in (3, 2, 1, 0):
        start = _month_start(agent.today, back)
        last_day = agent.today if back == 0 else (_month_start(agent.today, back - 1) - timedelta(days=1))
        fixed = [(0, "House rent", 15000), (4, "Electricity bill BESCOM", rng.randint(900, 1400)),
                 (5, "Airtel broadband", 999), (6, "Jio recharge", 299),
                 (9, "Netflix", 649), (9, "Spotify", 119)]
        for offset, desc, amt in fixed:
            if start + timedelta(days=offset) <= last_day:   # never create future-dated entries
                add(start + timedelta(days=offset), desc, amt)
        if back == 0:
            add(start + timedelta(days=2), "BigBasket", 1450)
        d = start
        while d <= last_day:
            heavy_food = back == 0
            if rng.random() < (0.85 if heavy_food else 0.55):
                n_, lo, hi = rng.choice(FOOD)
                add(d, n_, rng.randint(lo, hi) * (1.25 if heavy_food else 1))
            if rng.random() < 0.15:
                n_, lo, hi = rng.choice(GROC); add(d, n_, rng.randint(lo, hi))
            if rng.random() < 0.30:
                n_, lo, hi = rng.choice(TRANS); add(d, n_, rng.randint(lo, hi))
            if rng.random() < 0.10:
                n_, lo, hi = rng.choice(SHOP); add(d, n_, rng.randint(lo, hi))
            if rng.random() < 0.07:
                n_, lo, hi = rng.choice(ENT); add(d, n_, rng.randint(lo, hi))
            if rng.random() < 0.06:
                n_, lo, hi = rng.choice(HEALTH); add(d, n_, rng.randint(lo, hi))
            d += timedelta(days=1)
    # one deliberate anomaly in the current month
    add(max(agent.today - timedelta(days=2), _month_start(agent.today, 0)), "Amazon headphones", 11999)
    return n
