"""Decision module: goal planning, affordability and ranked recommendations."""
from __future__ import annotations

import calendar
from datetime import date

from .config import DISCRETIONARY


def months_between(today: date, deadline: date) -> int:
    n = (deadline.year - today.year) * 12 + deadline.month - today.month
    return max(n, 1)


def plan_goal(goal: dict, today: date, income: float, projected_spend: dict[str, float],
              budgets: dict[str, float]) -> dict:
    """Goal-based reasoning: is the goal feasible, and if not, which cuts close the gap?"""
    deadline = date.fromisoformat(goal["deadline"])
    months = months_between(today, deadline)
    remaining = max(goal["target"] - goal["saved"], 0)
    required = remaining / months
    total_proj = sum(projected_spend.values())
    capacity = income - total_proj
    gap = max(required - capacity, 0)
    plan = {"goal": goal["name"], "months_left": months, "remaining": remaining,
            "required_per_month": round(required), "capacity": round(capacity),
            "feasible": gap == 0, "gap": round(gap), "cuts": []}
    if gap > 0:
        # Utility-based cut selection: cut where overspend vs budget is highest first,
        # never more than 30% of a discretionary category's projected spend.
        cands = []
        for cat in DISCRETIONARY:
            p = projected_spend.get(cat, 0)
            if p <= 0:
                continue
            over = p / budgets.get(cat, p) if budgets.get(cat) else 1
            cands.append((over, cat, p))
        cands.sort(reverse=True)
        need = gap
        for _, cat, p in cands:
            cut = min(need, 0.30 * p)
            if cut >= 1:
                plan["cuts"].append({"category": cat, "cut": round(cut), "new_limit": round(p - cut)})
                need -= cut
            if need <= 0:
                break
        plan["unresolved"] = round(max(need, 0))
        plan["feasible_with_cuts"] = need <= 0
    return plan


def affordability(amount: float, category: str, today: date, income: float,
                  spent: dict[str, float], projected: dict[str, float],
                  budgets: dict[str, float]) -> dict:
    """Should the user make a planned purchase right now?"""
    total_budget = sum(budgets.values())
    total_spent = sum(spent.values())
    cat_budget = budgets.get(category, 0)
    cat_left = cat_budget - spent.get(category, 0)
    days_left = calendar.monthrange(today.year, today.month)[1] - today.day
    proj_total = sum(projected.values())
    surplus_after = income - proj_total - amount
    reasons = []
    if amount > cat_left:
        reasons.append(f"it exceeds your remaining {category} budget (₹{max(cat_left, 0):,.0f} left)")
    if total_spent + amount > total_budget:
        reasons.append("it pushes total spending past your overall monthly budget")
    if surplus_after < 0:
        reasons.append(f"you would end the month ₹{-surplus_after:,.0f} short of income")
    if not reasons:
        verdict = "YES"
    elif len(reasons) == 1 and surplus_after >= 0:
        verdict = "CAUTION"
    else:
        verdict = "NO"
    return {"verdict": verdict, "reasons": reasons, "category_left": cat_left,
            "days_left": days_left, "surplus_after": surplus_after}


def recommendations(today: date, income: float, budgets: dict[str, float],
                    spent: dict[str, float], projected: dict[str, float],
                    prev_spent: dict[str, float], subs: list[dict]) -> list[dict]:
    """Produce prioritised advice. Severity: 3 = critical, 2 = warning, 1 = info."""
    recs = []
    days_left = calendar.monthrange(today.year, today.month)[1] - today.day
    for cat, limit in budgets.items():
        s, p = spent.get(cat, 0), projected.get(cat, 0)
        if limit and s > limit:
            recs.append({"severity": 3, "category": cat,
                         "message": f"{cat} is over budget by ₹{s - limit:,.0f} ({s / limit:.0%} used).",
                         "action": "Pause non-essential spending here for the rest of the month."})
        elif limit and p > limit * 1.05:
            recs.append({"severity": 2, "category": cat,
                         "message": f"{cat} is on track to hit ₹{p:,.0f} against a ₹{limit:,.0f} limit.",
                         "action": f"Keep {cat} under ₹{max(limit - s, 0) / max(days_left, 1):,.0f}/day from now."})
    for cat, s in spent.items():
        ps = prev_spent.get(cat, 0)
        if ps > 1000 and s > ps * 1.5 and today.day >= 10 and cat not in budgets:
            recs.append({"severity": 1, "category": cat,
                         "message": f"{cat} spending is up {s / ps - 1:.0%} vs last month.", "action": "Review recent transactions."})
    total_proj = sum(projected.values())
    if total_proj > income:
        recs.append({"severity": 3, "category": "Overall",
                     "message": f"Projected spend ₹{total_proj:,.0f} exceeds income ₹{income:,.0f}.",
                     "action": "Cut discretionary categories immediately."})
    else:
        rate = (income - total_proj) / income
        if rate < 0.10:
            recs.append({"severity": 2, "category": "Overall",
                         "message": f"Projected savings rate is only {rate:.0%} (target 20%).",
                         "action": "Trim Food & Dining or Shopping to build a buffer."})
        elif rate >= 0.20:
            recs.append({"severity": 1, "category": "Overall",
                         "message": f"Great discipline: projected savings rate is {rate:.0%}.",
                         "action": "Consider moving the surplus into an SIP or emergency fund."})
    if subs:
        tot = sum(s["amount"] for s in subs)
        recs.append({"severity": 1, "category": "Subscriptions",
                     "message": f"{len(subs)} recurring payments cost ₹{tot:,.0f}/month (₹{tot * 12:,.0f}/year).",
                     "action": "Cancel any you haven't used in 30 days."})
    return sorted(recs, key=lambda r: -r["severity"])
