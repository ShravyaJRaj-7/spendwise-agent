"""The SpendWise agent: Perceive -> Think -> Act loop with memory and learning."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from . import analyzer, planner
from .classifier import ExpenseClassifier
from .config import CATEGORIES, CONFIDENCE_THRESHOLD, DISCRETIONARY
from .memory import Memory
from .parser import parse_amount, parse_expense


@dataclass
class StepResult:
    ok: bool
    summary: str
    trace: list[str] = field(default_factory=list)   # PERCEIVE / THINK / ACT log
    txn_id: int | None = None
    category: str | None = None
    confidence: float = 0.0
    needs_confirmation: bool = False
    alternatives: list = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)


class SpendWiseAgent:
    def __init__(self, db_path: str = "spendwise.db", today: date | None = None) -> None:
        self.mem = Memory(db_path)
        self.today = today or date.today()
        self.clf = ExpenseClassifier()
        self.retrain()

    # ------------------------------------------------------------ learning
    def retrain(self) -> None:
        self.clf.train(self.mem.feedback())

    def teach(self, txn_id: int, category: str) -> str:
        """User corrects a category -> agent stores it and retrains (online learning)."""
        self.mem.recategorise(txn_id, category)
        self.retrain()
        return f"Learned: similar transactions will now be filed under {category}."

    # ------------------------------------------------------------ state
    def state(self) -> dict:
        df = self.mem.transactions()
        y, m = self.today.year, self.today.month
        spent = analyzer.spent_by_category(df, y, m)
        projected = analyzer.project_month_end(df, self.today)
        prev = analyzer.spent_by_category(df, *analyzer.prev_month(y, m))
        return {"df": df, "spent": spent, "projected": projected, "prev": prev,
                "budgets": self.mem.budgets(), "income": self.mem.get_setting("income"),
                "subs": analyzer.detect_subscriptions(df)}

    # ------------------------------------------------------------ main loop
    def step(self, text: str) -> StepResult:
        """One full agent cycle for a new expense message."""
        trace = []
        # ---- PERCEIVE
        parsed = parse_expense(text, self.today)
        if not parsed:
            return StepResult(False, "I couldn't find an amount. Try: 'swiggy 450 dinner'.",
                              ["PERCEIVE: no amount found in input"])
        trace.append(f"PERCEIVE: amount=₹{parsed['amount']:,.0f}, description='{parsed['description']}', date={parsed['date']}")
        pred = self.clf.predict(parsed["description"])
        cat, conf = pred["category"], pred["confidence"]
        trace.append(f"PERCEIVE: ML classifier -> {cat} (confidence {conf:.0%})")

        df = self.mem.transactions()
        if analyzer.find_duplicates(df, parsed["date"], parsed["amount"], parsed["description"]):
            trace.append("THINK: identical transaction already exists today -> possible duplicate")
            dup_note = ["Possible duplicate: same amount and description already logged for this date."]
        else:
            dup_note = []

        # ---- THINK
        needs_conf = conf < CONFIDENCE_THRESHOLD
        if needs_conf:
            trace.append(f"THINK: confidence below {CONFIDENCE_THRESHOLD:.0%} -> will ask the user instead of guessing")
        anomaly = None if needs_conf else analyzer.detect_anomaly(df, cat, parsed["amount"], description=parsed["description"])
        if anomaly:
            trace.append(f"THINK: z-score {anomaly['z']} -> {anomaly['times_typical']}x the typical {cat} expense")

        # ---- ACT: store, then re-evaluate the world
        tid = self.mem.add_transaction(parsed["date"], parsed["amount"], parsed["description"], cat, conf)
        trace.append(f"ACT: saved transaction #{tid} to memory")
        st = self.state()
        alerts = list(dup_note)
        if anomaly:
            alerts.append(f"Unusual amount: ₹{parsed['amount']:,.0f} is {anomaly['times_typical']}x your typical {cat} "
                          f"expense (₹{anomaly['typical']:,.0f}).")
        limit = st["budgets"].get(cat)
        spent_c = st["spent"].get(cat, 0)
        if limit and parsed["date"].month == self.today.month:
            before = spent_c - parsed["amount"]
            if before <= limit < spent_c:
                alerts.append(f"Budget breached: {cat} is now ₹{spent_c - limit:,.0f} over its ₹{limit:,.0f} limit.")
                trace.append("THINK: this transaction crossed the category budget")
            elif spent_c > limit:
                alerts.append(f"Over budget: {cat} is ₹{spent_c - limit:,.0f} above its ₹{limit:,.0f} limit.")
                trace.append("THINK: category is already over budget")
            elif spent_c >= 0.8 * limit and before < 0.8 * limit:
                alerts.append(f"Heads-up: {cat} has used {spent_c / limit:.0%} of its budget.")
                trace.append("THINK: category passed 80% of budget")
        for a in alerts:
            trace.append(f"ACT: alert raised -> {a}")
        summary = f"Logged ₹{parsed['amount']:,.0f} for '{parsed['description']}' under **{cat}**."
        if needs_conf:
            summary = (f"I'm not sure about '{parsed['description']}' (best guess **{cat}**, {conf:.0%}). "
                       "Please confirm or correct the category.")
        return StepResult(True, summary, trace, tid, cat, conf, needs_conf, pred["alternatives"], alerts)

    # ------------------------------------------------------------ insights
    def insights(self) -> list[dict]:
        s = self.state()
        return planner.recommendations(self.today, s["income"], s["budgets"], s["spent"],
                                       s["projected"], s["prev"], s["subs"])

    def goal_plans(self) -> list[dict]:
        s = self.state()
        return [planner.plan_goal(g, self.today, s["income"], s["projected"], s["budgets"])
                for g in self.mem.goals()]

    def safe_daily_spend(self) -> float:
        s = self.state()
        import calendar
        days_left = max(calendar.monthrange(self.today.year, self.today.month)[1] - self.today.day, 1)
        var_budget = sum(v for c, v in s["budgets"].items() if c in DISCRETIONARY or c in ("Groceries", "Transport", "Other", "Health"))
        var_spent = sum(v for c, v in s["spent"].items() if c in DISCRETIONARY or c in ("Groceries", "Transport", "Other", "Health"))
        return max(var_budget - var_spent, 0) / days_left

    # ------------------------------------------------------------ chat
    def chat(self, q: str) -> str:
        """Rule-based intent recognition over the agent's knowledge."""
        low = q.lower()
        s = self.state()
        cat = self._find_category(low)
        if any(w in low for w in ("afford", "buy", "purchase", "should i")):
            amt = parse_amount(q)
            if amt:
                c = cat or self.clf.predict(re.sub(r"[\d,₹]", "", low))["category"]
                r = planner.affordability(amt, c, self.today, s["income"], s["spent"], s["projected"], s["budgets"])
                head = {"YES": "✅ Yes, you can afford it.", "CAUTION": "⚠️ Proceed with caution.", "NO": "❌ I'd advise against it."}[r["verdict"]]
                why = (" Because " + "; and ".join(r["reasons"]) + ".") if r["reasons"] else ""
                left = (f"₹{r['category_left']:,.0f} left in that budget" if r["category_left"] >= 0
                        else f"that budget is already ₹{-r['category_left']:,.0f} over")
                return f"{head} Treating this as **{c}**: {left} with {r['days_left']} days to go.{why}"
        if any(w in low for w in ("goal", "save for", "saving")):
            plans = self.goal_plans()
            if not plans:
                return "You haven't set a savings goal yet. Add one in the Goals tab."
            out = []
            for p in plans:
                line = (f"**{p['goal']}**: needs ₹{p['required_per_month']:,}/month for {p['months_left']} months; "
                        f"you can currently save about {'-' if p['capacity'] < 0 else ''}₹{abs(p['capacity']):,}/month.")
                if p["feasible"]:
                    line += " On track ✅"
                else:
                    cuts = ", ".join(f"{c['category']} −₹{c['cut']:,}" for c in p["cuts"])
                    line += f" Gap ₹{p['gap']:,}/month. Suggested cuts: {cuts}."
                out.append(line)
            return "\n\n".join(out)
        if any(w in low for w in ("subscription", "recurring")):
            if not s["subs"]:
                return "No recurring payments detected yet."
            return "Recurring payments I found:\n" + "\n".join(
                f"- {x['name']}: ₹{x['amount']:,.0f}/month (₹{x['yearly_cost']:,.0f}/yr)" for x in s["subs"])
        if any(w in low for w in ("unusual", "anomal", "suspicious", "strange")):
            return self._anomaly_report(s["df"])
        if any(w in low for w in ("daily", "per day", "safe to spend", "today")) and "spent" not in low:
            return f"You can safely spend about **₹{self.safe_daily_spend():,.0f} per day** on variable expenses for the rest of the month."
        if any(w in low for w in ("budget", "left", "remaining")):
            if cat:
                lim = s["budgets"].get(cat, 0); sp = s["spent"].get(cat, 0)
                return (f"{cat}: spent ₹{sp:,.0f} of ₹{lim:,.0f} — **₹{lim - sp:,.0f} left**." if lim >= sp
                        else f"{cat}: spent ₹{sp:,.0f} of ₹{lim:,.0f} — **₹{sp - lim:,.0f} over budget**.")
            tb, ts = sum(s["budgets"].values()), sum(s["spent"].values())
            return f"Overall: spent ₹{ts:,.0f} of ₹{tb:,.0f} budget — **₹{tb - ts:,.0f} left** this month."
        if any(w in low for w in ("spent", "spend", "how much", "total")):
            last = "last month" in low
            y, m = (analyzer.prev_month(self.today.year, self.today.month) if last else (self.today.year, self.today.month))
            by = analyzer.spent_by_category(s["df"], y, m)
            label = "last month" if last else "this month"
            if cat:
                return f"You spent **₹{by.get(cat, 0):,.0f}** on {cat} {label}."
            top = sorted(by.items(), key=lambda kv: -kv[1])[:3]
            return (f"Total spent {label}: **₹{sum(by.values()):,.0f}**. Top categories: " +
                    ", ".join(f"{c} (₹{v:,.0f})" for c, v in top) + ".")
        if any(w in low for w in ("advice", "tips", "recommend", "suggest", "insight", "summary", "report", "how am i")):
            recs = self.insights()[:4]
            return "\n".join(f"- {'🔴' if r['severity'] == 3 else '🟠' if r['severity'] == 2 else '🟢'} {r['message']} → {r['action']}" for r in recs) or "All good!"
        return ("I can help with: *how much did I spend on food*, *budget left*, *can I afford ₹5000 shoes*, "
                "*my goals*, *subscriptions*, *unusual spending*, *safe daily spend*, or *advice*.")

    def _find_category(self, low: str) -> str | None:
        aliases = {"food": "Food & Dining", "dining": "Food & Dining", "eating": "Food & Dining",
                   "grocer": "Groceries", "transport": "Transport", "travel": "Travel",
                   "shop": "Shopping", "bill": "Bills & Utilities", "utilit": "Bills & Utilities",
                   "entertain": "Entertainment", "movie": "Entertainment", "health": "Health",
                   "educat": "Education", "rent": "Rent"}
        for k, v in aliases.items():
            if k in low:
                return v
        for c in CATEGORIES:
            if c.lower() in low:
                return c
        return None

    def _anomaly_report(self, df) -> str:
        found = []
        for _, r in df.tail(60).iterrows():
            a = analyzer.detect_anomaly(df[df["date"] <= r["date"]], r["category"], r["amount"], exclude_id=int(r["id"]), description=r["description"])
            if a:
                found.append(f"- {r['date']:%d %b}: ₹{r['amount']:,.0f} on '{r['description']}' ({r['category']}) — {a['times_typical']}x typical")
        return "Unusual transactions:\n" + "\n".join(found) if found else "I don't see any unusual transactions recently."
