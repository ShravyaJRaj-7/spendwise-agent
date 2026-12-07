"""SpendWise Agent - Streamlit web interface.  Run:  streamlit run app.py"""
import os
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from agent import SpendWiseAgent, analyzer
from agent.config import CATEGORIES
from agent.demo_data import load_demo

st.set_page_config(page_title="SpendWise Agent", page_icon="💰", layout="wide")

TODAY = date.fromisoformat(os.environ["SPENDWISE_TODAY"]) if os.environ.get("SPENDWISE_TODAY") else date.today()
DB = os.environ.get("SPENDWISE_DB", "spendwise.db")


@st.cache_resource
def get_agent():
    return SpendWiseAgent(DB, TODAY)


bot = get_agent()
if "chat" not in st.session_state:
    st.session_state.chat = [("assistant", "Hi! I'm SpendWise. Ask me about your spending, budgets, goals, or whether you can afford something.")]
if "last" not in st.session_state:
    st.session_state.last = None

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("💰 SpendWise")
    st.caption("An intelligent agent that watches your money, so you don't have to.")
    st.write(f"**Today:** {TODAY:%d %b %Y}")
    income = st.number_input("Monthly income (₹)", 0, 10_000_000, int(bot.mem.get_setting("income")), 1000)
    if income != bot.mem.get_setting("income"):
        bot.mem.set_setting("income", income)
    if st.button("Load demo data", use_container_width=True):
        st.success(f"Loaded {load_demo(bot)} demo transactions"); st.rerun()
    if st.button("Reset all data", use_container_width=True):
        bot.mem.reset(); bot.retrain(); st.rerun()
    st.divider()
    st.caption(f"Classifier trained on {bot.clf.n_samples} examples "
               f"({len(bot.mem.feedback())} from your corrections).")

state = bot.state()
tabs = st.tabs(["📊 Dashboard", "➕ Add Expense", "💬 Ask the Agent", "🎯 Goals", "🧠 Insights", "⚙️ Budgets"])

# ---------------------------------------------------------------- dashboard
with tabs[0]:
    if state["df"].empty:
        st.info("No data yet. Click **Load demo data** in the sidebar or add an expense.")
    else:
        spent_total = sum(state["spent"].values())
        proj_total = sum(state["projected"].values())
        budget_total = sum(state["budgets"].values())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Spent this month", f"₹{spent_total:,.0f}", f"of ₹{budget_total:,.0f} budget", delta_color="off")
        c2.metric("Projected month-end", f"₹{proj_total:,.0f}",
                  f"{'over' if proj_total > income else 'under'} income by ₹{abs(income - proj_total):,.0f}",
                  delta_color="inverse" if proj_total > income else "normal")
        c3.metric("Projected savings", f"{'-' if income < proj_total else ''}₹{abs(income - proj_total):,.0f}", f"{(income - proj_total) / income:.0%} of income" if income else "")
        c4.metric("Safe to spend / day", f"₹{bot.safe_daily_spend():,.0f}", "variable expenses", delta_color="off")

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Budget vs spent vs projected")
            rows = [{"Category": c, "Budget": state["budgets"].get(c, 0), "Spent": state["spent"].get(c, 0),
                     "Projected": state["projected"].get(c, 0)} for c in CATEGORIES]
            st.bar_chart(pd.DataFrame(rows).set_index("Category"), height=340, stack=False)
        with right:
            st.subheader("Daily spending (this month)")
            ds = analyzer.daily_series(state["df"], TODAY.year, TODAY.month)
            st.line_chart(ds, height=340)
        st.subheader("Category status")
        for c in CATEGORIES:
            lim, sp = state["budgets"].get(c, 0), state["spent"].get(c, 0)
            if lim:
                st.progress(min(sp / lim, 1.0), text=f"{c}: ₹{sp:,.0f} / ₹{lim:,.0f} ({sp / lim:.0%})" + ("  ⚠️ OVER" if sp > lim else ""))
        st.subheader("Recent transactions")
        recent = state["df"].tail(12).sort_values("date", ascending=False)[["date", "description", "category", "amount", "confidence"]].copy()
        recent["date"] = recent["date"].dt.strftime("%d %b")
        recent["confidence"] = (recent["confidence"] * 100).round().astype(int).astype(str) + "%"
        st.dataframe(recent, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- add expense
with tabs[1]:
    st.subheader("Tell the agent what you spent")
    st.caption("Plain language works: *swiggy 450 dinner*, *paid 1,200 to uber yesterday*, *zomatto biryani 480*")
    with st.form("add", clear_on_submit=True):
        text = st.text_input("Expense", placeholder="e.g. starbucks 320")
        go = st.form_submit_button("Process with agent")
    if go and text:
        st.session_state.last = bot.step(text)
        st.rerun()
    r = st.session_state.last
    if r:
        (st.success if r.ok and not r.needs_confirmation else st.warning if r.ok else st.error)(r.summary)
        for a in r.alerts:
            st.warning(a, icon="🚨")
        if r.needs_confirmation:
            opts = [c for c, _ in r.alternatives] + [c for c in CATEGORIES if c not in [x for x, _ in r.alternatives]]
            pick = st.selectbox("Correct category", opts, key="pick")
            if st.button("Confirm & teach the agent"):
                st.info(bot.teach(r.txn_id, pick)); st.session_state.last = None
        elif r.ok and st.button("✔ Category is right (reinforce)"):
            bot.mem.confirm(r.txn_id); bot.retrain(); st.session_state.last = None; st.rerun()
        elif r.ok:
            with st.expander("Wrong category? Correct it"):
                fix = st.selectbox("Move to", CATEGORIES, key="fix")
                if st.button("Teach the agent"):
                    st.info(bot.teach(r.txn_id, fix))
        with st.expander("🔍 Agent reasoning trace (Perceive → Think → Act)", expanded=True):
            for line in r.trace:
                st.code(line, language=None)

# ---------------------------------------------------------------- chat
with tabs[2]:
    st.subheader("Ask the agent")
    for role, msg in st.session_state.chat:
        with st.chat_message(role):
            st.markdown(msg)
    q = st.chat_input("e.g. Can I afford ₹5000 for shoes? / How much did I spend on food?")
    if q:
        st.session_state.chat += [("user", q), ("assistant", bot.chat(q))]
        st.rerun()

# ---------------------------------------------------------------- goals
with tabs[3]:
    st.subheader("Savings goals")
    with st.form("goal", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        name = c1.text_input("Goal name", placeholder="Laptop")
        target = c2.number_input("Target (₹)", 1000, 10_000_000, 100000, 1000)
        deadline = c3.date_input("Deadline", TODAY + timedelta(days=180))
        if st.form_submit_button("Add goal") and name:
            bot.mem.add_goal(name, target, deadline); st.rerun()
    for p in bot.goal_plans():
        with st.container(border=True):
            st.markdown(f"### 🎯 {p['goal']}")
            a, b, c = st.columns(3)
            a.metric("Needed / month", f"₹{p['required_per_month']:,}", f"{p['months_left']} months left", delta_color="off")
            b.metric("You can save / month", f"{'-' if p['capacity'] < 0 else ''}₹{abs(p['capacity']):,}")
            c.metric("Status", "On track ✅" if p["feasible"] else f"Gap ₹{p['gap']:,}/mo")
            if not p["feasible"]:
                st.markdown("**Agent's plan to close the gap:**")
                for cut in p["cuts"]:
                    st.write(f"- Reduce **{cut['category']}** by ₹{cut['cut']:,} → ₹{cut['new_limit']:,} this month")
                if not p.get("feasible_with_cuts", True):
                    st.error(f"Even with these cuts, ₹{p['unresolved']:,}/month is unresolved — consider extending the deadline.")

# ---------------------------------------------------------------- insights
with tabs[4]:
    st.subheader("Agent recommendations (ranked by urgency)")
    recs = bot.insights()
    if not recs:
        st.success("Nothing needs your attention. 🎉")
    for r in recs:
        icon = {3: "🔴", 2: "🟠", 1: "🟢"}[r["severity"]]
        st.markdown(f"{icon} **{r['message']}**  \n&nbsp;&nbsp;&nbsp;&nbsp;→ {r['action']}")
    st.subheader("Recurring payments detected")
    if state["subs"]:
        st.dataframe(pd.DataFrame(state["subs"]).rename(columns=str.title), hide_index=True, use_container_width=True)
    else:
        st.caption("None yet (needs the same payment in 3+ months).")

# ---------------------------------------------------------------- budgets
with tabs[5]:
    st.subheader("Monthly budgets")
    cols = st.columns(3)
    for i, c in enumerate(CATEGORIES):
        new = cols[i % 3].number_input(c, 0, 1_000_000, int(state["budgets"].get(c, 0)), 500, key=f"b_{c}")
        if new != state["budgets"].get(c):
            bot.mem.set_budget(c, new)
