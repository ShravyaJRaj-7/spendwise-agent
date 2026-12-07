import os, sys, tempfile
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from agent import SpendWiseAgent
from agent.demo_data import load_demo
from agent.parser import parse_expense

TODAY = date(2026, 12, 7)


def make():
    return SpendWiseAgent(os.path.join(tempfile.mkdtemp(), "t.db"), TODAY)


def test_parser():
    p = parse_expense("Spent Rs. 1,250 on swiggy yesterday", TODAY)
    assert p["amount"] == 1250 and p["date"] == date(2026, 12, 6) and "swiggy" in p["description"].lower()
    assert parse_expense("nothing here", TODAY) is None


def test_classifier_known_and_typo():
    a = make()
    assert a.clf.predict("zomato")["category"] == "Food & Dining"
    assert a.clf.predict("zomatto biryani")["category"] == "Food & Dining"
    assert a.clf.predict("bescom electricity")["category"] == "Bills & Utilities"
    assert a.clf.predict("uber ride")["category"] == "Transport"


def test_low_confidence_asks_user():
    a = make()
    r = a.step("xyzqq 300")
    assert r.ok and r.needs_confirmation


def test_learning_from_feedback():
    a = make()
    r = a.step("xyzqq 300")
    a.teach(r.txn_id, "Health")
    assert a.clf.predict("xyzqq")["category"] == "Health"


def test_anomaly_and_alerts():
    a = make(); load_demo(a)
    r = a.step("Amazon shoes 45000")
    assert any("Unusual" in x for x in r.alerts)
    assert any("budget" in x.lower() for x in r.alerts)


def test_duplicate_detection():
    a = make(); a.step("swiggy 300 dinner")
    assert any("duplicate" in x.lower() for x in a.step("swiggy 300 dinner").alerts)


def test_subscriptions_and_projection():
    a = make(); load_demo(a)
    names = [s["name"] for s in a.state()["subs"]]
    assert "Netflix" in names and "House Rent" not in names
    assert sum(a.state()["projected"].values()) > sum(a.state()["spent"].values())


def test_goal_plan_and_chat():
    a = make(); load_demo(a)
    a.mem.add_goal("Laptop", 90000, date(2027, 3, 31))
    p = a.goal_plans()[0]
    assert p["months_left"] == 3 and p["required_per_month"] == 30000
    assert "Laptop" in a.chat("how are my goals")
    assert "afford" in a.chat("can I afford 50000 for shoes").lower() or "advise" in a.chat("can I afford 50000 for shoes").lower()
    assert "spent" in a.chat("how much did I spend on food this month").lower()
