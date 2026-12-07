# 💰 SpendWise Agent — Personal Finance Intelligence Agent

**Course:** BTAM531 – Artificial Intelligence | **Assessment:** CIA-3

SpendWise is a software-based **intelligent agent** that watches a person's spending and acts on it:
it understands plain-language expenses, categorises them with machine learning, spots unusual
transactions, forecasts month-end spending, plans savings goals, and answers questions such as
*"Can I afford ₹8,000 shoes?"*. It runs fully offline (no API keys).

## Why it is an agent (not just a script)
| Agent property | Where in the code |
|---|---|
| **Perceives** its environment | `agent/parser.py`, `agent/classifier.py` (text → amount, date, category + confidence) |
| **Reasons** with a model of the world | `agent/analyzer.py` (z-score/IQR anomalies, forecast, recurring-payment detection) |
| **Decides** to achieve goals (goal- & utility-based) | `agent/planner.py` (goal feasibility, spending cuts, affordability, ranked advice) |
| **Acts** autonomously | `agent/agent.py` (`step()` saves data, raises alerts, asks user when unsure) |
| **Remembers** | `agent/memory.py` (SQLite) |
| **Learns** from feedback | `SpendWiseAgent.teach()` → user corrections retrain the classifier |

## Quick start
```bash
git clone <your-repo-url> && cd spendwise-agent
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./run_demo.sh            # or:  streamlit run app.py   (then click "Load demo data")
python cli.py            # command-line version
python -m pytest -q tests   # 8 tests
```

## Things to try
- `zomatto biryani 480` → typo-tolerant classification (Food & Dining)
- `Amazon shoes 45000` → unusual-amount alert + budget alert
- `xyzqq 300` → low confidence: the agent asks, then *learns* your answer
- Chat: *"How much did I spend on food?"*, *"Can I afford 8000 for shoes?"*, *"How are my goals?"*, *"subscriptions"*, *"unusual spending"*

## Project structure
```
app.py            Streamlit UI          cli.py           Command-line UI
agent/            classifier, parser, analyzer, planner, memory, agent, demo_data
tests/            pytest suite          screenshots/     Application screenshots
docs/             architecture.png, CIA-3 project report
```

## Tech stack
Python 3.10+, scikit-learn (TF-IDF + Logistic Regression), pandas/NumPy, SQLite, Streamlit.
