#!/bin/sh
# Starts the app with a fresh database pre-loaded with demo data.
rm -f demo.db
SPENDWISE_DB=demo.db python3 -c "from agent import SpendWiseAgent; from agent.demo_data import load_demo; a=SpendWiseAgent('demo.db'); print(load_demo(a),'demo transactions loaded')"
SPENDWISE_DB=demo.db streamlit run app.py
