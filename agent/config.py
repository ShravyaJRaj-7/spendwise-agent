"""Static configuration: categories, default budgets and thresholds."""

CATEGORIES = [
    "Food & Dining", "Groceries", "Transport", "Shopping", "Bills & Utilities",
    "Entertainment", "Health", "Education", "Rent", "Travel", "Other",
]

# Categories where the user has real freedom to cut spending.
DISCRETIONARY = {"Food & Dining", "Shopping", "Entertainment", "Travel"}

# Categories that repeat at (roughly) fixed amounts every month.
FIXED = {"Rent", "Bills & Utilities", "Education"}

DEFAULT_BUDGETS = {
    "Food & Dining": 5000, "Groceries": 6000, "Transport": 3000,
    "Shopping": 4000, "Bills & Utilities": 4500, "Entertainment": 2000,
    "Health": 2000, "Education": 3000, "Rent": 15000, "Travel": 3000,
    "Other": 1500,
}

DEFAULT_INCOME = 70000

# Confidence below which the agent refuses to guess and asks the user.
CONFIDENCE_THRESHOLD = 0.45

# Anomaly detection sensitivity (z-score) and minimum history required.
ZSCORE_LIMIT = 2.5
MIN_HISTORY = 5
