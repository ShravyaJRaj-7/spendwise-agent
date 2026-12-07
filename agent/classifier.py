"""Perception module: turns free text such as 'swiggy 450 biryani' into a category.

A TF-IDF (character n-gram) + Logistic Regression pipeline is trained on a seed
dataset of merchants/keywords. Character n-grams make it robust to typos
('zomatto', 'starbuks'). User corrections are stored in memory and fed back into
training, so the agent *learns* from experience.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

SEED_DATA = {
    "Food & Dining": [
        "swiggy", "zomato", "dominos pizza", "mcdonalds", "kfc", "restaurant dinner",
        "starbucks coffee", "cafe coffee day", "biryani", "lunch office canteen",
        "burger king", "chai tea snacks", "bakery cake", "ice cream", "dinner with friends",
        "breakfast idli dosa", "haldirams", "pizza hut", "food delivery", "barbeque nation",
    ],
    "Groceries": [
        "bigbasket", "blinkit", "zepto", "dmart", "reliance fresh", "vegetables market",
        "milk curd", "grocery store", "fruits", "supermarket", "instamart", "atta rice dal",
        "more retail", "eggs bread", "kirana store", "spencers",
    ],
    "Transport": [
        "uber", "ola cab", "rapido", "metro recharge", "petrol pump", "diesel fuel",
        "auto rickshaw", "bus pass", "namma metro", "bmtc bus", "parking fee", "fastag toll",
        "bike service", "car wash", "indian oil petrol",
    ],
    "Shopping": [
        "amazon", "flipkart", "myntra", "ajio", "shoes", "clothes shirt", "nykaa",
        "decathlon", "ikea furniture", "electronics mobile", "headphones", "meesho",
        "lifestyle store", "jeans tshirt", "watch", "backpack bag", "croma",
    ],
    "Bills & Utilities": [
        "electricity bill bescom", "water bill", "jio recharge", "airtel broadband",
        "mobile postpaid bill", "gas cylinder", "wifi internet bill", "dth recharge tata play",
        "vi recharge", "bsnl", "maintenance charges", "lpg refill", "insurance premium",
    ],
    "Entertainment": [
        "netflix", "spotify", "amazon prime", "hotstar", "bookmyshow movie", "pvr cinemas",
        "inox", "youtube premium", "gaming steam", "playstation", "concert tickets",
        "sonyliv", "zee5", "bowling arcade",
    ],
    "Health": [
        "apollo pharmacy", "medplus", "doctor consultation", "hospital", "medicines",
        "pharmeasy", "1mg", "diagnostic lab test", "dentist", "gym membership",
        "cult fit", "eye checkup glasses", "physiotherapy",
    ],
    "Education": [
        "udemy course", "coursera", "tuition fee", "college fee", "books stationery",
        "exam fee", "byjus", "unacademy", "library fee", "certification fee",
        "notebooks pens", "skillshare",
    ],
    "Rent": [
        "house rent", "monthly rent", "pg rent", "rent payment landlord", "apartment rent",
        "room rent", "flat rent",
    ],
    "Travel": [
        "irctc train ticket", "makemytrip", "goibibo", "indigo flight", "air india",
        "hotel booking", "oyo rooms", "airbnb", "vacation trip", "redbus ticket",
        "holiday resort", "cleartrip", "airport cab",
    ],
    "Other": [
        "gift", "donation charity", "atm withdrawal", "miscellaneous", "bank charges",
        "haircut salon", "laundry", "courier", "repair plumber", "temple offering",
        "stamp duty", "lent to friend",
    ],
}


class ExpenseClassifier:
    def __init__(self) -> None:
        self.model = None
        self.n_samples = 0

    @staticmethod
    def _clean(text: str) -> str:
        return " ".join(text.lower().split())

    def train(self, extra: list[tuple[str, str]] | None = None) -> None:
        """Train on seed data plus user-confirmed examples (weighted x3)."""
        texts, labels = [], []
        for cat, items in SEED_DATA.items():
            for t in items:
                texts.append(self._clean(t))
                labels.append(cat)
        for t, c in extra or []:
            for _ in range(3):  # user feedback is more trustworthy than seed data
                texts.append(self._clean(t))
                labels.append(c)
        self.model = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True),
            LogisticRegression(C=20, max_iter=2000),
        )
        self.model.fit(texts, labels)
        self.n_samples = len(texts)

    def predict(self, text: str, top_k: int = 3) -> dict:
        """Return best category, confidence and top-k alternatives."""
        if self.model is None:
            self.train()
        proba = self.model.predict_proba([self._clean(text)])[0]
        classes = self.model.classes_
        order = np.argsort(proba)[::-1][:top_k]
        top = [(str(classes[i]), float(proba[i])) for i in order]
        return {"category": top[0][0], "confidence": top[0][1], "alternatives": top}
