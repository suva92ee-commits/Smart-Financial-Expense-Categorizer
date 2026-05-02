"""
categorizer.py
==============
Core engine for the Smart Expense Categorizer.

Contains:
- Text preprocessing utilities
- Keyword-based classification engine
- ML model (Logistic Regression / Naive Bayes) training and prediction
- Category registry for easy extensibility
"""

import re
import warnings
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Category Registry
# ---------------------------------------------------------------------------

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "Food": [
        "restaurant", "cafe", "coffee", "pizza", "burger", "sushi", "mcdonalds",
        "subway", "kfc", "dominos", "starbucks", "zomato", "swiggy", "ubereats",
        "doordash", "grubhub", "diner", "bakery", "grocery", "supermarket",
        "whole foods", "trader joe", "food", "meal", "lunch", "dinner", "breakfast",
        "bistro", "grill", "taco", "kebab", "noodle", "buffet", "eatery",
    ],
    "Travel": [
        "uber", "lyft", "ola", "rapido", "taxi", "cab", "airport", "airline",
        "flight", "indigo", "spicejet", "air india", "makemytrip", "irctc",
        "train", "bus", "metro", "fuel", "petrol", "diesel", "gas station",
        "parking", "toll", "hotel", "airbnb", "booking.com", "oyo", "hostel",
        "car rental", "expedia", "kayak", "goibibo",
    ],
    "Bills": [
        "electricity", "water", "gas", "internet", "wifi", "broadband",
        "mobile", "phone", "recharge", "airtel", "jio", "vodafone", "bsnl",
        "insurance", "emi", "loan", "mortgage", "rent", "lease", "maintenance",
        "property tax", "subscription", "netflix", "amazon prime", "hotstar",
        "spotify", "adobe", "microsoft", "utility", "bill payment", "postpaid", "disney", "tata sky", "dth",
    ],
    "Shopping": [
        "amazon", "flipkart", "myntra", "ajio", "ajio", "meesho", "snapdeal", "nykaa",
        "walmart", "target", "costco", "ebay", "etsy", "h&m", "zara", "gap",
        "nike", "adidas", "puma", "clothing", "shoes", "apparel", "fashion",
        "electronics", "gadget", "apple", "samsung", "bestbuy", "croma",
        "reliance digital", "purchase", "order", "delivery",
    ],
    "Entertainment": [
        "cinema", "movie", "theatre", "pvr", "inox", "multiplex", "concert",
        "event", "ticket", "bookmyshow", "spotify", "apple music", "youtube",
        "twitch", "gaming", "steam", "playstation", "xbox", "netflix",
        "amazon prime", "hotstar", "disney", "hulu", "amusement", "park",
        "zoo", "museum", "bowling", "arcade", "escape room",
    ],
    "Health": [
        "pharmacy", "medicine", "hospital", "clinic", "doctor", "dentist",
        "medical", "health", "gym", "fitness", "yoga", "cult.fit", "cult fit", "apollo", "medplus",
        "1mg", "netmeds", "practo", "lab", "diagnostic", "test", "scan",
        "physiotherapy", "optician", "spectacles", "contact lens",
    ],
    "Education": [
        "school", "college", "university", "course", "udemy", "coursera",
        "edx", "skillshare", "book", "stationery", "tuition", "tutorial",
        "library", "exam", "fee", "workshop", "seminar", "training",
        "certification", "byju", "unacademy",
    ],
    "Finance": [
        "atm", "bank", "transfer", "neft", "rtgs", "imps", "upi", "payment",
        "deposit", "withdrawal", "investment", "mutual fund", "stock", "zerodha",
        "groww", "upstox", "dividend", "interest", "credit card", "emi",
        "tax", "gst", "refund", "cashback",
    ],
}


# ---------------------------------------------------------------------------
# Text Preprocessing
# ---------------------------------------------------------------------------

def preprocess_text(text: str) -> str:
    """
    Clean and normalize a transaction description string.

    Steps:
        1. Lowercase
        2. Remove special characters (keep letters, digits, spaces)
        3. Collapse multiple whitespace
        4. Strip leading/trailing whitespace

    Args:
        text: Raw transaction description.

    Returns:
        Cleaned description string.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Keyword-Based Classifier
# ---------------------------------------------------------------------------

class KeywordClassifier:
    """
    Rule-based classifier that matches preprocessed descriptions against
    a keyword registry.

    Attributes:
        category_keywords: Dict mapping category names to keyword lists.
    """

    def __init__(self, category_keywords: dict[str, list[str]] = None):
        self.category_keywords = category_keywords or CATEGORY_KEYWORDS

    def predict(self, description: str) -> str:
        """
        Predict the category of a single transaction description.

        Args:
            description: Raw or preprocessed transaction description.

        Returns:
            Category name string, or 'Other' if no match found.
        """
        clean = preprocess_text(description)
        for category, keywords in self.category_keywords.items():
            for kw in keywords:
                if kw in clean:
                    return category
        return "Other"

    def predict_batch(self, descriptions: pd.Series) -> pd.Series:
        """
        Predict categories for a pandas Series of descriptions.

        Args:
            descriptions: Series of raw transaction descriptions.

        Returns:
            Series of predicted category strings.
        """
        return descriptions.apply(self.predict)


# ---------------------------------------------------------------------------
# ML Model Classifier
# ---------------------------------------------------------------------------

class MLClassifier:
    """
    Machine learning classifier using a TF-IDF + Logistic Regression pipeline.

    Attributes:
        model_type: 'logistic' or 'naive_bayes'.
        pipeline: Fitted sklearn Pipeline (set after training).
        label_encoder: LabelEncoder for category labels.
        is_trained: Whether the model has been trained.
    """

    def __init__(self, model_type: str = "logistic"):
        """
        Initialize the ML classifier.

        Args:
            model_type: 'logistic' for Logistic Regression (default),
                        'naive_bayes' for Multinomial Naive Bayes.
        """
        self.model_type = model_type
        self.pipeline = None
        self.label_encoder = LabelEncoder()
        self.is_trained = False

    def _build_pipeline(self) -> Pipeline:
        """Construct the sklearn Pipeline based on model_type."""
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,
        )
        if self.model_type == "naive_bayes":
            estimator = MultinomialNB(alpha=0.5)
        else:
            estimator = LogisticRegression(
                max_iter=1000,
                C=5.0,
                solver="lbfgs",
            )
        return Pipeline([("tfidf", vectorizer), ("clf", estimator)])

    def train(
        self,
        descriptions: list[str],
        labels: list[str],
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> dict:
        """
        Train the ML pipeline on labeled transaction data.

        Args:
            descriptions: List of raw transaction descriptions.
            labels:       List of corresponding category labels.
            test_size:    Fraction of data to use for evaluation.
            random_state: Random seed for reproducibility.

        Returns:
            Dictionary containing 'accuracy' and 'report' keys.
        """
        cleaned = [preprocess_text(d) for d in descriptions]
        encoded_labels = self.label_encoder.fit_transform(labels)

        X_train, X_test, y_train, y_test = train_test_split(
            cleaned, encoded_labels,
            test_size=test_size,
            random_state=random_state,
            stratify=encoded_labels,
        )

        self.pipeline = self._build_pipeline()
        self.pipeline.fit(X_train, y_train)
        self.is_trained = True

        y_pred = self.pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(
            y_test, y_pred,
            target_names=self.label_encoder.classes_,
            zero_division=0,
        )
        return {"accuracy": acc, "report": report}

    def predict(self, description: str) -> str:
        """
        Predict the category of a single description.

        Args:
            description: Raw transaction description.

        Returns:
            Predicted category string.

        Raises:
            RuntimeError: If model has not been trained yet.
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained yet. Call train() first.")
        clean = preprocess_text(description)
        encoded = self.pipeline.predict([clean])[0]
        return self.label_encoder.inverse_transform([encoded])[0]

    def predict_batch(self, descriptions: pd.Series) -> pd.Series:
        """
        Predict categories for a pandas Series of descriptions.

        Args:
            descriptions: Series of raw transaction descriptions.

        Returns:
            Series of predicted category strings.
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained yet. Call train() first.")
        cleaned = descriptions.apply(preprocess_text).tolist()
        encoded = self.pipeline.predict(cleaned)
        return pd.Series(
            self.label_encoder.inverse_transform(encoded),
            index=descriptions.index,
        )


# ---------------------------------------------------------------------------
# Hybrid Classifier (Keyword + ML)
# ---------------------------------------------------------------------------

class HybridClassifier:
    """
    Combines keyword-based and ML-based classifiers.

    Strategy:
        - If the keyword classifier finds a match → use it (high precision).
        - Otherwise → fall back to the ML classifier.

    Attributes:
        keyword_clf: KeywordClassifier instance.
        ml_clf: MLClassifier instance.
    """

    def __init__(self, model_type: str = "logistic"):
        self.keyword_clf = KeywordClassifier()
        self.ml_clf = MLClassifier(model_type=model_type)

    def train(self, descriptions: list[str], labels: list[str], **kwargs) -> dict:
        """Train the ML component of the hybrid classifier."""
        return self.ml_clf.train(descriptions, labels, **kwargs)

    def predict(self, description: str) -> str:
        """Predict using keyword rules first, then ML fallback."""
        kw_result = self.keyword_clf.predict(description)
        if kw_result != "Other":
            return kw_result
        if self.ml_clf.is_trained:
            return self.ml_clf.predict(description)
        return "Other"

    def predict_batch(self, descriptions: pd.Series) -> pd.Series:
        """Batch predict for a Series of descriptions."""
        kw_results = self.keyword_clf.predict_batch(descriptions)
        if not self.ml_clf.is_trained:
            return kw_results

        # Only run ML on rows where keyword returned 'Other'
        mask = kw_results == "Other"
        if mask.any():
            ml_results = self.ml_clf.predict_batch(descriptions[mask])
            kw_results[mask] = ml_results

        return kw_results
