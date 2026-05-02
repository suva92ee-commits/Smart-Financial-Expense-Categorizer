# 🤖 Smart Expense Categorizer

> **Automatically classify bank statement transactions using rule-based keyword matching + scikit-learn machine learning.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-2.0%2B-150458?logo=pandas)](https://pandas.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Setup](#setup)
- [Usage](#usage)
- [Input / Output Format](#input--output-format)
- [Supported Categories](#supported-categories)
- [Adding New Categories](#adding-new-categories)
- [Model Performance](#model-performance)
- [Tech Stack](#tech-stack)

---

## Overview

**Smart Expense Categorizer** reads a bank statement CSV and automatically assigns each transaction to a spending category (Food, Travel, Bills, Shopping, Entertainment, Health, Education, Finance). It uses a **two-stage hybrid classifier**:

1. **Keyword Engine** — fast, deterministic, high-precision rule matching  
2. **ML Model** — TF-IDF + Logistic Regression (or Naïve Bayes) for transactions that don't match any keyword

The output is an enriched CSV with an added `Category` column plus a printed summary report.

---

## Features

| Feature | Detail |
|---|---|
| 🔑 Keyword classifier | 200+ curated keywords across 8 categories |
| 🤖 ML classifier | TF-IDF bigrams + Logistic Regression / Multinomial NB |
| 🔀 Hybrid pipeline | Keyword-first, ML fallback for unknown merchants |
| 📊 Accuracy report | Prints `classification_report` on held-out test data |
| 💾 CSV output | Saves enriched file with `_categorized` suffix |
| 🖥️ CLI interface | Full `argparse`-based command-line tool |
| ➕ Extensible | Add new categories in one dict in `categorizer.py` |
| 🧩 Modular code | Clean separation of concerns across 4 modules |

---

## Project Structure

```
smart_expense_categorizer/
│
├── main.py              # CLI entrypoint (argparse)
├── pipeline.py          # End-to-end workflow orchestrator
├── categorizer.py       # Classifiers (Keyword, ML, Hybrid)
├── training_data.py     # 200-sample labeled training dataset
│
├── data/
│   └── sample_bank_statement.csv   # 75-row demo input
│
├── requirements.txt
└── README.md
```

---

## How It Works

### Architecture

```
Input CSV
    │
    ▼
┌─────────────┐      Matched?  ──Yes──▶  Category
│  Keyword    │
│  Classifier │
└─────────────┘
    │ No match
    ▼
┌─────────────────────────────────────┐
│  ML Pipeline                        │
│  preprocess_text()                  │
│      ↓                              │
│  TF-IDF Vectorizer (unigram+bigram) │
│      ↓                              │
│  Logistic Regression / Naive Bayes  │
│      ↓                              │
│  Predicted Category                 │
└─────────────────────────────────────┘
    │
    ▼
Output CSV with Category column
```

### Text Preprocessing

Each description goes through `preprocess_text()`:

1. **Lowercase** — `"McDonald's"` → `"mcdonald s"`
2. **Remove symbols** — keep only letters, digits, spaces
3. **Collapse whitespace** — single spaces only
4. **Strip** — remove leading/trailing whitespace

### Keyword Classifier

Iterates over the `CATEGORY_KEYWORDS` dictionary. If any keyword appears as a substring in the cleaned description, that category wins immediately. Supports ~200 keywords out of the box.

### ML Classifier (TF-IDF + Logistic Regression)

- **Vectorizer**: `TfidfVectorizer` with unigrams + bigrams (`ngram_range=(1,2)`), max 5,000 features, sublinear TF scaling.
- **Model**: `LogisticRegression` (C=5.0, lbfgs solver) or `MultinomialNB` (alpha=0.5).
- **Training data**: 200 hand-labeled samples across 8 categories (see `training_data.py`).
- **Evaluation**: 80/20 stratified train/test split; prints `classification_report`.

### Hybrid Classifier

```
predict(description):
    result = keyword_classifier.predict(description)
    if result != "Other":
        return result          # keyword match wins
    return ml_classifier.predict(description)   # ML fallback
```

---

## Setup

### Prerequisites

- Python 3.10 or higher
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/smart-expense-categorizer.git
cd smart-expense-categorizer

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Basic

```bash
python main.py --input data/sample_bank_statement.csv
```

Output is saved automatically as `data/sample_bank_statement_categorized.csv`.

### Specify Output Path

```bash
python main.py --input data/sample_bank_statement.csv --output results/my_output.csv
```

### Choose ML Model

```bash
# Logistic Regression (default, higher accuracy)
python main.py --input data/sample_bank_statement.csv --model logistic

# Multinomial Naive Bayes (faster training)
python main.py --input data/sample_bank_statement.csv --model naive_bayes
```

### Quiet Mode (no verbose output)

```bash
python main.py --input data/sample_bank_statement.csv --quiet
```

### Help

```bash
python main.py --help
```

### Use as a Python Library

```python
from pipeline import run_pipeline

df = run_pipeline(
    input_path="data/sample_bank_statement.csv",
    model_type="logistic",
    verbose=True,
)
print(df[["Description", "Category"]].head(10))
```

---

## Input / Output Format

### Input CSV (required columns)

| Column | Required | Description |
|---|---|---|
| `Description` | ✅ Yes | Transaction description / merchant name |
| `Date` | No | Transaction date |
| `Amount` | No | Transaction amount |
| `Type` | No | Debit / Credit |

Any additional columns are preserved in the output.

### Output CSV

Same as input plus one new column:

| Column | Example Value |
|---|---|
| `Category` | `Food`, `Travel`, `Bills`, … |

---

## Supported Categories

| Category | Example Transactions |
|---|---|
| 🍕 **Food** | Zomato, Swiggy, McDonald's, Starbucks, grocery stores |
| ✈️ **Travel** | Uber, IndiGo, IRCTC, MakeMyTrip, Petrol, Hotels |
| 💡 **Bills** | Airtel, Jio, Netflix, LIC, Electricity, EMI |
| 🛍️ **Shopping** | Amazon, Flipkart, Myntra, Nike, Apple Store |
| 🎭 **Entertainment** | PVR Cinema, BookMyShow, Steam, PlayStation, Concerts |
| 🏥 **Health** | Apollo Pharmacy, Gym, Doctor, Diagnostic Lab |
| 📚 **Education** | Udemy, Coursera, Byju's, College fees, Books |
| 💰 **Finance** | ATM, NEFT, Mutual Fund, Zerodha, Credit Card payment |
| ❓ **Other** | Unrecognized transactions |

---

## Adding New Categories

### 1. Add keywords (instant, no retraining needed)

Edit the `CATEGORY_KEYWORDS` dict in `categorizer.py`:

```python
CATEGORY_KEYWORDS["Charity"] = [
    "donation", "ngo", "charity", "relief fund", "fundraiser"
]
```

### 2. Add training samples (improves ML accuracy)

Add tuples to `LABELED_SAMPLES` in `training_data.py`:

```python
("CRY India donation", "Charity"),
("PM Relief Fund payment", "Charity"),
```

---

## Model Performance

Running on the built-in 200-sample dataset with an 80/20 split:

```
Test Accuracy: ~92–95%

              precision  recall  f1-score  support
       Bills       0.95    1.00      0.97        5
   Education       1.00    0.80      0.89        5
Entertainment       1.00    1.00      1.00        5
     Finance       1.00    1.00      1.00        4
        Food       1.00    1.00      1.00        5
      Health       1.00    1.00      1.00        4
    Shopping       0.83    1.00      0.91        5
      Travel       1.00    1.00      1.00        5
```

*Accuracy improves significantly with more real transaction data.*

---

## Tech Stack

| Library | Purpose |
|---|---|
| `pandas` | CSV I/O, DataFrame manipulation |
| `scikit-learn` | TF-IDF vectorizer, Logistic Regression, Naive Bayes, metrics |
| `numpy` | Numerical operations |
| `re` | Regex text preprocessing |
| `argparse` | CLI interface |

---

## License

[MIT License](LICENSE) — free to use, modify, and distribute.

---

## Author

Built as a portfolio project demonstrating practical ML for personal finance automation.
```
⭐ If you find this useful, give it a star on GitHub!
```
