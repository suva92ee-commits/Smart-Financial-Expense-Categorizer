"""
pipeline.py
===========
Orchestrates the end-to-end expense categorization workflow:

1. Load and validate input CSV
2. Train the hybrid classifier on labeled sample data
3. Predict categories for every transaction
4. Save the enriched CSV to disk
5. Print a summary report
"""

import sys
import textwrap
import pandas as pd
from pathlib import Path

from categorizer import HybridClassifier
from training_data import get_training_dataframe


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS = {"Description"}
DEFAULT_OUTPUT_SUFFIX = "_categorized"


# ---------------------------------------------------------------------------
# I/O Helpers
# ---------------------------------------------------------------------------

def load_csv(filepath: str) -> pd.DataFrame:
    """
    Load a CSV bank statement into a DataFrame.

    Validates that the file exists and contains the required 'Description' column.

    Args:
        filepath: Path to the input CSV file.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required columns are missing.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a .csv file, got: {path.suffix}")

    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV is missing required column(s): {missing}. "
            f"Found columns: {list(df.columns)}"
        )
    return df


def save_csv(df: pd.DataFrame, input_path: str, output_path: str | None = None) -> str:
    """
    Save an enriched DataFrame to a CSV file.

    Args:
        df:          DataFrame to save.
        input_path:  Original input file path (used to derive default output name).
        output_path: Explicit output path; if None, auto-derived from input_path.

    Returns:
        The resolved output file path string.
    """
    if output_path:
        out = Path(output_path)
    else:
        p = Path(input_path)
        out = p.parent / f"{p.stem}{DEFAULT_OUTPUT_SUFFIX}{p.suffix}"

    df.to_csv(out, index=False)
    return str(out)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_classifier(model_type: str = "logistic", verbose: bool = True) -> HybridClassifier:
    """
    Train a HybridClassifier on the built-in labeled sample dataset.

    Args:
        model_type: 'logistic' or 'naive_bayes'.
        verbose:    If True, print accuracy and classification report.

    Returns:
        Trained HybridClassifier instance.
    """
    train_df = get_training_dataframe()
    clf = HybridClassifier(model_type=model_type)
    metrics = clf.train(
        descriptions=train_df["Description"].tolist(),
        labels=train_df["Category"].tolist(),
    )

    if verbose:
        _print_section("Model Training Complete")
        print(f"  ML Model type  : {model_type.title()} Regression"
              if model_type == "logistic" else f"  ML Model type  : Multinomial Naive Bayes")
        print(f"  Training samples: {len(train_df)}")
        print(f"  Test accuracy   : {metrics['accuracy']:.2%}\n")
        print("Classification Report (on held-out test set):")
        print(metrics["report"])

    return clf


# ---------------------------------------------------------------------------
# Prediction Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    input_path: str,
    output_path: str | None = None,
    model_type: str = "logistic",
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Full end-to-end pipeline: load → train → predict → save.

    Args:
        input_path:  Path to the input bank statement CSV.
        output_path: Optional explicit output CSV path.
        model_type:  ML model type ('logistic' or 'naive_bayes').
        verbose:     If True, print progress and summary.

    Returns:
        Enriched DataFrame with 'Category' column added.
    """
    if verbose:
        _print_header()
        _print_section("Step 1 — Loading CSV")
        print(f"  File : {input_path}")

    df = load_csv(input_path)

    if verbose:
        print(f"  Rows : {len(df)}")
        print(f"  Cols : {list(df.columns)}\n")
        _print_section("Step 2 — Training Classifier")

    clf = train_classifier(model_type=model_type, verbose=verbose)

    if verbose:
        _print_section("Step 3 — Predicting Categories")

    df["Category"] = clf.predict_batch(df["Description"])

    out_path = save_csv(df, input_path, output_path)

    if verbose:
        _print_section("Step 4 — Results")
        print(df[["Description", "Amount", "Category"]].to_string(index=False)
              if "Amount" in df.columns
              else df[["Description", "Category"]].to_string(index=False))

        _print_section("Category Summary")
        summary = (
            df.groupby("Category")["Amount"]
            .agg(["count", "sum"])
            .rename(columns={"count": "Transactions", "sum": "Total Amount"})
            .sort_values("Total Amount", ascending=False)
            if "Amount" in df.columns
            else df["Category"].value_counts().rename_axis("Category").reset_index(name="Transactions")
        )
        print(summary.to_string())
        print(f"\n✅  Saved enriched CSV → {out_path}\n")

    return df


# ---------------------------------------------------------------------------
# Pretty Print Helpers
# ---------------------------------------------------------------------------

def _print_header():
    print("\n" + "═" * 60)
    print("   🤖  Smart Expense Categorizer  |  AI-Powered")
    print("═" * 60 + "\n")


def _print_section(title: str):
    print(f"\n{'─' * 50}")
    print(f"  {title}")
    print(f"{'─' * 50}")
