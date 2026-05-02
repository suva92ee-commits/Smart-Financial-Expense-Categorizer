#!/usr/bin/env python3
"""
main.py
=======
Command-line interface for the Smart Expense Categorizer.

Usage
-----
Basic (auto-derive output filename):
    python main.py --input data/sample_bank_statement.csv

Specify output file:
    python main.py --input data/sample_bank_statement.csv --output results/output.csv

Choose ML model:
    python main.py --input data/sample_bank_statement.csv --model naive_bayes

Quiet mode (no verbose output):
    python main.py --input data/sample_bank_statement.csv --quiet

Show help:
    python main.py --help
"""

import argparse
import sys
from pipeline import run_pipeline


# ---------------------------------------------------------------------------
# Argument Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="expense-categorizer",
        description=(
            "Smart Expense Categorizer — Automatically classify bank statement "
            "transactions using keyword rules + a machine learning model."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python main.py --input data/sample_bank_statement.csv
              python main.py --input statement.csv --output categorized.csv --model naive_bayes
              python main.py --input statement.csv --quiet
        """),
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        metavar="FILE",
        help="Path to the input bank statement CSV file.",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        metavar="FILE",
        help="Path to save the categorized CSV (default: <input>_categorized.csv).",
    )
    parser.add_argument(
        "--model", "-m",
        choices=["logistic", "naive_bayes"],
        default="logistic",
        help="ML model to use for classification (default: logistic).",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress verbose output (only errors are printed).",
    )
    return parser


import textwrap


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = build_parser()
    args = parser.parse_args()

    try:
        run_pipeline(
            input_path=args.input,
            output_path=args.output,
            model_type=args.model,
            verbose=not args.quiet,
        )
    except FileNotFoundError as e:
        print(f"\n❌  Error: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"\n❌  Validation Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n❌  Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
