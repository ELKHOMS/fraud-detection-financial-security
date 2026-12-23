"""Command line: python -m fraudguard <command>"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .config import DB_URL, MODEL_PATH, RAW_PATH, REPORTS_DIR, SAMPLE_PATH
from .data import DataValidationError, download_dataset, load_transactions, make_demo_sample


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fraudguard", description="Fraud detection and risk scoring")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("download", help="Download the full public dataset (about 150 MB)")
    s = sub.add_parser("make-sample", help="Build the demo sample from the full dataset")
    s.add_argument("--n-genuine", type=int, default=10_000)

    t = sub.add_parser("train", help="Train, compare and save the model")
    t.add_argument("--data", type=Path, default=None, help="CSV/Excel with a Class column (default: full data if present, else sample)")
    t.add_argument("--out", type=Path, default=MODEL_PATH)
    t.add_argument("--review-cost", type=float, default=5.0)
    t.add_argument("--fast", action="store_true", help="Smaller models (for CI)")
    t.add_argument("--models", nargs="*", default=None)

    sc = sub.add_parser("score", help="Score a CSV/Excel file")
    sc.add_argument("input", type=Path)
    sc.add_argument("--output", type=Path, required=True, help=".csv or .xlsx")
    sc.add_argument("--store", action="store_true", help="Save results and alerts in the database")

    args = p.parse_args(argv)
    try:
        if args.cmd == "download":
            print(f"Saved {download_dataset(RAW_PATH)}")
        elif args.cmd == "make-sample":
            full = load_transactions(RAW_PATH, require_label=True)
            sample = make_demo_sample(full.drop(columns=["tx_id"]), n_genuine=args.n_genuine)
            SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
            sample.to_csv(SAMPLE_PATH, index=False)
            print(f"Wrote {SAMPLE_PATH} ({len(sample):,} rows, {int(sample['Class'].sum())} fraud)")
        elif args.cmd == "train":
            from .training import train

            data = args.data or (RAW_PATH if RAW_PATH.exists() else SAMPLE_PATH)
            print(f"Training on {data}")
            bundle = train(data, args.out, REPORTS_DIR, models=args.models, review_cost=args.review_cost, fast=args.fast)
            print(json.dumps({k: v for k, v in bundle["metrics"]["test"].items()}, indent=2))
        elif args.cmd == "score":
            from .reports import report_sheets, to_excel_bytes
            from .scoring import score_transactions
            from .training import load_bundle

            bundle = load_bundle(MODEL_PATH)
            scored = score_transactions(bundle, pd.read_csv(args.input) if args.input.suffix == ".csv" else pd.read_excel(args.input))
            if args.output.suffix == ".xlsx":
                args.output.write_bytes(to_excel_bytes(report_sheets(scored, bundle["metrics"])))
            else:
                scored.to_csv(args.output, index=False)
            if args.store:
                from .db import make_session_factory, save_scored

                with make_session_factory(DB_URL)() as s:
                    save_scored(s, scored, args.input.name, bundle["model_name"], bundle["threshold"])
            print(f"Scored {len(scored):,} rows, {int(scored['is_alert'].sum())} alerts -> {args.output}")
    except (DataValidationError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
