"""One-command pipeline: load -> clean -> engineer -> train -> report.

    python -m src.pipeline                 # use whatever config points at
    python -m src.pipeline --file data/raw/tpo_2025.xlsx
    python -m src.pipeline --regenerate    # rebuild the synthetic dataset first
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from src.analysis.company_intel import company_overview, rising_skills
from src.analysis.selection_vs_rejection import compare_numeric
from src.config import REPORT_DIR, load_mapping
from src.data.loader import load_placements
from src.data.preprocess import build, student_table
from src.models.train import save, train


def run(file: str | None = None, regenerate: bool = False, skip_training: bool = False) -> pd.DataFrame:
    if regenerate:
        configured = (load_mapping().get("source") or {}).get("file")
        if configured:
            raise ValueError(
                "--regenerate is only for the generated fallback dataset and cannot be used "
                "while source.file is configured. Run without --regenerate to use the configured dataset."
            )
        from src.data.generate_synthetic import main as gen

        print("== Regenerating synthetic dataset ==")
        gen()

    print("\n== Loading ==")
    raw = load_placements(file, verbose=True)

    print("\n== Cleaning & feature engineering ==")
    df = build(raw, save=True, verbose=True)
    students = student_table(df)
    print(f"  {len(df):,} drive records covering {len(students):,} students")
    print(f"  Drive-level selection rate: {df['is_selected'].mean():.1%}")
    print(f"  Student-level placement rate: {students['ever_placed'].mean():.1%}")

    print("\n== Company overview ==")
    overview = company_overview(df)
    print(overview.head(10).to_string(index=False))

    print("\n== Factors separating selected from rejected (all companies) ==")
    cmp = compare_numeric(df)
    if not cmp.empty:
        print(cmp[["feature", "selected_median", "rejected_median", "auc"]].head(8).to_string(index=False))

    trend = rising_skills(df)
    if not trend.empty:
        print("\n== Fastest-rising skills ==")
        print(trend.head(8)[["skill", "first_year_share", "last_year_share"]].to_string(index=False))

    if not skip_training:
        for target in ("readiness", "drive"):
            print(f"\n== Training '{target}' model ==")
            save(train(df, target=target, verbose=True))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "source_file": raw.attrs.get("source_file"),
        "drive_records": int(len(df)),
        "students": int(len(students)),
        "companies": int(df["company"].nunique()),
        "drive_selection_rate": float(df["is_selected"].mean()),
        "student_placement_rate": float(students["ever_placed"].mean()),
        "unmapped_columns": raw.attrs.get("mapping_report", {}).get("missing", []),
    }
    with open(REPORT_DIR / "pipeline_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    overview.to_csv(REPORT_DIR / "company_overview.csv", index=False)

    print(f"\nDone. Summary written to {REPORT_DIR / 'pipeline_summary.json'}")
    print("Launch the app with:  streamlit run app/Home.py")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the placement analytics pipeline")
    ap.add_argument("--file", help="Path to the placement data file (overrides config)")
    ap.add_argument("--regenerate", action="store_true", help="Rebuild the fallback synthetic dataset first")
    ap.add_argument("--skip-training", action="store_true", help="Skip model training")
    args = ap.parse_args()
    run(args.file, args.regenerate, args.skip_training)


if __name__ == "__main__":
    main()
