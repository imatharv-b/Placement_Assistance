"""Cleaning, skill normalisation and feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MODEL_FEATURES, NUMERIC_COLS, PROCESSED_FILE
from src.resume.skills_db import CATEGORIES, normalize_skill_list, skill_category

# Plausible ranges; values outside are treated as data-entry errors.
VALID_RANGES = {
    "cgpa": (0, 10),
    "tenth_pct": (0, 100),
    "twelfth_pct": (0, 100),
    "backlogs": (0, 20),
    "dsa_score": (0, 100),
    "aptitude_score": (0, 100),
    "communication_score": (0, 100),
    "num_projects": (0, 30),
    "num_internships": (0, 15),
    "num_certifications": (0, 40),
    "package_lpa": (0, 200),
    "rounds_cleared": (0, 12),
}


def _rescale_cgpa(s: pd.Series) -> pd.Series:
    """Handle sheets that store CGPA as a percentage or on a 4-point scale."""
    valid = s.dropna()
    if valid.empty:
        return s
    med = valid.median()
    if med > 20:            # percentage
        return s / 10.0
    if med < 4.2:           # 4-point GPA
        return s * 2.5
    return s


def clean(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Range-check, de-duplicate and impute the canonical frame."""
    df = df.copy()
    before = len(df)

    if "cgpa" in df.columns:
        df["cgpa"] = _rescale_cgpa(df["cgpa"])

    flagged = 0
    for col, (lo, hi) in VALID_RANGES.items():
        if col in df.columns:
            bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
            flagged += int(bad.sum())
            df.loc[bad, col] = np.nan

    # A student can legitimately appear once per company drive, not twice.
    key = [c for c in ("student_id", "company", "drive_year", "role") if c in df.columns]
    if key:
        df = df.drop_duplicates(subset=key, keep="last")

    # Drop rows with no usable identity at all.
    if "student_id" in df.columns:
        df = df[df["student_id"].astype(str).str.strip().ne("")]

    # Median imputation per branch keeps cohort differences intact.
    impute_cols = [c for c in NUMERIC_COLS if c in df.columns and c not in ("package_lpa",)]
    if "branch" in df.columns:
        for col in impute_cols:
            if df[col].isna().any():
                df[col] = df.groupby("branch")[col].transform(lambda s: s.fillna(s.median()))
    for col in impute_cols:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    if verbose:
        print(
            f"Cleaned: {before:,} -> {len(df):,} rows "
            f"({before - len(df):,} duplicates/blank ids removed, {flagged:,} out-of-range values nulled)"
        )
    return df.reset_index(drop=True)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features used by scoring, analysis and the ML model."""
    df = df.copy()

    df["skill_list"] = df.get("skills", "").map(normalize_skill_list)
    df["skills_canonical"] = df["skill_list"].map(lambda x: "|".join(x))
    df["num_skills"] = df["skill_list"].map(len)

    # One binary column per taxonomy category + how many categories are covered.
    for cat in CATEGORIES:
        df[f"cat_{cat}"] = df["skill_list"].map(
            lambda ss, c=cat: sum(1 for s in ss if skill_category(s) == c)
        )
    cat_cols = [f"cat_{c}" for c in CATEGORIES]
    df["skill_breadth"] = (df[cat_cols] > 0).sum(axis=1)

    df["has_github"] = df.get("github_url", "").astype(str).str.contains("github", case=False).astype(int)
    df["has_linkedin"] = df.get("linkedin_url", "").astype(str).str.contains("linkedin", case=False).astype(int)

    df["is_selected"] = (df["outcome"] == "Selected").astype(int)
    df["was_shortlisted"] = (df["outcome"] != "Not Shortlisted").astype(int)

    # Composite academic and technical indices, handy for the TPO dashboard.
    df["academic_index"] = (
        0.6 * df["cgpa"].fillna(0) * 10 + 0.2 * df["tenth_pct"].fillna(0) + 0.2 * df["twelfth_pct"].fillna(0)
    )
    df["technical_index"] = (
        0.45 * df["dsa_score"].fillna(0)
        + 0.25 * np.minimum(df["num_skills"].fillna(0), 15) / 15 * 100
        + 0.20 * np.minimum(df["num_projects"].fillna(0), 5) / 5 * 100
        + 0.10 * np.minimum(df["num_internships"].fillna(0), 2) / 2 * 100
    )
    return df


def student_table(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the drive-level table to one row per student."""
    static = [
        c
        for c in (
            "student_name", "branch", "batch_year", "gender", "cgpa", "tenth_pct",
            "twelfth_pct", "backlogs", "dsa_score", "aptitude_score",
            "communication_score", "num_projects", "num_internships",
            "num_certifications", "skills_canonical", "project_text", "num_skills",
            "skill_breadth", "has_github", "has_linkedin", "academic_index",
            "technical_index",
        )
        if c in df.columns
    ]
    agg = {c: "first" for c in static}
    agg.update(
        {
            "company": "count",
            "is_selected": "max",
        }
    )
    out = df.groupby("student_id").agg(agg).rename(columns={"company": "drives_attended", "is_selected": "ever_placed"})
    if "package_lpa" in df.columns:
        out["best_package_lpa"] = df[df["is_selected"] == 1].groupby("student_id")["package_lpa"].max()
    out["offers"] = df.groupby("student_id")["is_selected"].sum()
    return out.reset_index()


def build(df: pd.DataFrame | None = None, save: bool = True, verbose: bool = True) -> pd.DataFrame:
    """clean -> engineer, optionally cached to data/processed/."""
    if df is None:
        from src.data.loader import load_placements

        df = load_placements(verbose=verbose)
    out = engineer(clean(df, verbose=verbose))
    if save:
        try:
            out.drop(columns=["skill_list"]).to_parquet(PROCESSED_FILE, index=False)
            if verbose:
                print(f"Saved processed dataset -> {PROCESSED_FILE}")
        except Exception as exc:  # pragma: no cover - parquet engine optional
            if verbose:
                print(f"(parquet save skipped: {exc})")
    return out


def load_processed(verbose: bool = False) -> pd.DataFrame:
    """Read the cached processed dataset, rebuilding it if missing."""
    if PROCESSED_FILE.exists():
        df = pd.read_parquet(PROCESSED_FILE)
        df["skill_list"] = df["skills_canonical"].map(lambda s: s.split("|") if s else [])
        return df
    return build(verbose=verbose)


__all__ = ["clean", "engineer", "build", "load_processed", "student_table", "MODEL_FEATURES"]
