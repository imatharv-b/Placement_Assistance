"""Load placement data and coerce it into the canonical schema.

The whole point of this module is that *only* config/column_mapping.yaml needs
to change when the real TPO sheet arrives. Everything downstream reads the
canonical column names defined in src/config.py.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import pandas as pd

from src import config
from src.config import CANONICAL_COLS, NUMERIC_COLS, ROOT, SYNTHETIC_FILE, load_mapping


def _norm(name: str) -> str:
    """Loose key for column matching: lowercase, alphanumerics only."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def read_any(path: str | Path, sheet: str | int = 0) -> pd.DataFrame:
    """Read csv / xlsx / xls / parquet / json by extension."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls", ".xlsm"}:
        return pd.read_excel(path, sheet_name=sheet)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported file type: {path.name}")


def apply_mapping(raw: pd.DataFrame, mapping: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Rename raw columns to canonical names.

    Returns the canonicalised frame plus a report describing what matched,
    what was missing, and which raw columns went unused.
    """
    cfg = mapping or load_mapping()
    alias_map: dict[str, list[str]] = cfg["mapping"]

    raw_lookup = {_norm(c): c for c in raw.columns}
    out = pd.DataFrame(index=raw.index)
    matched: dict[str, str] = {}
    missing: list[str] = []

    for canonical, aliases in alias_map.items():
        hit = None
        for alias in [canonical, *aliases]:
            key = _norm(alias)
            if key in raw_lookup:
                hit = raw_lookup[key]
                break
        if hit is None:
            missing.append(canonical)
            out[canonical] = pd.NA
        else:
            matched[canonical] = hit
            out[canonical] = raw[hit]

    unused = [c for c in raw.columns if c not in matched.values()]

    # Certifications is optional but useful; carry it through if present.
    for extra in ("certifications", "certification_list"):
        key = _norm(extra)
        if key in raw_lookup and "certifications" not in out.columns:
            out["certifications"] = raw[raw_lookup[key]]
            unused = [c for c in unused if c != raw_lookup[key]]

    report = {"matched": matched, "missing": missing, "unused_raw_columns": unused}
    return out, report


def normalise_outcome(series: pd.Series, cfg: dict | None = None) -> pd.Series:
    """Collapse messy status labels into Selected / Rejected / Not Shortlisted."""
    cfg = cfg or load_mapping()
    rules: dict[str, list[str]] = cfg["outcome_labels"]

    # Longest pattern wins, so "not selected" beats the "selected" substring
    # inside it. Without this, any negated label silently reads as positive.
    candidates: list[tuple[str, str]] = [
        (str(p).lower(), canonical) for canonical, patterns in rules.items() for p in patterns
    ]
    candidates.sort(key=lambda kv: -len(kv[0]))

    def _map(v) -> str:
        if pd.isna(v):
            return "Not Shortlisted"
        text = str(v).strip().lower()
        if not text:
            return "Not Shortlisted"
        for pattern, canonical in candidates:
            if text == pattern:
                return canonical
        for pattern, canonical in candidates:
            if pattern in text:
                return canonical
        return "Not Shortlisted"

    return series.map(_map)


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric columns to numbers, text columns to clean strings."""
    df = df.copy()
    # Pull out the first number rather than deleting every non-digit: stripping
    # "Rs. 12.5 LPA" character by character leaves ".12.5", which parses to NaN.
    number_re = r"(-?\d+(?:\.\d+)?)"
    for col in NUMERIC_COLS:
        if col in df.columns:
            extracted = df[col].astype(str).str.extract(number_re, expand=False)
            df[col] = pd.to_numeric(extracted, errors="coerce")

    for col in df.columns:
        if col not in NUMERIC_COLS:
            df[col] = df[col].astype("object").where(df[col].notna(), None)
            df[col] = df[col].map(lambda v: str(v).strip() if v is not None else "")
    return df


def load_placements(path: str | Path | None = None, verbose: bool = True) -> pd.DataFrame:
    """Main entry point: canonical placement dataframe.

    Resolution order: explicit ``path`` > ``source.file`` in the mapping YAML >
    the synthetic dataset (generated on the fly if absent).
    """
    cfg = load_mapping()
    configured = (cfg.get("source") or {}).get("file") or ""
    sheet = (cfg.get("source") or {}).get("sheet", 0)

    if path:
        target = Path(path)
    elif configured:
        target = Path(configured)
        if not target.is_absolute():
            target = ROOT / target
    else:
        if not SYNTHETIC_FILE.exists():
            from src.data.generate_synthetic import main as gen

            if verbose:
                print("No real dataset configured - generating synthetic data...")
            gen()
        target = SYNTHETIC_FILE

    if not target.exists():
        raise FileNotFoundError(
            f"Dataset not found: {target}\n"
            "Put the TPO file in data/raw/ and set source.file in config/column_mapping.yaml"
        )

    raw = read_any(target, sheet)
    df, report = apply_mapping(raw, cfg)

    if verbose:
        print(f"Loaded {len(raw):,} rows from {target.name}")
        if report["missing"]:
            warnings.warn(
                "Columns not found in source (filled with NaN): "
                + ", ".join(report["missing"]),
                stacklevel=2,
            )
        if report["unused_raw_columns"]:
            print(
                f"  {len(report['unused_raw_columns'])} raw column(s) unmapped: "
                + ", ".join(report["unused_raw_columns"][:10])
            )

    df = coerce_types(df)
    df["outcome"] = normalise_outcome(df["outcome"], cfg)
    df.attrs["source_file"] = str(target)
    df.attrs["mapping_report"] = report
    return df


__all__ = ["load_placements", "apply_mapping", "read_any", "coerce_types", "normalise_outcome"]
