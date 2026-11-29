"""Company Intelligence: what did previously selected candidates look like?

Builds a statistical profile per company (and optionally per role) from the
historical drives, which the Company-Fit scorer then scores students against.
Nothing here predicts anything - it only describes observed patterns.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import MIN_SELECTED_FOR_PROFILE, SKILL_FREQUENCY_THRESHOLD
from src.resume.skills_db import skill_category

PROFILE_NUMERIC = [
    "cgpa",
    "dsa_score",
    "aptitude_score",
    "communication_score",
    "num_projects",
    "num_internships",
    "num_certifications",
    "num_skills",
]


@dataclass
class CompanyProfile:
    """Observed characteristics of candidates a company previously selected."""

    company: str
    role: str | None            # the role this profile was filtered to, if any
    n_applicants: int
    n_selected: int
    selection_rate: float
    years: list[int]
    stats: dict[str, dict[str, float]] = field(default_factory=dict)
    skill_frequency: dict[str, float] = field(default_factory=dict)
    expected_skills: list[str] = field(default_factory=list)
    category_emphasis: dict[str, float] = field(default_factory=dict)
    package_median: float = float("nan")
    rounds: list[str] = field(default_factory=list)
    reliable: bool = False
    primary_role: str = ""      # most common role at this company, for display

    # -- convenience -------------------------------------------------------
    @property
    def display_role(self) -> str:
        return self.role or self.primary_role or ""

    def stat(self, feature: str, key: str = "median") -> float:
        return self.stats.get(feature, {}).get(key, float("nan"))

    @property
    def cgpa_cutoff(self) -> float:
        """Practical cutoff: the 10th percentile of selected candidates' CGPA."""
        return self.stat("cgpa", "p10")

    def to_dict(self) -> dict:
        return {
            "company": self.company,
            "role": self.role,
            "n_applicants": self.n_applicants,
            "n_selected": self.n_selected,
            "selection_rate": self.selection_rate,
            "cgpa_cutoff": self.cgpa_cutoff,
            "cgpa_median": self.stat("cgpa"),
            "dsa_median": self.stat("dsa_score"),
            "expected_skills": self.expected_skills,
            "package_median": self.package_median,
            "reliable": self.reliable,
        }

    def summary_line(self) -> str:
        tag = "" if self.reliable else "  (indicative only - small sample)"
        return (
            f"{self.company}"
            + (f" / {self.role}" if self.role else "")
            + f": {self.n_selected}/{self.n_applicants} selected ({self.selection_rate:.0%}), "
            f"CGPA cutoff ~{self.cgpa_cutoff:.2f}, median DSA {self.stat('dsa_score'):.0f}" + tag
        )


def _numeric_stats(s: pd.Series) -> dict[str, float]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return {}
    return {
        "mean": float(s.mean()),
        "median": float(s.median()),
        "std": float(s.std(ddof=0)) if len(s) > 1 else 0.0,
        "p10": float(s.quantile(0.10)),
        "p25": float(s.quantile(0.25)),
        "p75": float(s.quantile(0.75)),
        "p90": float(s.quantile(0.90)),
        "min": float(s.min()),
        "max": float(s.max()),
        "n": int(len(s)),
    }


def build_profile(
    df: pd.DataFrame,
    company: str,
    role: str | None = None,
    years: tuple[int, int] | None = None,
) -> CompanyProfile:
    """Profile of one company (optionally narrowed to a role and year window)."""
    sub = df[df["company"].str.casefold() == str(company).casefold()]
    if role:
        sub = sub[sub["role"].str.casefold() == str(role).casefold()]
    if years and "drive_year" in sub.columns:
        sub = sub[sub["drive_year"].between(years[0], years[1])]

    selected = sub[sub["is_selected"] == 1]

    stats = {f: _numeric_stats(selected[f]) for f in PROFILE_NUMERIC if f in selected.columns}

    counter: Counter[str] = Counter()
    for skills in selected.get("skill_list", pd.Series(dtype=object)):
        counter.update(set(skills or []))
    n_sel = max(1, len(selected))
    freq = {k: v / n_sel for k, v in counter.items()}
    expected = [s for s, f in sorted(freq.items(), key=lambda kv: -kv[1]) if f >= SKILL_FREQUENCY_THRESHOLD]

    cat_emphasis: dict[str, float] = {}
    for skill, f in freq.items():
        cat_emphasis[skill_category(skill)] = cat_emphasis.get(skill_category(skill), 0.0) + f
    total = sum(cat_emphasis.values()) or 1.0
    cat_emphasis = {k: v / total for k, v in sorted(cat_emphasis.items(), key=lambda kv: -kv[1])}

    pkg = pd.to_numeric(selected.get("package_lpa"), errors="coerce").dropna()

    # When no role filter was given, report the company's most common role so
    # the UI has something meaningful to show instead of a blank.
    display_role = role
    if display_role is None and "role" in sub.columns:
        roles = sub["role"].replace("", pd.NA).dropna()
        if not roles.empty:
            display_role = str(roles.mode().iloc[0])

    rounds: list[str] = []
    if "last_round" in sub.columns:
        rounds = [r for r in sub["last_round"].dropna().unique().tolist() if r]

    return CompanyProfile(
        company=company,
        role=role,
        n_applicants=len(sub),
        n_selected=len(selected),
        selection_rate=len(selected) / max(1, len(sub)),
        years=sorted(pd.to_numeric(sub.get("drive_year"), errors="coerce").dropna().astype(int).unique().tolist()),
        stats=stats,
        skill_frequency=dict(sorted(freq.items(), key=lambda kv: -kv[1])),
        expected_skills=expected,
        category_emphasis=cat_emphasis,
        package_median=float(pkg.median()) if not pkg.empty else float("nan"),
        rounds=rounds,
        reliable=len(selected) >= MIN_SELECTED_FOR_PROFILE,
        primary_role=display_role or "",
    )


def build_all_profiles(df: pd.DataFrame, by_role: bool = False) -> dict[str, CompanyProfile]:
    """Profile every company in the dataset. Keys are ``company`` or ``company::role``."""
    profiles: dict[str, CompanyProfile] = {}
    if by_role:
        for (comp, role), _ in df.groupby(["company", "role"]):
            profiles[f"{comp}::{role}"] = build_profile(df, comp, role)
    else:
        for comp in df["company"].dropna().unique():
            if str(comp).strip():
                profiles[str(comp)] = build_profile(df, str(comp))
    return profiles


def company_overview(df: pd.DataFrame) -> pd.DataFrame:
    """One-row-per-company league table for the TPO dashboard."""
    g = df.groupby("company")
    out = pd.DataFrame(
        {
            "applicants": g.size(),
            "selected": g["is_selected"].sum(),
            "selection_rate": g["is_selected"].mean(),
            "median_package_lpa": df[df["is_selected"] == 1].groupby("company")["package_lpa"].median(),
            "median_cgpa_selected": df[df["is_selected"] == 1].groupby("company")["cgpa"].median(),
            "median_dsa_selected": df[df["is_selected"] == 1].groupby("company")["dsa_score"].median(),
            "years_active": g["drive_year"].nunique(),
        }
    )
    return out.sort_values("selection_rate").reset_index()


def skill_demand_trend(df: pd.DataFrame, top_n: int = 12) -> pd.DataFrame:
    """Share of *selected* candidates listing each skill, year by year.

    This is the evidence behind the platform's "emerging trends" claim.
    """
    sel = df[df["is_selected"] == 1]
    rows = []
    for year, grp in sel.groupby("drive_year"):
        n = max(1, len(grp))
        counter: Counter[str] = Counter()
        for skills in grp["skill_list"]:
            counter.update(set(skills or []))
        for skill, c in counter.items():
            rows.append({"drive_year": int(year), "skill": skill, "share": c / n, "count": c})

    trend = pd.DataFrame(rows)
    if trend.empty:
        return trend

    overall = trend.groupby("skill")["count"].sum().nlargest(top_n).index
    return trend[trend["skill"].isin(overall)].pivot(index="drive_year", columns="skill", values="share").fillna(0.0)


def rising_skills(df: pd.DataFrame, min_years: int = 3) -> pd.DataFrame:
    """Rank skills by the slope of their year-on-year demand among selections."""
    trend = skill_demand_trend(df, top_n=200)
    if trend.empty or len(trend) < min_years:
        return pd.DataFrame(columns=["skill", "slope_per_year", "first_year_share", "last_year_share"])

    years = trend.index.to_numpy(dtype=float)
    rows = []
    for skill in trend.columns:
        y = trend[skill].to_numpy(dtype=float)
        slope = float(np.polyfit(years, y, 1)[0]) if len(years) > 1 else 0.0
        rows.append(
            {
                "skill": skill,
                "slope_per_year": slope,
                "first_year_share": float(y[0]),
                "last_year_share": float(y[-1]),
                "change": float(y[-1] - y[0]),
            }
        )
    return pd.DataFrame(rows).sort_values("slope_per_year", ascending=False).reset_index(drop=True)


__all__ = [
    "CompanyProfile",
    "build_profile",
    "build_all_profiles",
    "company_overview",
    "skill_demand_trend",
    "rising_skills",
]
