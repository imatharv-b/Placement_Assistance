"""Skill Gap Analysis.

Compares a student's skills against what previously selected candidates at a
target company had, and - crucially - against what *differentiated* them from
rejected candidates. A skill that everyone had, selected or not, is not a gap
worth chasing; this module separates the two.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.analysis.company_intel import CompanyProfile
from src.analysis.selection_vs_rejection import compare_skills
from src.resume.skills_db import categorize, normalize_skill_list, skill_category


@dataclass
class SkillGap:
    skill: str
    category: str
    share_among_selected: float      # how common it is among selections
    differentiator: float            # selected share - rejected share
    priority: float                  # combined ranking score

    @property
    def is_differentiator(self) -> bool:
        return self.differentiator >= 0.10

    def reason(self) -> str:
        pct = f"{self.share_among_selected:.0%}"
        if self.is_differentiator:
            return (
                f"{pct} of selected candidates listed it, versus "
                f"{self.share_among_selected - self.differentiator:.0%} of rejected ones - "
                "a genuine differentiator"
            )
        return f"{pct} of selected candidates listed it (common to most applicants)"


def analyse(
    profile: dict,
    company_profile: CompanyProfile,
    df: pd.DataFrame | None = None,
    min_share: float = 0.25,
) -> dict:
    """Full skill-gap breakdown for one student against one company."""
    student = set(normalize_skill_list(profile.get("skills")))
    freq = company_profile.skill_frequency

    # Differentiator lookup from the selected-vs-rejected comparison.
    diff_map: dict[str, float] = {}
    if df is not None:
        cmp_df = compare_skills(df, company_profile.company, company_profile.role)
        if not cmp_df.empty:
            diff_map = dict(zip(cmp_df["skill"], cmp_df["difference"]))

    gaps: list[SkillGap] = []
    for skill, share in freq.items():
        if skill in student or share < min_share:
            continue
        d = float(diff_map.get(skill, 0.0))
        gaps.append(
            SkillGap(
                skill=skill,
                category=skill_category(skill),
                share_among_selected=float(share),
                differentiator=d,
                # Common *and* differentiating skills rank highest.
                priority=float(share * 0.55 + max(d, 0.0) * 1.8),
            )
        )
    gaps.sort(key=lambda g: -g.priority)

    matched = sorted([s for s in student if s in freq], key=lambda s: -freq[s])
    extra = sorted(student - set(freq))

    # Category-level coverage, for the radar chart in the UI.
    coverage = {}
    for cat, emphasis in company_profile.category_emphasis.items():
        expected = [s for s in freq if skill_category(s) == cat and freq[s] >= min_share]
        if not expected:
            continue
        have = [s for s in expected if s in student]
        coverage[cat] = {
            "expected": len(expected),
            "have": len(have),
            "coverage": len(have) / len(expected),
            "company_emphasis": float(emphasis),
            "missing": [s for s in expected if s not in student],
        }

    return {
        "company": company_profile.company,
        "role": company_profile.role,
        "matched_skills": matched,
        "missing_skills": gaps,
        "differentiating_gaps": [g for g in gaps if g.is_differentiator],
        "extra_skills": extra,
        "category_coverage": coverage,
        "student_categories": categorize(student),
        "coverage_overall": len(matched) / max(1, len([s for s, f in freq.items() if f >= min_share])),
        "reliable": company_profile.reliable,
    }


def gaps_frame(result: dict, top_n: int = 15) -> pd.DataFrame:
    """Missing-skills table for display."""
    rows = [
        {
            "skill": g.skill,
            "category": g.category.replace("_", " ").title(),
            "% of selected who had it": round(g.share_among_selected * 100, 1),
            "differentiator (pp)": round(g.differentiator * 100, 1),
            "priority": round(g.priority, 3),
            "why": g.reason(),
        }
        for g in result["missing_skills"][:top_n]
    ]
    return pd.DataFrame(rows)


def coverage_frame(result: dict) -> pd.DataFrame:
    rows = [
        {
            "category": cat.replace("_", " ").title(),
            "have": v["have"],
            "expected": v["expected"],
            "coverage_pct": round(v["coverage"] * 100, 1),
            "company_emphasis_pct": round(v["company_emphasis"] * 100, 1),
            "missing": ", ".join(v["missing"][:5]),
        }
        for cat, v in result["category_coverage"].items()
    ]
    return pd.DataFrame(rows).sort_values("company_emphasis_pct", ascending=False).reset_index(drop=True)


__all__ = ["analyse", "gaps_frame", "coverage_frame", "SkillGap"]
