"""Company-Fit Scoring Engine.

Turns a student profile plus a historical :class:`CompanyProfile` into a 0-100
score with a full sub-component breakdown, so the student sees not just *that*
they are a weak fit but exactly which dimension is costing them points.

The score is a similarity-to-past-selections measure, not a probability of
getting an offer - the ML model in src/models handles that, and even it is an
estimate. Both are reported side by side in the UI for that reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.analysis.company_intel import CompanyProfile
from src.config import FIT_COMPONENTS
from src.resume.skills_db import normalize_skill_list, skill_category

# The score is anchored so that 50 = "you look like the median candidate this
# company previously selected". The bands are calibrated to that anchor, which
# is why 50 is already a decent place to be rather than a bare pass mark.
SCORE_ANCHOR_NOTE = (
    "50 means your profile matches the median candidate this company previously "
    "selected; above 50 means you are ahead of that median."
)

BAND_LABELS = [
    (75, "Strong fit - ahead of the typical selected candidate"),
    (58, "Good fit - comparable to selected candidates"),
    (42, "Moderate fit - within reach, with clear gaps"),
    (25, "Developing fit - meaningful gaps to close"),
    (0, "Early stage - this profile is far from past selections"),
]


@dataclass
class ComponentScore:
    name: str
    score: float                 # 0-100
    weight: float
    detail: str = ""
    student_value: float | None = None
    target_value: float | None = None
    evidence: dict = field(default_factory=dict)

    @property
    def contribution(self) -> float:
        """Points this component contributes to the final score."""
        return self.score * self.weight

    @property
    def points_available(self) -> float:
        """Points still on the table if this component were maxed out."""
        return (100 - self.score) * self.weight


@dataclass
class FitResult:
    company: str
    role: str | None
    overall: float
    band: str
    components: list[ComponentScore]
    reliable: bool
    notes: list[str] = field(default_factory=list)

    def component(self, name: str) -> ComponentScore | None:
        return next((c for c in self.components if c.name == name), None)

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "component": c.name.replace("_", " ").title(),
                    "score": round(c.score, 1),
                    "weight": round(c.weight, 3),
                    "contribution": round(c.contribution, 1),
                    "points_available": round(c.points_available, 1),
                    "detail": c.detail,
                }
                for c in self.components
            ]
        ).sort_values("points_available", ascending=False).reset_index(drop=True)

    def weakest(self, n: int = 3) -> list[ComponentScore]:
        return sorted(self.components, key=lambda c: -c.points_available)[:n]

    def summary(self) -> str:
        head = f"Company-Fit Score for {self.company}: {self.overall:.0f}/100 ({self.band})"
        if not self.reliable:
            head += "\n  Note: based on a small number of past selections - treat as indicative."
        lines = [
            f"  {c.name.replace('_', ' ').title():<24} {c.score:5.1f}  (weight {c.weight:.2f})  {c.detail}"
            for c in self.components
        ]
        return "\n".join([head, *lines])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _pct_of_distribution(value: float | None, stats: dict[str, float]) -> float:
    """Score a value against the selected-candidate distribution, 0-100.

    Sits at 50 when the student matches the median, ~85 at p90, and falls off
    below p10. Uses a logistic on the standardised gap so single outliers in a
    small cohort do not swing the score.
    """
    if value is None or value != value or not stats:
        return float("nan")
    median = stats.get("median")
    if median is None or median != median:
        return float("nan")
    spread = stats.get("std") or 0.0
    if spread <= 1e-9:
        spread = max(abs(median) * 0.15, 1e-6)
    z = (value - median) / spread
    return float(100 / (1 + np.exp(-1.1 * z)))


def _clip100(x: float) -> float:
    return float(np.clip(x, 0.0, 100.0))


def _get(profile: dict, key: str) -> float | None:
    v = profile.get(key)
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


# ---------------------------------------------------------------------------
# Component scorers
# ---------------------------------------------------------------------------
def _score_cgpa(profile: dict, cp: CompanyProfile) -> ComponentScore:
    cgpa = _get(profile, "cgpa")
    cutoff = cp.cgpa_cutoff
    median = cp.stat("cgpa")

    if cgpa is None:
        return ComponentScore("cgpa_eligibility", 50.0, 0.0, "CGPA not provided", None, median)

    if cutoff != cutoff:
        score, detail = 50.0, "No historical CGPA data for this company"
    elif cgpa < cutoff - 0.5:
        score = _clip100(20 * (cgpa / max(cutoff - 0.5, 0.1)))
        detail = f"Below the observed floor of {cutoff:.2f} - shortlisting is unlikely"
    elif cgpa < cutoff:
        score = 35 + 25 * (cgpa - (cutoff - 0.5)) / 0.5
        detail = f"Just under the observed floor of {cutoff:.2f}"
    else:
        score = _clip100(60 + 40 * min(1.0, (cgpa - cutoff) / max(median - cutoff, 0.4)))
        detail = f"Clears the observed floor of {cutoff:.2f} (selected median {median:.2f})"

    backlogs = _get(profile, "backlogs") or 0
    if backlogs > 0:
        score = _clip100(score - 12 * min(backlogs, 3))
        detail += f"; {int(backlogs)} active backlog(s) applied as a penalty"

    return ComponentScore("cgpa_eligibility", _clip100(score), 0.0, detail, cgpa, cutoff)


def _score_skills(profile: dict, cp: CompanyProfile) -> ComponentScore:
    student = set(normalize_skill_list(profile.get("skills")))
    freq = cp.skill_frequency
    if not freq:
        return ComponentScore("skill_match", 50.0, 0.0, "No historical skill data for this company")

    # Weight each expected skill by how often selected candidates had it.
    expected = {s: f for s, f in freq.items() if f >= 0.20}
    if not expected:
        expected = dict(list(freq.items())[:10])

    total_w = sum(expected.values())
    have_w = sum(f for s, f in expected.items() if s in student)
    coverage = have_w / total_w if total_w else 0.0

    missing = sorted(
        [(s, f) for s, f in expected.items() if s not in student], key=lambda kv: -kv[1]
    )
    matched = sorted([(s, f) for s, f in expected.items() if s in student], key=lambda kv: -kv[1])

    # Small credit for relevant skills outside the core expected set.
    emphasis = cp.category_emphasis
    bonus = sum(0.6 * emphasis.get(skill_category(s), 0.0) for s in student if s not in expected)
    score = _clip100(100 * coverage + min(8.0, 100 * bonus * 0.1))

    detail = f"{len(matched)}/{len(expected)} commonly expected skills present"
    if missing:
        detail += "; top gaps: " + ", ".join(s for s, _ in missing[:4])

    return ComponentScore(
        "skill_match",
        score,
        0.0,
        detail,
        len(matched),
        len(expected),
        evidence={"matched": [s for s, _ in matched], "missing": missing[:12]},
    )


def _score_dsa(profile: dict, cp: CompanyProfile) -> ComponentScore:
    dsa = _get(profile, "dsa_score")
    stats = cp.stats.get("dsa_score", {})
    if dsa is None:
        return ComponentScore("dsa_readiness", 50.0, 0.0, "DSA proficiency not provided", None, stats.get("median"))
    score = _pct_of_distribution(dsa, stats)
    if score != score:
        return ComponentScore("dsa_readiness", 50.0, 0.0, "No historical DSA data", dsa, None)
    median = stats.get("median", float("nan"))
    detail = (
        f"Your {dsa:.0f} vs selected median {median:.0f}"
        + ("" if dsa >= median else f" - roughly {median - dsa:.0f} points of headroom")
    )
    return ComponentScore("dsa_readiness", _clip100(score), 0.0, detail, dsa, median)


def _score_projects(profile: dict, cp: CompanyProfile) -> ComponentScore:
    n = _get(profile, "num_projects")
    stats = cp.stats.get("num_projects", {})
    median = stats.get("median", float("nan"))

    count_score = _pct_of_distribution(n, stats)
    if count_score != count_score:
        count_score = 50.0

    # Relevance: how much of the project text overlaps the company's emphasis.
    text = str(profile.get("project_text") or "")
    from src.resume.skills_db import extract_skills_from_text

    proj_skills = set(extract_skills_from_text(text))
    for p in profile.get("projects", []) or []:
        proj_skills |= set(p.get("skills", []))

    relevance = 50.0
    if proj_skills and cp.skill_frequency:
        weight = sum(cp.skill_frequency.get(s, 0.0) for s in proj_skills)
        relevance = _clip100(35 + 130 * min(weight / 2.5, 1.0))

    score = 0.55 * count_score + 0.45 * relevance
    detail = f"{int(n) if n is not None else '?'} project(s) vs selected median {median:.0f}" if median == median else ""
    if proj_skills:
        overlap = [s for s in proj_skills if cp.skill_frequency.get(s, 0) >= 0.2]
        detail += f"; {len(overlap)} project technolog{'y' if len(overlap) == 1 else 'ies'} match this company's stack"
    else:
        detail += "; no project technologies detected - add descriptions for a sharper score"

    return ComponentScore("project_relevance", _clip100(score), 0.0, detail.strip("; "), n, median)


def _score_internships(profile: dict, cp: CompanyProfile) -> ComponentScore:
    n = _get(profile, "num_internships")
    stats = cp.stats.get("num_internships", {})
    median = stats.get("median", float("nan"))
    if n is None:
        return ComponentScore("internship_experience", 50.0, 0.0, "Not provided", None, median)
    if median != median:
        return ComponentScore("internship_experience", 50.0, 0.0, "No historical data", n, None)
    target = max(median, 1.0)
    score = _clip100(100 * min(n / target, 1.0) ** 0.8) if target > 0 else 100.0
    detail = f"{int(n)} internship(s); selected candidates typically had {median:.0f}"
    return ComponentScore("internship_experience", score, 0.0, detail, n, median)


def _score_certifications(profile: dict, cp: CompanyProfile) -> ComponentScore:
    n = _get(profile, "num_certifications")
    stats = cp.stats.get("num_certifications", {})
    median = stats.get("median", float("nan"))
    if n is None:
        return ComponentScore("certification_coverage", 50.0, 0.0, "Not provided", None, median)
    if median != median:
        return ComponentScore("certification_coverage", 50.0, 0.0, "No historical data", n, None)
    target = max(median, 1.0)
    score = _clip100(100 * min(n / target, 1.0) ** 0.7)
    detail = f"{int(n)} certification(s); selected candidates typically had {median:.0f}"
    return ComponentScore("certification_coverage", score, 0.0, detail, n, median)


def _score_apt_comm(profile: dict, cp: CompanyProfile) -> ComponentScore:
    apt = _get(profile, "aptitude_score")
    comm = _get(profile, "communication_score")
    a_stats = cp.stats.get("aptitude_score", {})
    c_stats = cp.stats.get("communication_score", {})

    parts, labels = [], []
    if apt is not None:
        s = _pct_of_distribution(apt, a_stats)
        if s == s:
            parts.append(s)
            labels.append(f"aptitude {apt:.0f} vs {a_stats.get('median', float('nan')):.0f}")
    if comm is not None:
        s = _pct_of_distribution(comm, c_stats)
        if s == s:
            parts.append(s)
            labels.append(f"communication {comm:.0f} vs {c_stats.get('median', float('nan')):.0f}")

    if not parts:
        return ComponentScore("aptitude_communication", 50.0, 0.0, "Aptitude/communication scores not provided")
    return ComponentScore(
        "aptitude_communication", _clip100(float(np.mean(parts))), 0.0, "; ".join(labels), None, None
    )


SCORERS = {
    "cgpa_eligibility": _score_cgpa,
    "skill_match": _score_skills,
    "dsa_readiness": _score_dsa,
    "project_relevance": _score_projects,
    "internship_experience": _score_internships,
    "certification_coverage": _score_certifications,
    "aptitude_communication": _score_apt_comm,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def score_fit(
    profile: dict,
    company_profile: CompanyProfile,
    weights: dict[str, float] | None = None,
) -> FitResult:
    """Score one student profile against one company profile.

    ``weights`` defaults to :data:`src.config.FIT_COMPONENTS`; pass the output
    of :func:`src.analysis.selection_vs_rejection.discriminative_weights` to
    weight by what actually separated selections at that company.
    """
    w = dict(weights or FIT_COMPONENTS)
    total = sum(w.values()) or 1.0
    w = {k: v / total for k, v in w.items()}

    components = []
    for name, scorer in SCORERS.items():
        cs = scorer(profile, company_profile)
        cs.weight = w.get(name, 0.0)
        components.append(cs)

    overall = float(sum(c.contribution for c in components))
    band = next(label for cut, label in BAND_LABELS if overall >= cut)

    notes: list[str] = []
    if not company_profile.reliable:
        notes.append(
            f"Only {company_profile.n_selected} past selection(s) on record for "
            f"{company_profile.company}; the profile is indicative rather than statistical."
        )
    missing = [c.name for c in components if "not provided" in c.detail.lower()]
    if missing:
        notes.append("Scored at a neutral 50 for: " + ", ".join(m.replace("_", " ") for m in missing))

    return FitResult(
        company=company_profile.company,
        role=company_profile.role,
        overall=_clip100(overall),
        band=band,
        components=components,
        reliable=company_profile.reliable,
        notes=notes,
    )


def rank_companies(
    profile: dict,
    profiles: dict[str, CompanyProfile],
    df: pd.DataFrame | None = None,
    data_driven: bool = False,
    top_n: int | None = None,
) -> pd.DataFrame:
    """Score a student against every company and rank the matches."""
    from src.analysis.selection_vs_rejection import discriminative_weights

    rows = []
    for key, cp in profiles.items():
        weights = None
        if data_driven and df is not None:
            weights = discriminative_weights(df, cp.company, cp.role) or None
        res = score_fit(profile, cp, weights)
        row = {
            "company": cp.company,
            "role": cp.display_role,
            "fit_score": round(res.overall, 1),
            "band": res.band,
            "selection_rate": cp.selection_rate,
            "median_package_lpa": cp.package_median,
            "reliable": cp.reliable,
        }
        for c in res.components:
            row[c.name] = round(c.score, 1)
        row["top_gap"] = res.weakest(1)[0].name.replace("_", " ") if res.components else ""
        rows.append(row)

    out = pd.DataFrame(rows).sort_values("fit_score", ascending=False).reset_index(drop=True)
    return out.head(top_n) if top_n else out


__all__ = ["score_fit", "rank_companies", "FitResult", "ComponentScore"]
