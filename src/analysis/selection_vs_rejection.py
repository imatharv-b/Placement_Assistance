"""Selection vs Rejection pattern analysis.

Answers "what actually separated the students who got in from the ones who
didn't?" - which is what makes the fit score and the recommendations
explainable, rather than just listing what selected students happened to have.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.analysis.company_intel import PROFILE_NUMERIC

COMPARE_FEATURES = PROFILE_NUMERIC + ["backlogs", "tenth_pct", "twelfth_pct", "skill_breadth", "has_github"]


def _scope(df: pd.DataFrame, company: str | None, role: str | None, shortlisted_only: bool) -> pd.DataFrame:
    sub = df
    if company:
        sub = sub[sub["company"].str.casefold() == company.casefold()]
    if role:
        sub = sub[sub["role"].str.casefold() == role.casefold()]
    if shortlisted_only:
        # Comparing against students who never cleared the resume filter would
        # inflate every gap; default is to compare like with like.
        sub = sub[sub["was_shortlisted"] == 1]
    return sub


def compare_numeric(
    df: pd.DataFrame,
    company: str | None = None,
    role: str | None = None,
    shortlisted_only: bool = True,
) -> pd.DataFrame:
    """Per-feature comparison of selected vs rejected candidates.

    ``auc`` is the probability that a random selected candidate scores higher
    than a random rejected one - a clean, scale-free measure of how much that
    feature mattered for this company. ``cohens_d`` gives effect size.
    """
    sub = _scope(df, company, role, shortlisted_only)
    sel = sub[sub["is_selected"] == 1]
    rej = sub[sub["is_selected"] == 0]

    rows = []
    for f in COMPARE_FEATURES:
        if f not in sub.columns:
            continue
        a = pd.to_numeric(sel[f], errors="coerce").dropna()
        b = pd.to_numeric(rej[f], errors="coerce").dropna()
        if len(a) < 3 or len(b) < 3:
            continue

        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) or np.nan
        d = float((a.mean() - b.mean()) / pooled) if pooled == pooled and pooled > 0 else 0.0

        y = np.r_[np.ones(len(a)), np.zeros(len(b))]
        x = np.r_[a.to_numpy(), b.to_numpy()]
        try:
            auc = float(roc_auc_score(y, x))
        except ValueError:
            auc = 0.5

        rows.append(
            {
                "feature": f,
                "selected_median": float(a.median()),
                "rejected_median": float(b.median()),
                "gap": float(a.median() - b.median()),
                "cohens_d": d,
                "auc": auc,
                "discriminative_power": abs(auc - 0.5) * 2,   # 0 = useless, 1 = perfect separator
                "n_selected": int(len(a)),
                "n_rejected": int(len(b)),
            }
        )

    out = pd.DataFrame(rows)
    return out.sort_values("discriminative_power", ascending=False).reset_index(drop=True) if not out.empty else out


def compare_skills(
    df: pd.DataFrame,
    company: str | None = None,
    role: str | None = None,
    shortlisted_only: bool = True,
    min_count: int = 4,
) -> pd.DataFrame:
    """Skills over-represented among selected candidates (lift analysis)."""
    sub = _scope(df, company, role, shortlisted_only)
    sel = sub[sub["is_selected"] == 1]
    rej = sub[sub["is_selected"] == 0]
    if sel.empty or rej.empty:
        return pd.DataFrame(columns=["skill", "share_selected", "share_rejected", "lift", "difference"])

    cs: Counter[str] = Counter()
    cr: Counter[str] = Counter()
    for s in sel["skill_list"]:
        cs.update(set(s or []))
    for s in rej["skill_list"]:
        cr.update(set(s or []))

    rows = []
    for skill in set(cs) | set(cr):
        if cs[skill] + cr[skill] < min_count:
            continue
        ps = cs[skill] / len(sel)
        pr = cr[skill] / len(rej)
        rows.append(
            {
                "skill": skill,
                "share_selected": ps,
                "share_rejected": pr,
                "difference": ps - pr,
                "lift": ps / pr if pr > 0 else float("inf"),
                "count_selected": cs[skill],
                "count_rejected": cr[skill],
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values("difference", ascending=False).reset_index(drop=True)


def round_wise_elimination(
    df: pd.DataFrame, company: str | None = None, role: str | None = None
) -> pd.DataFrame:
    """Where candidates dropped out, and what was weak in each drop-out group.

    The ``weakest_factor`` column is the feature with the largest deficit
    versus selected candidates for the students eliminated at that round -
    i.e. the likely reason the round filtered them out.
    """
    sub = _scope(df, company, role, shortlisted_only=False)
    rej = sub[sub["outcome"] == "Rejected"]
    sel = sub[sub["is_selected"] == 1]
    if rej.empty:
        return pd.DataFrame()

    baseline = {f: pd.to_numeric(sel[f], errors="coerce").median() for f in COMPARE_FEATURES if f in sel.columns}
    spread = {f: (pd.to_numeric(sub[f], errors="coerce").std(ddof=0) or 1.0) for f in baseline}

    rows = []
    for rnd, grp in rej.groupby("last_round"):
        if not str(rnd).strip():
            continue
        deficits = {}
        for f, base in baseline.items():
            if f not in grp.columns or base != base:
                continue
            val = pd.to_numeric(grp[f], errors="coerce").median()
            if val != val:
                continue
            sign = -1 if f == "backlogs" else 1
            deficits[f] = sign * (base - val) / (spread[f] or 1.0)

        worst = max(deficits, key=deficits.get) if deficits else ""
        rows.append(
            {
                "round": str(rnd),
                "eliminated": len(grp),
                "share_of_rejections": len(grp) / len(rej),
                "weakest_factor": worst,
                "gap_vs_selected_sd": round(deficits.get(worst, 0.0), 2),
                "median_cgpa": float(pd.to_numeric(grp["cgpa"], errors="coerce").median()),
                "median_dsa": float(pd.to_numeric(grp["dsa_score"], errors="coerce").median()),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values("eliminated", ascending=False).reset_index(drop=True) if not out.empty else out


def detect_thresholds(
    df: pd.DataFrame,
    company: str | None = None,
    role: str | None = None,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Separate hard eligibility floors from gradual "more is better" effects.

    Two different things get reported per feature, because they mean different
    things to a student:

    * ``eligibility_floor`` - the highest value below which essentially nobody
      was ever selected. That is a gate: clear it or do not apply.
    * ``practical_threshold`` - the cut that most increases the selection rate.
      That is a target, not a gate.

    A feature with no eligibility floor is a gradient: improving it always
    helps, but there is no magic number.
    """
    sub = _scope(df, company, role, shortlisted_only=False)
    features = features or ["cgpa", "tenth_pct", "twelfth_pct", "num_projects", "dsa_score"]
    min_side = 25
    rows = []

    for f in features:
        if f not in sub.columns:
            continue
        vals = pd.to_numeric(sub[f], errors="coerce")
        ok = vals.notna()
        if ok.sum() < 60:
            continue
        y = sub.loc[ok, "is_selected"].to_numpy()
        x = vals[ok].to_numpy()

        best = None
        floor = None
        for q in np.arange(0.05, 0.85, 0.025):
            cut = float(np.quantile(x, q))
            below, above = x < cut, x >= cut
            if below.sum() < min_side or above.sum() < min_side:
                continue
            rate_below, rate_above = float(y[below].mean()), float(y[above].mean())
            jump = rate_above - rate_below

            if best is None or jump > best["jump"]:
                best = {
                    "cutoff": round(cut, 2),
                    "selection_rate_below": rate_below,
                    "selection_rate_above": rate_above,
                    "jump": float(jump),
                    "n_below": int(below.sum()),
                    "n_above": int(above.sum()),
                }
            # Highest cut that still has (near) zero selections underneath it.
            if rate_below <= 0.005 and rate_above > 0.02:
                floor = round(cut, 2)

        if best:
            rows.append(
                {
                    "feature": f,
                    "practical_threshold": best["cutoff"],
                    "eligibility_floor": floor if floor is not None else np.nan,
                    "selection_rate_below": best["selection_rate_below"],
                    "selection_rate_above": best["selection_rate_above"],
                    "jump": best["jump"],
                    "n_below": best["n_below"],
                    "n_above": best["n_above"],
                    "pattern": "hard cutoff" if floor is not None else "gradient",
                }
            )

    out = pd.DataFrame(rows)
    return out.sort_values("jump", ascending=False).reset_index(drop=True) if not out.empty else out


def strong_but_rejected(
    df: pd.DataFrame, company: str | None = None, role: str | None = None, top_pct: float = 0.25
) -> pd.DataFrame:
    """Candidates whose profile matched selected peers but were still rejected.

    These are the cases resume data cannot explain - interview performance,
    communication, availability - and they are worth surfacing honestly so the
    fit score is not read as a promise.
    """
    sub = _scope(df, company, role, shortlisted_only=True).copy()
    if sub.empty or "technical_index" not in sub.columns:
        return pd.DataFrame()

    cut = sub["technical_index"].quantile(1 - top_pct)
    strong = sub[sub["technical_index"] >= cut]
    if strong.empty:
        return pd.DataFrame()

    rejected_strong = strong[strong["is_selected"] == 0]
    cols = [
        c
        for c in ("student_id", "company", "role", "drive_year", "cgpa", "dsa_score",
                  "communication_score", "aptitude_score", "num_projects", "last_round", "technical_index")
        if c in rejected_strong.columns
    ]
    out = rejected_strong[cols].copy()
    out.attrs["share_of_strong_profiles_rejected"] = len(rejected_strong) / len(strong)
    return out.sort_values("technical_index", ascending=False).reset_index(drop=True)


def discriminative_weights(
    df: pd.DataFrame, company: str | None = None, role: str | None = None
) -> dict[str, float]:
    """Turn per-feature discriminative power into normalised scoring weights.

    Used by the Company-Fit engine when ``data_driven=True``: factors that
    actually separated selected from rejected candidates at *this* company get
    more of the score.
    """
    comp = compare_numeric(df, company, role)
    if comp.empty:
        return {}

    bucket = {
        "cgpa_eligibility": ["cgpa", "tenth_pct", "twelfth_pct", "backlogs"],
        "skill_match": ["num_skills", "skill_breadth"],
        "dsa_readiness": ["dsa_score"],
        "project_relevance": ["num_projects"],
        "internship_experience": ["num_internships"],
        "certification_coverage": ["num_certifications"],
        "aptitude_communication": ["aptitude_score", "communication_score"],
    }
    power = dict(zip(comp["feature"], comp["discriminative_power"]))
    raw = {k: float(np.mean([power.get(f, 0.0) for f in feats])) for k, feats in bucket.items()}

    total = sum(raw.values())
    if total <= 0:
        return {}
    # Floor each component so no dimension collapses to zero on small samples.
    weights = {k: 0.03 + 0.79 * v / total for k, v in raw.items()}
    s = sum(weights.values())
    return {k: v / s for k, v in weights.items()}


def full_report(df: pd.DataFrame, company: str, role: str | None = None) -> dict:
    """Everything the UI needs for one company's selection-vs-rejection view."""
    return {
        "numeric": compare_numeric(df, company, role),
        "skills": compare_skills(df, company, role),
        "rounds": round_wise_elimination(df, company, role),
        "thresholds": detect_thresholds(df, company, role),
        "strong_but_rejected": strong_but_rejected(df, company, role),
        "weights": discriminative_weights(df, company, role),
    }


__all__ = [
    "compare_numeric",
    "compare_skills",
    "round_wise_elimination",
    "detect_thresholds",
    "strong_but_rejected",
    "discriminative_weights",
    "full_report",
]
