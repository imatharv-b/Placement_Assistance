"""Explainable AI layer.

Global explanations (what drives placement outcomes across the cohort) and
local explanations (why *this* student got *this* score). SHAP is used where
the model supports it, with a permutation-importance fallback so the platform
never silently loses its explanations if SHAP is unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import RANDOM_STATE
from src.models.predict import ModelBundle, load_model

PRETTY = {
    "cgpa": "CGPA",
    "tenth_pct": "10th %",
    "twelfth_pct": "12th %",
    "backlogs": "Active backlogs",
    "dsa_score": "DSA proficiency",
    "aptitude_score": "Aptitude score",
    "communication_score": "Communication score",
    "num_projects": "Number of projects",
    "num_internships": "Internships",
    "num_certifications": "Certifications",
    "num_skills": "Number of skills",
    "skill_breadth": "Skill breadth (categories)",
    "has_github": "GitHub profile present",
}


CATEGORICAL_COLUMNS = ("branch", "company", "role")


def prettify(name: str) -> str:
    """Human-readable label for a transformed feature name.

    ColumnTransformer prefixes columns with the *transformer* name ("num__",
    "cat__"), not a semantic category - so "num__aptitude_score" is simply the
    aptitude score, while "cat__branch_Mechanical" is a one-hot indicator.
    """
    if name in PRETTY:
        return PRETTY[name]

    if "__" in name:
        prefix, rest = name.split("__", 1)
        if prefix == "cat":
            for col in CATEGORICAL_COLUMNS:
                if rest.startswith(col + "_"):
                    return f"{col.title()}: {rest[len(col) + 1:]}"
            return rest.replace("_", " ").title()
        return PRETTY.get(rest, rest.replace("_", " ").title())

    return PRETTY.get(name, name.replace("_", " ").title())


def base_feature(name: str) -> str:
    """Strip the transformer prefix to recover the original column name."""
    rest = name.split("__", 1)[-1]
    if name.startswith("cat__"):
        for col in CATEGORICAL_COLUMNS:
            if rest.startswith(col + "_"):
                return col
    return rest


@dataclass
class Explanation:
    """One factor's contribution to a prediction."""

    feature: str
    label: str
    value: float | str
    impact: float          # signed: >0 pushes towards selection

    @property
    def direction(self) -> str:
        return "helping" if self.impact > 0 else "hurting"


def _feature_names(bundle: ModelBundle) -> list[str]:
    prep = bundle.pipeline.named_steps["prep"]
    try:
        return list(prep.get_feature_names_out())
    except Exception:                     # pragma: no cover
        return bundle.features


def _transform(bundle: ModelBundle, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(bundle.pipeline.named_steps["prep"].transform(X))


@lru_cache(maxsize=4)
def _background(target: str) -> np.ndarray:
    """A transformed sample of training data, used as the SHAP reference.

    Linear SHAP measures each feature against a baseline. Passing the row being
    explained as its own baseline yields all-zero attributions, so local
    explanations need a real cohort sample here.
    """
    from src.data.preprocess import load_processed

    bundle = load_model(target)
    df = load_processed()
    if target == "readiness":
        from src.data.preprocess import student_table

        data = student_table(df)
    else:
        data = df[df["was_shortlisted"] == 1]

    X = data.reindex(columns=bundle.features)
    for c in bundle.categorical_features:
        X[c] = X[c].fillna("")
    return _transform(bundle, X.sample(min(500, len(X)), random_state=RANDOM_STATE))


def _shap_values(bundle: ModelBundle, Xt: np.ndarray, background: np.ndarray | None = None):
    """SHAP values for the positive class, or ``None`` if unavailable."""
    try:
        import shap
    except ImportError:
        return None

    clf = bundle.pipeline.named_steps["clf"]
    try:
        if clf.__class__.__name__ in {
            "RandomForestClassifier", "GradientBoostingClassifier", "DecisionTreeClassifier"
        }:
            explainer = shap.TreeExplainer(clf)
            vals = explainer.shap_values(Xt)
        else:
            bg = background
            if bg is None or len(bg) < 2:
                bg = Xt if len(Xt) > 1 else _background(bundle.target)
            explainer = shap.LinearExplainer(clf, bg)
            vals = explainer.shap_values(Xt)

        vals = np.asarray(vals)
        if vals.ndim == 3:                       # (n, features, classes)
            vals = vals[:, :, -1] if vals.shape[-1] == 2 else vals[:, :, 0]
        elif vals.ndim == 1:
            vals = vals.reshape(1, -1)
        return vals
    except Exception:
        return None


def global_importance(target: str = "readiness", df: pd.DataFrame | None = None, top_n: int = 15) -> pd.DataFrame:
    """Which factors drive outcomes across the whole cohort."""
    bundle = load_model(target)
    if df is None:
        from src.data.preprocess import load_processed

        df = load_processed()

    if target == "readiness":
        from src.data.preprocess import student_table

        data = student_table(df)
        y = data["ever_placed"].astype(int)
    else:
        data = df[df["was_shortlisted"] == 1]
        y = data["is_selected"].astype(int)

    X = data.reindex(columns=bundle.features)
    for c in bundle.categorical_features:
        X[c] = X[c].fillna("")

    sample = X.sample(min(600, len(X)), random_state=RANDOM_STATE)
    Xt = _transform(bundle, sample)
    names = _feature_names(bundle)

    vals = _shap_values(bundle, Xt)
    if vals is not None and vals.shape[1] == len(names):
        imp = np.abs(vals).mean(axis=0)
        method = "SHAP (mean |value|)"
    else:
        r = permutation_importance(
            bundle.pipeline, X, y, n_repeats=5, random_state=RANDOM_STATE, scoring="roc_auc", n_jobs=-1
        )
        imp = r.importances_mean
        names = bundle.features
        method = "Permutation importance (ROC-AUC drop)"

    out = pd.DataFrame({"feature": names, "importance": imp})
    out["label"] = out["feature"].map(prettify)
    out = out.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
    out.attrs["method"] = method
    return out


def explain_profile(profile: dict, target: str = "readiness", top_n: int = 8) -> list[Explanation]:
    """Why this student's score is what it is."""
    bundle = load_model(target)
    X = bundle.frame_from_profile(profile)
    Xt = _transform(bundle, X)
    names = _feature_names(bundle)

    vals = _shap_values(bundle, Xt, background=_background(target))
    if vals is None or vals.shape[1] != len(names):
        # Fallback: perturb one feature at a time towards the cohort median and
        # see how much the prediction moves.
        return _sensitivity_explanations(bundle, profile, top_n)

    raw = X.iloc[0]
    contributions = vals[0]
    order = np.argsort(-np.abs(contributions))[:top_n]

    out: list[Explanation] = []
    for i in order:
        name = names[i]
        value = raw.get(base_feature(name), "")
        if isinstance(value, str):
            shown: float | str = value or "n/a"
        else:
            shown = round(float(value), 2) if value == value else "not provided"
        out.append(
            Explanation(feature=name, label=prettify(name), value=shown, impact=float(contributions[i]))
        )
    return out


def _sensitivity_explanations(bundle: ModelBundle, profile: dict, top_n: int) -> list[Explanation]:
    base_p = bundle.predict_proba(profile)
    out: list[Explanation] = []
    for f in bundle.numeric_features:
        v = profile.get(f)
        if v is None:
            continue
        probe = dict(profile)
        try:
            probe[f] = float(v) * 0.9
        except (TypeError, ValueError):
            continue
        delta = base_p - bundle.predict_proba(probe)
        out.append(Explanation(f, prettify(f), round(float(v), 2), float(delta)))
    out.sort(key=lambda e: -abs(e.impact))
    return out[:top_n]


def explanation_frame(explanations: list[Explanation]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"factor": e.label, "your value": e.value, "impact": round(e.impact, 4), "effect": e.direction}
            for e in explanations
        ]
    )


def narrate(explanations: list[Explanation], limit: int = 4) -> list[str]:
    """Plain-English sentences for the UI."""
    lines = []
    for e in explanations[:limit]:
        verb = "is strengthening" if e.impact > 0 else "is holding back"
        lines.append(f"{e.label} (your value: {e.value}) {verb} your estimate.")
    return lines


__all__ = ["global_importance", "explain_profile", "explanation_frame", "narrate", "Explanation", "prettify"]
