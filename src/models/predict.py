"""Load trained models and score student profiles."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from joblib import load

from src.config import MODEL_DIR


class ModelBundle:
    """Wrapper around a saved model with the metadata needed to score dicts."""

    def __init__(self, blob: dict):
        self.pipeline = blob["pipeline"]
        self.calibrated = blob.get("calibrated") or blob["pipeline"]
        self.numeric_features: list[str] = blob["numeric_features"]
        self.categorical_features: list[str] = blob["categorical_features"]
        self.name: str = blob["name"]
        self.target: str = blob["target"]
        self.metrics: dict = blob.get("metrics", {})
        self.cv_scores: dict = blob.get("cv_scores", {})
        self.class_balance: dict = blob.get("class_balance", {})

    @property
    def features(self) -> list[str]:
        return self.numeric_features + self.categorical_features

    def frame_from_profile(self, profile: dict) -> pd.DataFrame:
        """Build a one-row model input frame from a loose profile dict."""
        from src.resume.skills_db import normalize_skill_list, skill_category

        p = dict(profile)
        skills = normalize_skill_list(p.get("skills"))
        p.setdefault("num_skills", len(skills))
        cats = {skill_category(s) for s in skills}
        p.setdefault("skill_breadth", len(cats))
        p.setdefault(
            "has_github", int("github" in str(p.get("github_url", "")).lower())
        )

        row = {}
        for f in self.numeric_features:
            v = p.get(f)
            try:
                row[f] = float(v) if v is not None and v == v else np.nan
            except (TypeError, ValueError):
                row[f] = np.nan
        for f in self.categorical_features:
            row[f] = p.get(f) or ""
        return pd.DataFrame([row])

    def predict_proba(self, profile: dict | pd.DataFrame) -> float | np.ndarray:
        X = self.frame_from_profile(profile) if isinstance(profile, dict) else profile[self.features]
        proba = self.calibrated.predict_proba(X)[:, 1]
        return float(proba[0]) if isinstance(profile, dict) else proba

    def confidence_note(self) -> str:
        auc = self.metrics.get("roc_auc", float("nan"))
        n = self.class_balance.get("n", 0)
        quality = "strong" if auc >= 0.80 else "moderate" if auc >= 0.70 else "weak"
        return (
            f"Estimated from {n:,} historical records; the model separates outcomes with "
            f"ROC-AUC {auc:.2f} ({quality}). Treat the number as a data-driven indication, "
            "not a guarantee."
        )


@lru_cache(maxsize=4)
def load_model(target: str = "readiness") -> ModelBundle:
    """Load a trained model, training it first if the file is missing."""
    path = MODEL_DIR / f"{target}_model.joblib"
    if not path.exists():
        from src.data.preprocess import load_processed
        from src.models.train import save, train

        print(f"No saved '{target}' model - training one now...")
        model = train(load_processed(), target=target, verbose=False)
        save(model)
    return ModelBundle(load(path))


def readiness_score(profile: dict) -> dict:
    """Overall placement-readiness estimate for a student profile."""
    bundle = load_model("readiness")
    p = bundle.predict_proba(profile)
    return {
        "probability": p,
        "score_100": round(p * 100, 1),
        "band": (
            "High readiness" if p >= 0.75
            else "Moderate readiness" if p >= 0.50
            else "Developing" if p >= 0.30
            else "Early stage"
        ),
        "model": bundle.name,
        "note": bundle.confidence_note(),
    }


def drive_probability(profile: dict, company: str, role: str | None = None) -> dict:
    """Estimated selection likelihood at a specific company, given shortlisting."""
    bundle = load_model("drive")
    p = dict(profile)
    p["company"] = company
    if role:
        p["role"] = role
    prob = bundle.predict_proba(p)
    return {
        "company": company,
        "role": role,
        "probability": prob,
        "score_100": round(prob * 100, 1),
        "model": bundle.name,
        "note": bundle.confidence_note()
        + " This is conditional on being shortlisted for the drive.",
    }


def batch_readiness(df: pd.DataFrame) -> pd.Series:
    """Score a whole cohort - used by the TPO dashboard."""
    bundle = load_model("readiness")
    X = df.reindex(columns=bundle.features)
    for c in bundle.categorical_features:
        X[c] = X[c].fillna("")
    return pd.Series(bundle.calibrated.predict_proba(X)[:, 1], index=df.index, name="readiness")


__all__ = ["load_model", "readiness_score", "drive_probability", "batch_readiness", "ModelBundle"]
