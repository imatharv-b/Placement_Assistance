"""Project-wide paths, canonical schema and tunable constants."""
from __future__ import annotations

from pathlib import Path

import yaml

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESUME_DIR = DATA_DIR / "resumes"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

for _d in (RAW_DIR, RESUME_DIR, PROCESSED_DIR, MODEL_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SYNTHETIC_FILE = RAW_DIR / "synthetic_placements.csv"
PROCESSED_FILE = PROCESSED_DIR / "placements_clean.parquet"
MAPPING_FILE = CONFIG_DIR / "column_mapping.yaml"

# --------------------------------------------------------------------------
# Canonical schema
# --------------------------------------------------------------------------
# One row = one student's participation in one company drive.
NUMERIC_COLS = [
    "cgpa",
    "tenth_pct",
    "twelfth_pct",
    "backlogs",
    "dsa_score",
    "aptitude_score",
    "communication_score",
    "num_projects",
    "num_internships",
    "num_certifications",
    "package_lpa",
    "rounds_cleared",
    "batch_year",
    "drive_year",
]

TEXT_COLS = ["skills", "project_text", "github_url", "linkedin_url", "student_name"]

CATEGORICAL_COLS = ["branch", "gender", "company", "role", "drive_type", "last_round", "outcome"]

ID_COLS = ["student_id"]

CANONICAL_COLS = ID_COLS + CATEGORICAL_COLS + NUMERIC_COLS + TEXT_COLS

OUTCOMES = ["Selected", "Rejected", "Not Shortlisted"]

# Features fed to the ML placement-readiness model.
MODEL_FEATURES = [
    "cgpa",
    "tenth_pct",
    "twelfth_pct",
    "backlogs",
    "dsa_score",
    "aptitude_score",
    "communication_score",
    "num_projects",
    "num_internships",
    "num_certifications",
    "num_skills",
    "skill_breadth",
    "has_github",
]
MODEL_CATEGORICAL = ["branch"]

# --------------------------------------------------------------------------
# Company-fit scoring
# --------------------------------------------------------------------------
# Sub-components of the 0-100 Company-Fit Score and their default weights.
# `data_driven=True` in the scorer replaces these with weights derived from how
# strongly each factor separated selected from rejected candidates.
FIT_COMPONENTS = {
    "cgpa_eligibility": 0.18,
    "skill_match": 0.26,
    "dsa_readiness": 0.20,
    "project_relevance": 0.14,
    "internship_experience": 0.09,
    "certification_coverage": 0.06,
    "aptitude_communication": 0.07,
}

# A skill counts as "expected" by a company if this share of its selected
# candidates listed it.
SKILL_FREQUENCY_THRESHOLD = 0.30

# Minimum number of historical selected candidates before a company profile is
# considered statistically usable rather than indicative.
MIN_SELECTED_FOR_PROFILE = 8

# --------------------------------------------------------------------------
# Recommendations
# --------------------------------------------------------------------------
# Rough effort cost (in "student-weeks") used to rank recommendations by
# impact-per-effort rather than raw impact.
EFFORT_WEEKS = {
    "dsa": 10.0,
    "skill": 4.0,
    "project": 6.0,
    "internship": 12.0,
    "certification": 3.0,
    "aptitude": 4.0,
    "communication": 6.0,
    "cgpa": 20.0,
}


def load_mapping() -> dict:
    """Read config/column_mapping.yaml."""
    with open(MAPPING_FILE, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


RANDOM_STATE = 42
