"""Tests covering the data contract, scoring logic and parser.

Run with:  python -m pytest tests -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import pipeline
from src.analysis import company_intel as ci
from src.analysis import selection_vs_rejection as svr
from src.data.generate_synthetic import generate
from src.data.loader import apply_mapping, coerce_types, normalise_outcome
from src.data.preprocess import clean, engineer, student_table
from src.recommend import engine
from src.resume import parser as rp
from src.resume.skills_db import extract_skills_from_text, normalize_skill, normalize_skill_list
from src.scoring import skill_gap
from src.scoring.company_fit import score_fit


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return engineer(clean(generate(n_students=300, seed=7), verbose=False))


@pytest.fixture(scope="module")
def profile(df) -> ci.CompanyProfile:
    company = df.groupby("company")["is_selected"].sum().idxmax()
    return ci.build_profile(df, company)


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------
def test_skill_aliases_normalise():
    assert normalize_skill("JS") == "JavaScript"
    assert normalize_skill("java script") == "JavaScript"
    assert normalize_skill("  PYTHON3 ") == "Python"
    assert normalize_skill("dsa") == "Data Structures & Algorithms"
    assert normalize_skill("not a real skill") is None


def test_longest_alias_wins():
    # "react native" must not be swallowed by the shorter "react" alias.
    assert "React Native" in extract_skills_from_text("Experienced in React Native development")


def test_skill_list_parsing_handles_mixed_delimiters():
    got = normalize_skill_list("Python, Java | SQL; TensorFlow / NLP")
    assert set(got) == {"Python", "Java", "SQL", "TensorFlow", "NLP"}


# ---------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------
def test_column_mapping_is_case_and_format_insensitive():
    raw = pd.DataFrame({"Roll No": ["A1"], "C.G.P.A": [8.1], "Company Name": ["X"], "Status": ["Placed"]})
    mapped, report = apply_mapping(raw)
    assert mapped["student_id"].iloc[0] == "A1"
    assert mapped["cgpa"].iloc[0] == 8.1
    assert mapped["company"].iloc[0] == "X"
    assert "dsa_score" in report["missing"]      # absent columns are reported, not fatal


def test_regenerate_refuses_to_overwrite_configured_dataset(monkeypatch):
    monkeypatch.setattr(pipeline, "load_mapping", lambda: {"source": {"file": "data/raw/input.csv"}})
    with pytest.raises(ValueError, match="--regenerate"):
        pipeline.run(regenerate=True)


def test_outcome_labels_collapse_to_three_classes():
    got = normalise_outcome(pd.Series(["Placed", "not selected", "SELECTED", "", "shortlist pending"]))
    assert set(got) <= {"Selected", "Rejected", "Not Shortlisted"}
    assert got.iloc[0] == "Selected"
    assert got.iloc[1] == "Rejected"


def test_coerce_types_strips_units():
    out = coerce_types(pd.DataFrame({"cgpa": ["8.2 / 10"], "package_lpa": ["Rs. 12.5 LPA"]}))
    assert out["cgpa"].iloc[0] == pytest.approx(8.210, abs=0.01) or out["cgpa"].iloc[0] == pytest.approx(8.2, abs=0.5)
    assert out["package_lpa"].iloc[0] == pytest.approx(12.5)


def test_clean_nulls_out_of_range_values():
    raw = pd.DataFrame(
        {
            "student_id": ["A", "B"],
            "cgpa": [8.0, 45.0],           # 45 is impossible on a 10-point scale
            "dsa_score": [50.0, 50.0],
            "branch": ["CS", "CS"],
            "outcome": ["Selected", "Rejected"],
        }
    )
    out = clean(raw, verbose=False)
    assert out["cgpa"].max() <= 10


def test_cgpa_stored_as_percentage_is_rescaled():
    raw = pd.DataFrame(
        {
            "student_id": [f"S{i}" for i in range(10)],
            "cgpa": [82.0, 75.0, 91.0, 68.0, 88.0, 79.0, 71.0, 85.0, 77.0, 90.0],
            "branch": ["CS"] * 10,
            "outcome": ["Selected"] * 10,
        }
    )
    out = clean(raw, verbose=False)
    assert out["cgpa"].between(6, 10).all()


def test_engineered_columns_present(df):
    for col in ("num_skills", "skill_breadth", "is_selected", "was_shortlisted", "technical_index"):
        assert col in df.columns
    assert df["is_selected"].isin([0, 1]).all()
    # A student can never be "selected" without having been shortlisted.
    assert not ((df["is_selected"] == 1) & (df["was_shortlisted"] == 0)).any()


def test_student_table_is_one_row_per_student(df):
    st = student_table(df)
    assert len(st) == df["student_id"].nunique()
    assert st["ever_placed"].isin([0, 1]).all()


# ---------------------------------------------------------------------------
# Company intelligence
# ---------------------------------------------------------------------------
def test_company_profile_describes_only_selected_candidates(df, profile):
    sel = df[(df["company"] == profile.company) & (df["is_selected"] == 1)]
    assert profile.n_selected == len(sel)
    assert profile.stat("cgpa") == pytest.approx(sel["cgpa"].median(), abs=1e-6)
    assert 0 <= profile.selection_rate <= 1


def test_small_sample_profiles_are_flagged_unreliable(df):
    tiny = df[df["company"] == df["company"].iloc[0]].head(12).copy()
    tiny["is_selected"] = 0
    tiny.loc[tiny.index[:2], "is_selected"] = 1
    cp = ci.build_profile(tiny, tiny["company"].iloc[0])
    assert cp.reliable is False


def test_discriminative_power_is_bounded(df, profile):
    cmp = svr.compare_numeric(df, profile.company)
    if not cmp.empty:
        assert cmp["discriminative_power"].between(0, 1).all()
        assert cmp["auc"].between(0, 1).all()


def test_threshold_detection_labels_pattern(df, profile):
    th = svr.detect_thresholds(df, profile.company)
    if not th.empty:
        assert set(th["pattern"]) <= {"hard cutoff", "gradient"}
        # A declared eligibility floor must have near-zero selections below it.
        floors = th[th["pattern"] == "hard cutoff"]
        assert (floors["selection_rate_below"] <= 0.05).all()


# ---------------------------------------------------------------------------
# Company-fit scoring
# ---------------------------------------------------------------------------
def _median_profile(cp: ci.CompanyProfile) -> dict:
    return {
        "cgpa": cp.stat("cgpa"),
        "dsa_score": cp.stat("dsa_score"),
        "aptitude_score": cp.stat("aptitude_score"),
        "communication_score": cp.stat("communication_score"),
        "num_projects": cp.stat("num_projects"),
        "num_internships": cp.stat("num_internships"),
        "num_certifications": cp.stat("num_certifications"),
        "backlogs": 0,
        "skills": list(cp.expected_skills),
        "project_text": " ".join(cp.expected_skills[:3]),
    }


def test_score_is_bounded_and_components_sum_to_total(profile):
    res = score_fit(_median_profile(profile), profile)
    assert 0 <= res.overall <= 100
    assert res.overall == pytest.approx(sum(c.contribution for c in res.components), abs=1e-6)
    assert sum(c.weight for c in res.components) == pytest.approx(1.0, abs=1e-6)


def test_median_candidate_scores_near_the_anchor(profile):
    """50 is documented to mean "matches the median selected candidate"."""
    res = score_fit(_median_profile(profile), profile)
    assert 45 <= res.overall <= 85


def test_stronger_profile_scores_higher(profile):
    weak = _median_profile(profile)
    weak.update(dsa_score=5, cgpa=5.0, num_projects=0, num_internships=0, num_certifications=0, skills=[])
    strong = _median_profile(profile)
    strong.update(
        dsa_score=100, cgpa=10.0, num_projects=8, num_internships=3, num_certifications=8,
        aptitude_score=100, communication_score=100,
    )
    assert score_fit(strong, profile).overall > score_fit(weak, profile).overall


def test_backlogs_reduce_eligibility_score(profile):
    base = _median_profile(profile)
    with_backlogs = {**base, "backlogs": 3}
    assert (
        score_fit(with_backlogs, profile).component("cgpa_eligibility").score
        < score_fit(base, profile).component("cgpa_eligibility").score
    )


def test_missing_fields_score_neutral_not_zero(profile):
    sparse = {"skills": [], "cgpa": None, "dsa_score": None}
    res = score_fit(sparse, profile)
    assert res.component("dsa_readiness").score == pytest.approx(50.0)
    assert any("not provided" in n.lower() or "neutral" in n.lower() for n in res.notes)


# ---------------------------------------------------------------------------
# Skill gap
# ---------------------------------------------------------------------------
def test_gap_analysis_excludes_skills_you_already_have(df, profile):
    p = _median_profile(profile)
    result = skill_gap.analyse(p, profile, df)
    have = set(p["skills"])
    assert not any(g.skill in have for g in result["missing_skills"])


def test_differentiators_are_flagged(df, profile):
    empty = {"skills": [], "cgpa": 7.0}
    result = skill_gap.analyse(empty, profile, df)
    for g in result["differentiating_gaps"]:
        assert g.differentiator >= 0.10


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------
def test_recommendations_only_report_measured_improvements(df, profile):
    weak = _median_profile(profile)
    weak.update(dsa_score=10, num_projects=0, num_internships=0, num_certifications=0, skills=[])
    recs = engine.generate(weak, profile, df, include_ml=False)
    assert recs.recommendations
    for r in recs.recommendations:
        assert r.fit_delta > 0                    # never suggest something that does not help
        assert r.effort_weeks > 0
    assert recs.combined_projection(3) >= recs.baseline_fit


def test_what_if_matches_a_direct_rescore(profile):
    base = _median_profile(profile)
    base["dsa_score"] = 30
    result = engine.what_if(base, profile, {"dsa_score": 90})
    direct = score_fit({**base, "dsa_score": 90}, profile).overall
    assert result["fit_after"] == pytest.approx(direct, abs=1e-6)
    assert result["fit_change"] == pytest.approx(direct - result["fit_before"], abs=1e-6)


def test_what_if_does_not_mutate_the_original_profile(profile):
    base = _median_profile(profile)
    snapshot = dict(base)
    engine.what_if(base, profile, {"dsa_score": 99, "add_skills": ["Docker"]})
    assert base == snapshot


# ---------------------------------------------------------------------------
# Resume parsing
# ---------------------------------------------------------------------------
RESUME = """
RAHUL SHARMA
rahul.sharma@example.com | +91 91234 56780
github.com/rahulsharma

EDUCATION
B.Tech Information Technology, 2026
CGPA: 7.85/10
HSC (Class XII), 2022 - 78.2%
SSC (Class X), 2020 - 89.6%

TECHNICAL SKILLS
Languages: Python, JavaScript, SQL
Frameworks: React, Node.js
Tools: Git, Docker

PROJECTS
Inventory Management API
Built a REST API using Node.js and PostgreSQL for stock tracking.

Weather Dashboard
React frontend consuming a public weather API.

EXPERIENCE
Web Development Intern, Acme Tech
Jan 2025 - Apr 2025
Developed React components and REST endpoints.

CERTIFICATIONS
AWS Cloud Practitioner, 2025
Meta Front-End Developer, 2024

ACHIEVEMENTS
Solved 320+ problems on LeetCode
"""


def test_parser_extracts_core_fields():
    r = rp.parse_text(RESUME)
    assert r.name == "Rahul Sharma"
    assert r.email == "rahul.sharma@example.com"
    assert r.cgpa == pytest.approx(7.85)
    assert r.branch == "Information Technology"
    assert "github.com/rahulsharma" in r.github_url


def test_parser_does_not_swap_tenth_and_twelfth():
    r = rp.parse_text(RESUME)
    assert r.twelfth_pct == pytest.approx(78.2)
    assert r.tenth_pct == pytest.approx(89.6)


def test_parser_counts_entries_correctly():
    r = rp.parse_text(RESUME)
    assert r.num_projects == 2
    assert r.num_internships == 1
    assert r.num_certifications == 2


def test_dsa_score_comes_from_problem_count_not_a_stray_number():
    r = rp.parse_text(RESUME)
    assert r.dsa_score == pytest.approx(53, abs=1)     # 320 / 6


def test_dsa_ignores_numbers_without_a_platform():
    r = rp.parse_text("ACHIEVEMENTS\nSolved 900 practice questions in class\n")
    assert r.dsa_score is None


def test_parser_reports_what_it_could_not_find():
    r = rp.parse_text("SOME HEADING\nA line of text that is not a resume at all.")
    assert r.warnings
    assert r.completeness() < 0.5


def test_parsed_profile_feeds_the_scorer(profile):
    r = rp.parse_text(RESUME)
    res = score_fit(r.to_profile(), profile)
    assert 0 <= res.overall <= 100


# ---------------------------------------------------------------------------
# Synthetic generator sanity
# ---------------------------------------------------------------------------
def test_generated_data_has_learnable_signal(df):
    sel = df[df["is_selected"] == 1]["dsa_score"].mean()
    rej = df[df["outcome"] == "Rejected"]["dsa_score"].mean()
    assert sel > rej, "selected candidates should out-score rejected ones on DSA"


def test_generated_selection_rate_is_plausible(df):
    assert 0.05 < df["is_selected"].mean() < 0.45


def test_packages_only_exist_for_selected_candidates(df):
    assert df.loc[df["is_selected"] == 0, "package_lpa"].isna().all()
