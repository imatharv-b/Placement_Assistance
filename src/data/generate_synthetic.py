"""Synthetic placement dataset generator.

Stands in for the real TPO sheet so every downstream module is testable today.
The data is *not* random noise: outcomes are driven by a latent fit score built
from company-specific skill and score preferences, so the ML model, the
company-fit engine and the selection-vs-rejection analysis all have genuine
signal to find. Swap in the real file via config/column_mapping.yaml and
nothing downstream changes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import RANDOM_STATE, SYNTHETIC_FILE
from src.resume.skills_db import SKILL_TAXONOMY

# ---------------------------------------------------------------------------
# Company archetypes
# ---------------------------------------------------------------------------
# selectivity = share of applicants who end up selected (roughly)
COMPANIES = [
    # name,            role,                     cgpa_cut, pkg,  selectivity, focus categories,                     weights
    ("Nexora Systems",  "Software Engineer",        8.0, 22.0, 0.10, ["core_cs", "programming", "web_backend"],        dict(dsa=0.45, skill=0.25, cgpa=0.15, apt=0.10, comm=0.05)),
    ("Quantiva Labs",   "Data Scientist",           8.2, 20.0, 0.09, ["ml_ai", "data_science", "programming"],         dict(dsa=0.25, skill=0.40, cgpa=0.15, apt=0.15, comm=0.05)),
    ("Helix Cloud",     "Cloud Engineer",           7.5, 14.0, 0.14, ["cloud_devops", "programming", "core_cs"],       dict(dsa=0.25, skill=0.40, cgpa=0.15, apt=0.10, comm=0.10)),
    ("Vertex Fintech",  "Backend Developer",        7.8, 16.0, 0.12, ["web_backend", "databases", "core_cs"],          dict(dsa=0.35, skill=0.30, cgpa=0.15, apt=0.10, comm=0.10)),
    ("Orbit Analytics", "Data Analyst",             7.0, 9.0,  0.20, ["data_science", "databases"],                    dict(dsa=0.15, skill=0.35, cgpa=0.20, apt=0.20, comm=0.10)),
    ("Sentinel Secure", "Security Analyst",         7.2, 12.0, 0.15, ["cybersecurity", "core_cs", "cloud_devops"],     dict(dsa=0.20, skill=0.40, cgpa=0.15, apt=0.15, comm=0.10)),
    ("Larkspur Tech",   "Full Stack Developer",     7.0, 10.0, 0.22, ["web_frontend", "web_backend", "databases"],     dict(dsa=0.25, skill=0.40, cgpa=0.10, apt=0.15, comm=0.10)),
    ("Grid Infotech",   "Software Engineer Trainee",6.5, 4.5,  0.42, ["programming", "core_cs"],                       dict(dsa=0.20, skill=0.20, cgpa=0.25, apt=0.25, comm=0.10)),
    ("Meridian Consult","Associate Consultant",     6.5, 6.0,  0.35, ["data_science", "tools", "soft_skills"],         dict(dsa=0.10, skill=0.20, cgpa=0.25, apt=0.25, comm=0.20)),
    ("Bluepeak Digital","Frontend Developer",       6.8, 8.0,  0.25, ["web_frontend", "tools"],                        dict(dsa=0.20, skill=0.45, cgpa=0.10, apt=0.10, comm=0.15)),
    ("Ironwood Auto",   "Embedded Engineer",        7.0, 7.5,  0.20, ["programming", "core_cs"],                       dict(dsa=0.30, skill=0.30, cgpa=0.20, apt=0.15, comm=0.05)),
    ("Cirrus Mobility", "Android Developer",        6.8, 9.5,  0.22, ["mobile", "programming"],                        dict(dsa=0.25, skill=0.40, cgpa=0.10, apt=0.15, comm=0.10)),
    ("Astra Products",  "Product Engineer",         8.5, 28.0, 0.07, ["core_cs", "programming", "ml_ai"],              dict(dsa=0.50, skill=0.20, cgpa=0.15, apt=0.10, comm=0.05)),
    ("Trinity Services","Systems Engineer",         6.0, 3.6,  0.55, ["programming", "tools"],                         dict(dsa=0.10, skill=0.15, cgpa=0.35, apt=0.30, comm=0.10)),
]

BRANCHES = {
    "Computer Engineering": 0.30,
    "Information Technology": 0.22,
    "AI & Data Science": 0.16,
    "Electronics & Telecom": 0.14,
    "Electrical": 0.08,
    "Mechanical": 0.07,
    "Civil": 0.03,
}

# Branch bias towards skill categories (multiplier on sampling probability).
BRANCH_AFFINITY = {
    "Computer Engineering": {"programming": 1.4, "core_cs": 1.5, "web_backend": 1.3, "web_frontend": 1.2},
    "Information Technology": {"web_frontend": 1.4, "web_backend": 1.3, "cloud_devops": 1.3, "databases": 1.3},
    "AI & Data Science": {"ml_ai": 2.0, "data_science": 1.9, "programming": 1.2},
    "Electronics & Telecom": {"programming": 1.0, "mobile": 1.2, "core_cs": 0.9},
    "Electrical": {"programming": 0.8, "tools": 1.1},
    "Mechanical": {"programming": 0.6, "data_science": 0.8, "tools": 1.0},
    "Civil": {"programming": 0.4, "tools": 1.0},
}

BATCH_YEARS = [2021, 2022, 2023, 2024, 2025]

# Year-on-year drift in demand, feeding the "emerging trends" analysis.
YEAR_TREND = {
    "ml_ai": {2021: 0.7, 2022: 0.9, 2023: 1.15, 2024: 1.45, 2025: 1.8},
    "cloud_devops": {2021: 0.8, 2022: 0.95, 2023: 1.1, 2024: 1.3, 2025: 1.5},
    "cybersecurity": {2021: 0.7, 2022: 0.85, 2023: 1.0, 2024: 1.25, 2025: 1.45},
    "data_science": {2021: 0.9, 2022: 1.0, 2023: 1.1, 2024: 1.2, 2025: 1.35},
    "web_frontend": {2021: 1.2, 2022: 1.15, 2023: 1.05, 2024: 0.95, 2025: 0.9},
    "mobile": {2021: 1.1, 2022: 1.05, 2023: 1.0, 2024: 0.95, 2025: 0.9},
}

ROUND_ORDER = [
    "Resume Shortlist",
    "Online Assessment",
    "Technical Round 1",
    "Technical Round 2",
    "HR Round",
]

CERT_POOL = [
    "AWS Certified Cloud Practitioner", "Azure Fundamentals AZ-900", "Google Data Analytics",
    "Coursera Machine Learning", "NPTEL DBMS", "NPTEL Data Structures", "CCNA",
    "Certified Ethical Hacker", "Meta Front-End Developer", "Oracle Java SE",
    "Deep Learning Specialization", "Tableau Desktop Specialist",
]

PROJECT_TEMPLATES = {
    "ml_ai": ["Movie recommendation engine using {s}", "Fake news detection with {s}", "Crop yield prediction using {s}"],
    "data_science": ["Sales forecasting dashboard built with {s}", "Customer churn analysis using {s}"],
    "web_frontend": ["Portfolio website built in {s}", "E-commerce storefront using {s}"],
    "web_backend": ["REST API for inventory management using {s}", "Blogging platform backend in {s}"],
    "cloud_devops": ["CI/CD pipeline for a microservice using {s}", "Containerised deployment with {s}"],
    "cybersecurity": ["Network intrusion detection system using {s}", "Vulnerability scanner built with {s}"],
    "mobile": ["Expense tracker Android app using {s}", "Fitness tracking app built with {s}"],
    "databases": ["Library management system with {s}", "Hospital records database using {s}"],
    "programming": ["Multithreaded chat application in {s}", "Compiler for a toy language in {s}"],
    "core_cs": ["Custom memory allocator ({s})", "Distributed key-value store ({s})"],
}


# Skills almost every engineering student lists, with the probability of
# listing them. Without these, sampling uniformly from the taxonomy produces
# unrealistically scattered resumes where no skill is common enough to be a
# recognisable company requirement.
FOUNDATION = {
    "Data Structures & Algorithms": 0.88,
    "Git": 0.80,
    "OOPS": 0.72,
    "SQL": 0.70,
    "DBMS": 0.62,
    "Operating Systems": 0.50,
    "Computer Networks": 0.45,
    "Communication": 0.40,
    "Teamwork": 0.35,
}
CORE_LANGUAGES = ["Python", "Java", "C++", "C", "JavaScript"]


def _sample_skills(rng: np.random.Generator, branch: str, batch: int, strength: float) -> list[str]:
    """Pick a plausible, *concentrated* skill set for one student.

    Real students specialise: a foundation of core CS plus depth in one or two
    areas. Sampling that way is what makes company-level skill expectations
    emerge from the data at all.
    """
    skills: set[str] = set()

    # 1. Foundation - more likely the stronger the student.
    for skill, p in FOUNDATION.items():
        if rng.random() < p * (0.55 + 0.55 * strength):
            skills.add(skill)

    # 2. One or two programming languages.
    n_lang = 1 + int(rng.random() < 0.35 + 0.4 * strength)
    lang_w = np.asarray([1.6 if branch in ("AI & Data Science",) and l == "Python" else 1.0 for l in CORE_LANGUAGES])
    lang_w /= lang_w.sum()
    skills.update(rng.choice(CORE_LANGUAGES, size=n_lang, replace=False, p=lang_w).tolist())

    # 3. One or two focus areas, chosen by branch affinity and year trend.
    specialisable = [c for c in SKILL_TAXONOMY if c not in ("soft_skills", "core_cs", "programming")]
    focus_w = np.asarray(
        [
            BRANCH_AFFINITY.get(branch, {}).get(c, 0.6) * YEAR_TREND.get(c, {}).get(batch, 1.0)
            for c in specialisable
        ]
    )
    focus_w /= focus_w.sum()
    n_focus = 1 + int(rng.random() < 0.30 + 0.45 * strength)
    focus = rng.choice(specialisable, size=n_focus, replace=False, p=focus_w).tolist()

    # 4. Depth inside the focus areas.
    for cat in focus:
        pool = list(SKILL_TAXONOMY[cat])
        depth = int(np.clip(rng.normal(2.5 + 3.5 * strength, 1.3), 1, len(pool)))
        skills.update(rng.choice(pool, size=depth, replace=False).tolist())

    # 5. A little breadth outside the focus areas.
    if rng.random() < 0.3 + 0.5 * strength:
        other = [s for c in specialisable if c not in focus for s in SKILL_TAXONOMY[c]]
        skills.update(rng.choice(other, size=int(rng.integers(1, 4)), replace=False).tolist())

    return sorted(skills)


def _make_projects(rng: np.random.Generator, skills: list[str], n: int) -> str:
    from src.resume.skills_db import skill_category

    if n == 0 or not skills:
        return ""
    out = []
    for _ in range(n):
        s = str(rng.choice(skills))
        cat = skill_category(s)
        templates = PROJECT_TEMPLATES.get(cat) or PROJECT_TEMPLATES["programming"]
        out.append(str(rng.choice(templates)).format(s=s))
    return " | ".join(out)


def generate(n_students: int = 1400, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Build the synthetic student x drive table."""
    rng = np.random.default_rng(seed)

    branches = list(BRANCHES)
    branch_p = np.asarray(list(BRANCHES.values()))
    branch_p /= branch_p.sum()

    students = []
    for i in range(n_students):
        branch = str(rng.choice(branches, p=branch_p))
        batch = int(rng.choice(BATCH_YEARS))

        # latent ability drives everything else, so features stay correlated
        # the way they are in real cohorts.
        ability = float(np.clip(rng.beta(2.2, 2.2), 0.02, 0.98))

        cgpa = float(np.clip(rng.normal(6.4 + 2.8 * ability, 0.45), 4.5, 10.0))
        dsa = float(np.clip(rng.normal(15 + 80 * ability, 14), 0, 100))
        apt = float(np.clip(rng.normal(25 + 65 * ability, 15), 0, 100))
        comm = float(np.clip(rng.normal(35 + 50 * ability, 16), 0, 100))
        n_proj = int(np.clip(rng.poisson(0.6 + 3.4 * ability), 0, 9))
        n_intern = int(np.clip(rng.poisson(0.15 + 1.5 * ability), 0, 4))
        n_cert = int(np.clip(rng.poisson(0.4 + 3.0 * ability), 0, 10))
        backlogs = int(rng.poisson(max(0.0, 1.6 - 1.8 * ability)))

        skills = _sample_skills(rng, branch, batch, ability)
        certs = rng.choice(CERT_POOL, size=min(n_cert, len(CERT_POOL)), replace=False).tolist()

        students.append(
            dict(
                student_id=f"S{batch}{i:04d}",
                student_name=f"Student {i:04d}",
                branch=branch,
                batch_year=batch,
                gender=str(rng.choice(["Male", "Female"], p=[0.62, 0.38])),
                cgpa=round(cgpa, 2),
                tenth_pct=round(float(np.clip(rng.normal(72 + 18 * ability, 7), 40, 99)), 2),
                twelfth_pct=round(float(np.clip(rng.normal(66 + 22 * ability, 8), 38, 99)), 2),
                backlogs=backlogs,
                dsa_score=round(dsa, 1),
                aptitude_score=round(apt, 1),
                communication_score=round(comm, 1),
                num_projects=n_proj,
                num_internships=n_intern,
                num_certifications=len(certs),
                skills="|".join(skills),
                certifications="|".join(certs),
                project_text=_make_projects(rng, skills, n_proj),
                github_url=f"https://github.com/student{i:04d}" if rng.random() < 0.35 + 0.5 * ability else "",
                linkedin_url=f"https://linkedin.com/in/student{i:04d}" if rng.random() < 0.55 + 0.4 * ability else "",
                _ability=ability,
            )
        )

    students_df = pd.DataFrame(students)

    # ----------------------------------------------------------------- drives
    rows = []
    for _, st in students_df.iterrows():
        skill_set = set(str(st["skills"]).split("|"))
        # stronger students apply to more companies
        n_apply = int(np.clip(rng.normal(4 + 4 * st["_ability"], 1.8), 1, 10))
        picks = rng.choice(len(COMPANIES), size=n_apply, replace=False)

        for ci in picks:
            name, role, cgpa_cut, pkg, selectivity, focus, w = COMPANIES[ci]

            company_skills: set[str] = set()
            for cat in focus:
                company_skills |= set(SKILL_TAXONOMY[cat])
            overlap = len(skill_set & company_skills) / max(1, min(len(company_skills), 12))
            skill_fit = float(np.clip(overlap, 0, 1))

            cgpa_fit = float(np.clip((st["cgpa"] - cgpa_cut + 1.0) / 2.0, 0, 1))
            latent = (
                w["dsa"] * (st["dsa_score"] / 100)
                + w["skill"] * skill_fit
                + w["cgpa"] * cgpa_fit
                + w["apt"] * (st["aptitude_score"] / 100)
                + w["comm"] * (st["communication_score"] / 100)
            )
            latent += 0.05 * min(st["num_projects"], 4) / 4
            latent += 0.06 * min(st["num_internships"], 2) / 2
            latent += 0.02 * min(st["num_certifications"], 5) / 5
            latent -= 0.05 * min(st["backlogs"], 3)
            latent += rng.normal(0, 0.09)  # interview-day variance

            hard_fail = st["cgpa"] < cgpa_cut - 0.5 or st["backlogs"] >= 3

            rows.append(
                dict(
                    student_id=st["student_id"],
                    student_name=st["student_name"],
                    branch=st["branch"],
                    batch_year=st["batch_year"],
                    gender=st["gender"],
                    cgpa=st["cgpa"],
                    tenth_pct=st["tenth_pct"],
                    twelfth_pct=st["twelfth_pct"],
                    backlogs=st["backlogs"],
                    dsa_score=st["dsa_score"],
                    aptitude_score=st["aptitude_score"],
                    communication_score=st["communication_score"],
                    num_projects=st["num_projects"],
                    num_internships=st["num_internships"],
                    num_certifications=st["num_certifications"],
                    skills=st["skills"],
                    certifications=st["certifications"],
                    project_text=st["project_text"],
                    github_url=st["github_url"],
                    linkedin_url=st["linkedin_url"],
                    company=name,
                    role=role,
                    drive_year=int(st["batch_year"]),
                    drive_type="Placement" if rng.random() > 0.22 else "Internship",
                    package_lpa=round(pkg, 2),
                    _latent=latent,
                    _hard_fail=hard_fail,
                    _skill_fit=skill_fit,
                    _cgpa_fit=cgpa_fit,
                    _selectivity=selectivity,
                )
            )

    df = pd.DataFrame(rows)
    df = _assign_outcomes(df, rng)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _assign_outcomes(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Convert latent fit into outcomes using each company's *empirical* cutoff.

    Calibrating against the observed latent distribution (rather than an assumed
    one) is what keeps each company's selection rate close to its intended
    selectivity, and keeps the overall rate realistic.
    """
    df = df.copy()
    df["outcome"] = "Rejected"
    df["last_round"] = ""
    df["rounds_cleared"] = 0

    df.loc[df["_hard_fail"], ["outcome", "last_round"]] = ["Not Shortlisted", "Resume Shortlist"]

    for company, grp in df.groupby("company"):
        eligible = grp[~grp["_hard_fail"]]
        if eligible.empty:
            continue
        selectivity = float(eligible["_selectivity"].iloc[0])
        cutoff = float(np.quantile(eligible["_latent"], 1 - selectivity))
        won = eligible.index[eligible["_latent"] >= cutoff]
        df.loc[won, ["outcome", "last_round"]] = ["Selected", "Offer"]
        df.loc[won, "rounds_cleared"] = len(ROUND_ORDER)

    # Round-wise elimination for the rejected: they drop out where they are weakest.
    rejected = df.index[df["outcome"] == "Rejected"]
    weakness = pd.DataFrame(
        {
            "Resume Shortlist": 1 - df.loc[rejected, "_cgpa_fit"],
            "Online Assessment": 1 - df.loc[rejected, "aptitude_score"] / 100,
            "Technical Round 1": 1 - df.loc[rejected, "dsa_score"] / 100,
            "Technical Round 2": 1 - df.loc[rejected, "_skill_fit"],
            "HR Round": 1 - df.loc[rejected, "communication_score"] / 100,
        }
    )
    probs = (weakness.clip(lower=0) ** 2 + 0.05).to_numpy()
    probs /= probs.sum(axis=1, keepdims=True)
    keys = list(weakness.columns)
    picks = [keys[rng.choice(len(keys), p=p)] for p in probs]
    df.loc[rejected, "last_round"] = picks
    df.loc[rejected, "rounds_cleared"] = [keys.index(k) for k in picks]

    # Package is only meaningful for candidates who received an offer.
    noise = rng.normal(1.0, 0.12, len(df)).clip(0.7, 1.5)
    df["package_lpa"] = (df["package_lpa"] * noise).round(2)
    df.loc[df["outcome"] != "Selected", "package_lpa"] = np.nan

    return df.drop(columns=[c for c in df.columns if c.startswith("_")])


def main() -> None:
    df = generate()
    SYNTHETIC_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SYNTHETIC_FILE, index=False)
    sel = (df["outcome"] == "Selected").mean()
    print(f"Wrote {len(df):,} drive records for {df.student_id.nunique():,} students -> {SYNTHETIC_FILE}")
    print(f"Overall selection rate: {sel:.1%}")
    print(df["outcome"].value_counts().to_string())


if __name__ == "__main__":
    main()
