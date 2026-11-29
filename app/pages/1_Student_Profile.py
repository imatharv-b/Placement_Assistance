"""Student profile: resume upload, manual entry, readiness score and explanations."""
from __future__ import annotations

import tempfile
from pathlib import Path

import plotly.express as px
import streamlit as st

from common import (
    EMPTY_PROFILE,
    get_data,
    get_profile,
    page_setup,
    profile_sidebar_io,
    save_snapshot,
    score_banner,
    set_profile,
)

from src.models.explain import explain_profile, explanation_frame, narrate
from src.models.predict import readiness_score
from src.resume.parser import parse_resume
from src.resume.skills_db import ALL_SKILLS, categorize

page_setup("Student Profile", "👤")

df = get_data()
profile = get_profile()
branches = sorted(b for b in df["branch"].dropna().unique() if str(b).strip())

# ---------------------------------------------------------------------------
# Resume upload
# ---------------------------------------------------------------------------
st.subheader("1. Upload your resume (optional)")
st.caption(
    "The parser fills the form below automatically. Everything it extracts stays editable - "
    "check it before scoring, since resume layouts vary and no parser is perfect."
)

uploaded = st.file_uploader("Resume file", type=["pdf", "docx", "txt", "md"], label_visibility="collapsed")

if uploaded is not None and st.button("Parse resume", type="primary"):
    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = tmp.name
    try:
        parsed = parse_resume(tmp_path)
    except Exception as exc:
        st.error(f"Could not read that file: {exc}")
    else:
        extracted = parsed.to_profile()
        merged = dict(profile)
        for key, value in extracted.items():
            # Never overwrite an existing value with a blank extraction.
            if value not in (None, "", [], 0) or key not in merged:
                merged[key] = value
        merged["skills"] = parsed.skills or merged.get("skills", [])
        set_profile(merged)
        profile = merged

        st.success(f"Parsed **{uploaded.name}** - {parsed.completeness():.0%} of key fields found.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Skills", len(parsed.skills))
        c2.metric("Projects", parsed.num_projects)
        c3.metric("Internships", parsed.num_internships)
        c4.metric("Certifications", parsed.num_certifications)

        for w in parsed.warnings:
            st.warning(w, icon="⚠️")

        with st.expander("What the parser extracted"):
            st.write("**Sections detected:**", ", ".join(parsed.sections_found) or "none")
            if parsed.evidence:
                st.write("**Evidence:**", parsed.evidence)
            for p in parsed.projects:
                st.markdown(f"- **{p['title']}** — {', '.join(p['skills']) or 'no technologies detected'}")
            for i in parsed.internships:
                st.markdown(f"- *{i['title']}* ({i['duration'] or 'duration not found'})")

    Path(tmp_path).unlink(missing_ok=True)

st.divider()

# ---------------------------------------------------------------------------
# Profile form
# ---------------------------------------------------------------------------
st.subheader("2. Confirm your details")

with st.form("profile_form"):
    a, b, c = st.columns(3)
    with a:
        name = st.text_input("Name", profile.get("student_name", ""))
        branch_val = profile.get("branch") or branches[0]
        branch = st.selectbox("Branch", branches, index=branches.index(branch_val) if branch_val in branches else 0)
        cgpa = st.number_input("CGPA (out of 10)", 0.0, 10.0, float(profile.get("cgpa") or 7.5), 0.01)
        backlogs = st.number_input("Active backlogs", 0, 20, int(profile.get("backlogs") or 0))
    with b:
        tenth = st.number_input("10th %", 0.0, 100.0, float(profile.get("tenth_pct") or 80.0), 0.1)
        twelfth = st.number_input("12th / Diploma %", 0.0, 100.0, float(profile.get("twelfth_pct") or 75.0), 0.1)
        projects = st.number_input("Projects", 0, 30, int(profile.get("num_projects") or 0))
        internships = st.number_input("Internships", 0, 15, int(profile.get("num_internships") or 0))
    with c:
        certifications = st.number_input("Certifications", 0, 40, int(profile.get("num_certifications") or 0))
        dsa = st.slider("DSA proficiency (0-100)", 0, 100, int(profile.get("dsa_score") or 50))
        aptitude = st.slider("Aptitude (0-100)", 0, 100, int(profile.get("aptitude_score") or 60))
        communication = st.slider("Communication (0-100)", 0, 100, int(profile.get("communication_score") or 60))

    skills = st.multiselect(
        "Technical skills", ALL_SKILLS, default=[s for s in profile.get("skills", []) if s in ALL_SKILLS]
    )
    project_text = st.text_area(
        "Project descriptions",
        profile.get("project_text", ""),
        help="Used to judge how relevant your projects are to each company's technology stack.",
        height=90,
    )
    github = st.text_input("GitHub URL", profile.get("github_url", ""))

    saved = st.form_submit_button("Save profile", type="primary")

if saved:
    set_profile(
        {
            "student_name": name,
            "branch": branch,
            "cgpa": cgpa,
            "tenth_pct": tenth,
            "twelfth_pct": twelfth,
            "backlogs": backlogs,
            "dsa_score": dsa,
            "aptitude_score": aptitude,
            "communication_score": communication,
            "num_projects": projects,
            "num_internships": internships,
            "num_certifications": certifications,
            "skills": skills,
            "project_text": project_text,
            "github_url": github,
            "linkedin_url": profile.get("linkedin_url", ""),
        }
    )
    profile = get_profile()
    st.success("Profile saved.")

# ---------------------------------------------------------------------------
# Readiness + explanations
# ---------------------------------------------------------------------------
if profile.get("skills"):
    st.divider()
    st.subheader("3. Placement readiness")

    result = readiness_score(profile)
    left, right = st.columns([1, 2])

    with left:
        score_banner(result["score_100"], result["band"], f"Model: {result['model'].replace('_', ' ')}")
        st.caption(result["note"])
        if st.button("Save this as a progress snapshot"):
            save_snapshot(f"Snapshot {len(st.session_state.get('profile_history', [])) + 1}")
            st.success("Snapshot saved - compare it on the What-If page.")

    with right:
        st.markdown("**Why your estimate looks like this**")
        explanations = explain_profile(profile, "readiness")
        frame = explanation_frame(explanations)
        fig = px.bar(
            frame.sort_values("impact"),
            x="impact",
            y="factor",
            orientation="h",
            color="effect",
            color_discrete_map={"helping": "#2da44e", "hurting": "#cf222e"},
            labels={"impact": "Contribution to the estimate (SHAP)", "factor": ""},
            height=320,
        )
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), showlegend=True, legend_title="")
        st.plotly_chart(fig, width="stretch")
        for line in narrate(explanations, 3):
            st.markdown(f"- {line}")

    with st.expander("Your skills by category"):
        grouped = categorize(profile["skills"])
        for cat, items in sorted(grouped.items()):
            st.markdown(f"**{cat.replace('_', ' ').title()}** — {', '.join(items)}")

    st.divider()
    st.page_link("pages/3_Company_Fit_and_Gaps.py", label="Next: score yourself against a company", icon="🎯")
else:
    st.info("Add at least one skill and save your profile to see your readiness estimate.")

with st.sidebar:
    if st.button("Reset profile"):
        set_profile(dict(EMPTY_PROFILE))
        st.rerun()

profile_sidebar_io()
