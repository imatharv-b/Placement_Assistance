"""Placement Intelligence Platform - landing page."""
from __future__ import annotations

import streamlit as st

from common import get_data, get_profiles, page_setup, profile_is_filled

from src.analysis.company_intel import company_overview

page_setup("Placement Intelligence & Career Analytics", "🎓")

df = get_data()
profiles = get_profiles()

st.markdown(
    "**Analyze the past, understand the present, and prepare for the future.** "
    "This platform turns the college's historical placement records into company-level "
    "recruitment intelligence, a personalised readiness assessment for each student, and "
    "a prioritised plan for closing the gap."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Drive records", f"{len(df):,}")
c2.metric("Students", f"{df['student_id'].nunique():,}")
c3.metric("Companies", f"{df['company'].nunique():,}")
c4.metric("Overall selection rate", f"{df['is_selected'].mean():.1%}")

source = df.attrs.get("source_file", "")
if "synthetic" in str(source).lower():
    st.warning(
        f"**Illustrative placement records.** The active source is `{source}`. "
        "The student records and outcomes are synthetic; company metrics are for demonstration, "
        "not actual hiring history.",
        icon="⚠️",
    )
else:
    st.success(f"Running on real placement data from `{source}`.", icon="✅")

st.divider()

left, right = st.columns([3, 2])

with left:
    st.subheader("How the pieces fit together")
    st.markdown(
        """
| Stage | What happens | Where to see it |
|---|---|---|
| **1. Historical data** | Placement records are cleaned, normalised and feature-engineered | *TPO Dashboard* |
| **2. Resume parsing** | Skills, CGPA, projects, internships and certifications are extracted automatically | *Student Profile* |
| **3. Company intelligence** | A statistical profile is built from candidates each company selected | *Company Intelligence* |
| **4. Selection vs rejection** | What actually separated selected from rejected candidates | *Company Intelligence* |
| **5. Company-fit scoring** | Your profile is scored against those patterns, with a component breakdown | *Company Fit & Gaps* |
| **6. Skill-gap analysis** | Missing skills, ranked by how much they differentiated past outcomes | *Company Fit & Gaps* |
| **7. Predictive analytics** | A calibrated ML estimate of placement readiness, with SHAP explanations | *Student Profile* |
| **8. Recommendations** | Prioritised actions, each with its measured effect on your score | *Company Fit & Gaps* |
| **9. What-if & tracking** | Simulate improvements and track your progress over time | *What-If Analysis* |
"""
    )

with right:
    st.subheader("Start here")
    if profile_is_filled():
        st.success("Your profile is loaded. Head to **Company Fit & Gaps**.", icon="👤")
    else:
        st.info("No profile yet - open **Student Profile** and upload a resume or fill the form.", icon="👤")

    st.page_link("pages/1_Student_Profile.py", label="Student Profile", icon="👤")
    st.page_link("pages/2_Company_Intelligence.py", label="Company Intelligence", icon="🏢")
    st.page_link("pages/3_Company_Fit_and_Gaps.py", label="Company Fit & Gaps", icon="🎯")
    st.page_link("pages/4_What_If_Analysis.py", label="What-If Analysis", icon="🔮")
    st.page_link("pages/5_TPO_Dashboard.py", label="TPO Dashboard", icon="📊")

    st.divider()
    st.caption(
        "**A note on interpretation.** Fit scores and readiness estimates describe how closely "
        "a profile resembles past outcomes in this dataset. They are not predictions of whether "
        "any individual will be hired, and every screen states the sample size behind its numbers."
    )

st.divider()
st.subheader("Companies in the dataset")
overview = company_overview(df)
st.dataframe(
    overview.style.format(
        {
            "selection_rate": "{:.1%}",
            "median_package_lpa": "{:.1f}",
            "median_cgpa_selected": "{:.2f}",
            "median_dsa_selected": "{:.0f}",
        }
    ),
    width="stretch",
    hide_index=True,
)
