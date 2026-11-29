"""TPO Placement Analytics Dashboard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import get_data, page_setup

from src.analysis.company_intel import company_overview, rising_skills
from src.analysis.selection_vs_rejection import compare_numeric
from src.data.preprocess import student_table
from src.models.explain import global_importance
from src.models.predict import batch_readiness
from src.resume.skills_db import skill_category

page_setup("TPO Placement Analytics", "📊")

df = get_data()

# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Filters")
    years = sorted(int(y) for y in df["drive_year"].dropna().unique())
    year_range = st.select_slider("Drive years", years, value=(years[0], years[-1])) if len(years) > 1 else (years[0], years[0])
    branches = sorted(b for b in df["branch"].dropna().unique() if str(b).strip())
    picked_branches = st.multiselect("Branches", branches, default=branches)
    drive_types = sorted(t for t in df["drive_type"].dropna().unique() if str(t).strip())
    picked_types = st.multiselect("Drive type", drive_types, default=drive_types)

mask = df["drive_year"].between(year_range[0], year_range[1]) & df["branch"].isin(picked_branches)
if picked_types:
    mask &= df["drive_type"].isin(picked_types)
data = df[mask]

if data.empty:
    st.warning("No records match these filters.")
    st.stop()

students = student_table(data)

# ---------------------------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Students", f"{len(students):,}")
c2.metric("Placement rate", f"{students['ever_placed'].mean():.1%}")
c3.metric("Drives", f"{len(data):,}")
c4.metric("Companies", f"{data['company'].nunique():,}")
packages = pd.to_numeric(data.loc[data["is_selected"] == 1, "package_lpa"], errors="coerce").dropna()
c5.metric("Median package", f"{packages.median():.1f} LPA" if not packages.empty else "n/a")

tabs = st.tabs(
    ["Placement trends", "Branch & company", "Salary analysis", "Skill demand", "Cohort readiness", "Preparation gaps"]
)

# ---------------------------------------------------------------------------
with tabs[0]:
    per_year = (
        data.groupby("drive_year")
        .agg(drives=("company", "size"), selected=("is_selected", "sum"),
             companies=("company", "nunique"), students=("student_id", "nunique"))
        .reset_index()
    )
    per_year["selection_rate"] = per_year["selected"] / per_year["drives"]

    placed_by_year = (
        data.groupby(["drive_year", "student_id"])["is_selected"].max().groupby("drive_year").mean().reset_index()
    )
    placed_by_year.columns = ["drive_year", "placement_rate"]

    left, right = st.columns(2)
    with left:
        fig = px.line(placed_by_year, x="drive_year", y="placement_rate", markers=True,
                      labels={"drive_year": "Year", "placement_rate": "Share of students placed"}, height=350)
        fig.update_layout(yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=30, b=0), title="Year-wise placement rate")
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.bar(per_year, x="drive_year", y="companies",
                     labels={"drive_year": "Year", "companies": "Companies visiting"}, height=350)
        fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), title="Company participation")
        st.plotly_chart(fig, width="stretch")

    st.dataframe(
        per_year.rename(columns={
            "drive_year": "Year", "drives": "Applications", "selected": "Offers",
            "companies": "Companies", "students": "Students", "selection_rate": "Selection rate",
        }).style.format({"Selection rate": "{:.1%}"}),
        width="stretch", hide_index=True,
    )

# ---------------------------------------------------------------------------
with tabs[1]:
    left, right = st.columns(2)
    with left:
        by_branch = (
            students.groupby("branch")
            .agg(students=("student_id", "size"), placed=("ever_placed", "sum"), rate=("ever_placed", "mean"))
            .reset_index()
            .sort_values("rate", ascending=False)
        )
        fig = px.bar(by_branch, x="rate", y="branch", orientation="h",
                     labels={"rate": "Placement rate", "branch": ""}, height=400)
        fig.update_layout(xaxis_tickformat=".0%", margin=dict(l=0, r=0, t=30, b=0), title="Branch-wise placement rate")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(by_branch.style.format({"rate": "{:.1%}"}), width="stretch", hide_index=True)
    with right:
        overview = company_overview(data)
        fig = px.scatter(
            overview, x="selection_rate", y="median_package_lpa", size="applicants", text="company",
            labels={"selection_rate": "Selection rate", "median_package_lpa": "Median package (LPA)"}, height=400,
        )
        fig.update_traces(textposition="top center", textfont_size=9)
        fig.update_layout(xaxis_tickformat=".0%", margin=dict(l=0, r=0, t=30, b=0),
                          title="Company selectivity vs package")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(
            overview.style.format({"selection_rate": "{:.1%}", "median_package_lpa": "{:.1f}",
                                   "median_cgpa_selected": "{:.2f}", "median_dsa_selected": "{:.0f}"}),
            width="stretch", hide_index=True,
        )

# ---------------------------------------------------------------------------
with tabs[2]:
    offers = data[data["is_selected"] == 1].copy()
    offers["package_lpa"] = pd.to_numeric(offers["package_lpa"], errors="coerce")
    offers = offers.dropna(subset=["package_lpa"])
    if offers.empty:
        st.info("No package data available for the current filters.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Highest", f"{offers['package_lpa'].max():.1f} LPA")
        c2.metric("Median", f"{offers['package_lpa'].median():.1f} LPA")
        c3.metric("Average", f"{offers['package_lpa'].mean():.1f} LPA")
        c4.metric("Lowest", f"{offers['package_lpa'].min():.1f} LPA")

        left, right = st.columns(2)
        with left:
            fig = px.histogram(offers, x="package_lpa", nbins=30,
                               labels={"package_lpa": "Package (LPA)"}, height=360)
            fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), title="Package distribution")
            st.plotly_chart(fig, width="stretch")
        with right:
            fig = px.box(offers, x="branch", y="package_lpa",
                         labels={"branch": "", "package_lpa": "Package (LPA)"}, height=360)
            fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), title="Package by branch")
            fig.update_xaxes(tickangle=-30)
            st.plotly_chart(fig, width="stretch")

        yearly = offers.groupby("drive_year")["package_lpa"].agg(["median", "mean", "max"]).reset_index()
        fig = px.line(yearly, x="drive_year", y=["median", "mean", "max"], markers=True,
                      labels={"drive_year": "Year", "value": "Package (LPA)", "variable": ""}, height=340)
        fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), title="Package trend over time")
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Which skills are in demand")
    rising = rising_skills(data)
    if rising.empty:
        st.info("Not enough multi-year data for a trend.")
    else:
        movers = pd.concat([rising.head(10), rising.tail(10)]).drop_duplicates("skill")
        movers["direction"] = np.where(movers["change"] >= 0, "Rising", "Declining")
        fig = px.bar(
            movers.sort_values("change"), x="change", y="skill", orientation="h", color="direction",
            color_discrete_map={"Rising": "#2da44e", "Declining": "#cf222e"},
            labels={"change": "Change in share of selected candidates", "skill": "", "direction": ""},
            height=520,
        )
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), xaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Use this to align training calendars with where recruitment is actually moving, "
            "rather than with last year's syllabus."
        )

    st.markdown("**Where the cohort's skills sit by area**")
    rows = []
    for skills, placed in zip(students["skills_canonical"], students["ever_placed"]):
        for s in str(skills).split("|"):
            if s:
                rows.append({"category": skill_category(s), "placed": placed})
    if rows:
        cat_df = pd.DataFrame(rows).groupby("category").agg(mentions=("placed", "size"),
                                                           placed_rate=("placed", "mean")).reset_index()
        cat_df["category"] = cat_df["category"].str.replace("_", " ").str.title()
        fig = px.scatter(cat_df, x="mentions", y="placed_rate", text="category", size="mentions",
                         labels={"mentions": "How many students list skills in this area",
                                 "placed_rate": "Placement rate of those students"}, height=400)
        fig.update_traces(textposition="top center")
        fig.update_layout(yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Cohort readiness distribution")
    st.caption(
        "Every student scored by the trained model. Useful for sizing intervention groups — "
        "but these are estimates from historical patterns, not judgements about individuals."
    )
    try:
        scores = batch_readiness(students)
        students_scored = students.assign(readiness=scores)

        left, right = st.columns([2, 1])
        with left:
            fig = px.histogram(students_scored, x="readiness", nbins=30, color="branch",
                               labels={"readiness": "Estimated placement readiness"}, height=380)
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), xaxis_tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
        with right:
            bands = pd.cut(students_scored["readiness"], [0, 0.3, 0.5, 0.75, 1.0],
                           labels=["Early stage", "Developing", "Moderate", "High"])
            counts = bands.value_counts().reindex(["High", "Moderate", "Developing", "Early stage"])
            st.dataframe(counts.rename("Students").to_frame(), width="stretch")
            at_risk = int((students_scored["readiness"] < 0.3).sum())
            st.metric("Students needing most support", at_risk,
                      help="Estimated readiness below 30% — the natural priority group for training.")

        st.markdown("**Lowest-readiness students by branch**")
        summary = (
            students_scored.groupby("branch")
            .agg(students=("student_id", "size"), mean_readiness=("readiness", "mean"),
                 below_30pct=("readiness", lambda s: int((s < 0.3).sum())))
            .reset_index().sort_values("mean_readiness")
        )
        st.dataframe(summary.style.format({"mean_readiness": "{:.1%}"}), width="stretch", hide_index=True)
    except Exception as exc:
        st.error(f"Readiness scoring unavailable: {exc}")

# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("What the data says students should work on")

    left, right = st.columns(2)
    with left:
        st.markdown("**Factors driving placement outcomes college-wide**")
        try:
            imp = global_importance("readiness", data)
            fig = px.bar(imp.sort_values("importance"), x="importance", y="label", orientation="h",
                         labels={"importance": "Influence on outcome", "label": ""}, height=430)
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Method: {imp.attrs.get('method', 'n/a')}")
        except Exception as exc:
            st.error(f"Could not compute importances: {exc}")

    with right:
        st.markdown("**Selected vs rejected, across all companies**")
        cmp = compare_numeric(data)
        if cmp.empty:
            st.info("Not enough data.")
        else:
            cmp["Factor"] = cmp["feature"].str.replace("_", " ").str.title()
            fig = px.bar(cmp.sort_values("discriminative_power"), x="discriminative_power", y="Factor",
                         orientation="h", labels={"discriminative_power": "How much it separated outcomes",
                                                  "Factor": ""}, height=430)
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")
            st.dataframe(
                cmp[["Factor", "selected_median", "rejected_median", "gap", "auc"]].rename(columns={
                    "selected_median": "Selected", "rejected_median": "Rejected", "gap": "Gap", "auc": "AUC",
                }).style.format({"AUC": "{:.3f}", "Gap": "{:+.2f}"}),
                width="stretch", hide_index=True,
            )

    st.markdown("**Suggested training priorities**")
    cmp = compare_numeric(data)
    if not cmp.empty:
        actions = {
            "dsa_score": "Run structured DSA and problem-solving bootcamps",
            "aptitude_score": "Schedule aptitude and logical-reasoning practice sessions",
            "communication_score": "Add mock interviews and group-discussion practice",
            "num_projects": "Push project-based learning and portfolio reviews",
            "num_internships": "Expand industry tie-ups for internship opportunities",
            "num_certifications": "Sponsor certifications in high-demand technologies",
            "cgpa": "Strengthen academic mentoring for students below the common cutoffs",
            "num_skills": "Broaden the technical elective and workshop catalogue",
        }
        rows = [
            {"Priority": i + 1, "Focus area": r["feature"].replace("_", " ").title(),
             "Suggested intervention": actions.get(r["feature"], "Review this area"),
             "Gap (selected − rejected)": round(r["gap"], 2),
             "Discriminative power": round(r["discriminative_power"], 3)}
            for i, (_, r) in enumerate(cmp.head(6).iterrows()) if r["feature"] in actions
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
