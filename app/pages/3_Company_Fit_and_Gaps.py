"""Company-Fit scoring, skill-gap analysis and prioritised recommendations."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import company_selector, disclaimer, get_data, get_profiles, page_setup, require_profile, score_banner

from src.analysis.selection_vs_rejection import discriminative_weights
from src.models.predict import drive_probability
from src.recommend import engine
from src.scoring import skill_gap
from src.scoring.company_fit import SCORE_ANCHOR_NOTE, rank_companies, score_fit

page_setup("Company Fit & Skill Gaps", "🎯")

profile = require_profile()
if profile is None:
    st.stop()

df = get_data()
profiles = get_profiles()

col_a, col_b = st.columns([2, 1])
with col_a:
    cp = company_selector("Target company")
with col_b:
    data_driven = st.toggle(
        "Weight by what actually mattered",
        value=True,
        help="Derives the component weights from how strongly each factor separated selected "
             "from rejected candidates at this company, instead of using fixed defaults.",
    )

weights = discriminative_weights(df, cp.company) if data_driven else None
result = score_fit(profile, cp, weights or None)

# ---------------------------------------------------------------------------
st.subheader(f"Your fit for {cp.company}" + (f" — {cp.display_role}" if cp.display_role else ""))

left, right = st.columns([1, 2])
with left:
    score_banner(result.overall, result.band, SCORE_ANCHOR_NOTE)
    try:
        ml = drive_probability(profile, cp.company)
        st.metric("ML selection estimate", f"{ml['score_100']:.0f}%")
        disclaimer(ml["note"])
    except Exception as exc:
        st.caption(f"ML estimate unavailable: {exc}")
    for note in result.notes:
        st.warning(note, icon="⚠️")

with right:
    breakdown = result.as_frame()
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=breakdown["score"], y=breakdown["component"], orientation="h",
            marker_color="#2da44e", name="Your score",
            text=breakdown["score"].round(0), textposition="inside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=100 - breakdown["score"], y=breakdown["component"], orientation="h",
            marker_color="rgba(128,128,128,0.20)", name="Headroom", hoverinfo="skip",
        )
    )
    fig.update_layout(
        barmode="stack", height=340, margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Component score (0-100)", yaxis_title="", legend_title="",
    )
    st.plotly_chart(fig, width="stretch")

st.dataframe(
    breakdown.rename(
        columns={
            "component": "Component", "score": "Score", "weight": "Weight",
            "contribution": "Points contributed", "points_available": "Points still available",
            "detail": "What the data says",
        }
    ),
    width="stretch", hide_index=True,
)
st.caption(
    "*Points still available* is what this component would add to your total if it were maxed out — "
    "it is what drives the priority ranking below."
)

st.divider()

tabs = st.tabs(["Skill gaps", "Recommended actions", "Where else you fit"])

# ---------------------------------------------------------------------------
with tabs[0]:
    gap = skill_gap.analyse(profile, cp, df)
    c1, c2 = st.columns(2)
    c1.metric("Expected skills you have", f"{len(gap['matched_skills'])}")
    c2.metric("Coverage of expected skills", f"{gap['coverage_overall']:.0%}")

    gaps_df = skill_gap.gaps_frame(gap, 12)
    if gaps_df.empty:
        st.success("No significant skill gaps against this company's historical pattern.")
    else:
        st.markdown("**Missing skills, ranked by how much they mattered**")
        st.caption(
            "A skill that most selected candidates had is worth having — but a skill that selected "
            "candidates had and rejected ones did not is what actually moved the needle."
        )
        st.dataframe(gaps_df, width="stretch", hide_index=True)

    coverage = skill_gap.coverage_frame(gap)
    if not coverage.empty:
        st.markdown("**Coverage by area, against this company's emphasis**")
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=coverage["coverage_pct"], theta=coverage["category"], fill="toself", name="Your coverage"
        ))
        fig.add_trace(go.Scatterpolar(
            r=coverage["company_emphasis_pct"] / max(coverage["company_emphasis_pct"].max(), 1) * 100,
            theta=coverage["category"], fill="toself", name="Company emphasis (scaled)", opacity=0.45,
        ))
        fig.update_layout(height=420, margin=dict(l=60, r=60, t=30, b=30),
                          polar=dict(radialaxis=dict(range=[0, 100])))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(coverage, width="stretch", hide_index=True)

    if gap["extra_skills"]:
        with st.expander("Skills you have that this company's selections rarely listed"):
            st.write(", ".join(gap["extra_skills"]))
            st.caption("Not wasted — they may fit other companies. Check the 'Where else you fit' tab.")

# ---------------------------------------------------------------------------
with tabs[1]:
    with st.spinner("Simulating each improvement..."):
        recs = engine.generate(profile, cp, df, weights or None)

    if not recs.recommendations:
        st.success("Your profile already matches this company's historical pattern on every measured factor.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Current fit", f"{recs.baseline_fit:.0f}")
        c2.metric("If you do the top 3", f"{recs.combined_projection(3):.0f}",
                  delta=f"+{recs.combined_projection(3) - recs.baseline_fit:.0f}")
        if recs.baseline_ml is not None:
            c3.metric("Current ML estimate", f"{recs.baseline_ml * 100:.0f}%")

        st.caption(
            "Each row was measured by re-scoring a modified copy of your profile — these are computed "
            "effects, not guesses. Priority is fit-points gained per week of effort."
        )
        frame = recs.frame()
        st.dataframe(
            frame.rename(
                columns={
                    "action": "Action", "area": "Area", "current": "Now", "target": "Target",
                    "fit_gain": "Fit gain", "ml_gain_pp": "ML gain (pp)",
                    "effort_weeks": "Effort (weeks)", "priority": "Priority", "why": "Why this matters",
                }
            ),
            width="stretch",
        )

        fig = px.scatter(
            frame, x="effort_weeks", y="fit_gain", size="priority", color="area", text="action",
            labels={"effort_weeks": "Estimated effort (weeks)", "fit_gain": "Gain in fit score", "area": ""},
            height=420,
        )
        fig.update_traces(textposition="top center", textfont_size=9)
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
        st.caption("Top-left is the sweet spot: high gain, low effort.")

        for c in recs.caveats:
            st.warning(c, icon="⚠️")

        st.page_link("pages/4_What_If_Analysis.py", label="Try these changes in What-If Analysis", icon="🔮")

# ---------------------------------------------------------------------------
with tabs[2]:
    st.markdown("**Your fit across every company in the dataset**")
    with st.spinner("Scoring you against all companies..."):
        ranked = rank_companies(profile, profiles, df, data_driven=False)

    fig = px.scatter(
        ranked, x="selection_rate", y="fit_score", text="company", color="band",
        labels={"selection_rate": "How often this company selects applicants",
                "fit_score": "Your fit score", "band": ""},
        height=460,
    )
    fig.update_traces(textposition="top center", textfont_size=9)
    fig.update_layout(xaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")
    st.caption("Companies to the upper-right are both a good match for you and relatively accessible.")

    st.dataframe(
        ranked[["company", "role", "fit_score", "band", "selection_rate", "median_package_lpa", "top_gap", "reliable"]]
        .rename(columns={
            "company": "Company", "role": "Role", "fit_score": "Fit", "band": "Band",
            "selection_rate": "Selection rate", "median_package_lpa": "Median LPA",
            "top_gap": "Biggest gap", "reliable": "Enough data?",
        })
        .style.format({"Selection rate": "{:.1%}", "Median LPA": "{:.1f}"}),
        width="stretch", hide_index=True,
    )
