"""Company Intelligence: recruitment patterns, trends and selection vs rejection."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from common import company_selector, get_data, page_setup

from src.analysis import selection_vs_rejection as svr
from src.analysis.company_intel import rising_skills, skill_demand_trend

page_setup("Company Intelligence", "🏢")

df = get_data()
cp = company_selector()

st.caption(
    "Everything below describes what *has happened* in the historical data. It is not a "
    "statement of any company's official criteria."
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Applicants on record", f"{cp.n_applicants:,}")
c2.metric("Selected", f"{cp.n_selected:,}")
c3.metric("Selection rate", f"{cp.selection_rate:.1%}")
c4.metric("Median package", f"{cp.package_median:.1f} LPA" if cp.package_median == cp.package_median else "n/a")
c5.metric("Observed CGPA floor", f"{cp.cgpa_cutoff:.2f}" if cp.cgpa_cutoff == cp.cgpa_cutoff else "n/a")

if not cp.reliable:
    st.warning(
        f"Only {cp.n_selected} selection(s) on record for {cp.company}. Treat this profile as "
        "indicative - there is not enough history for stable statistics.",
        icon="⚠️",
    )

tabs = st.tabs(
    ["Selected-candidate profile", "Selection vs rejection", "Round-wise elimination", "Skill demand trends"]
)

# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader(f"What candidates selected by {cp.company} looked like")
    rows = []
    for feature, stats in cp.stats.items():
        if not stats:
            continue
        rows.append(
            {
                "Factor": feature.replace("_", " ").title(),
                "10th pct": round(stats["p10"], 2),
                "Median": round(stats["median"], 2),
                "90th pct": round(stats["p90"], 2),
                "Range": f"{stats['min']:.1f} – {stats['max']:.1f}",
                "n": stats["n"],
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    left, right = st.columns(2)
    with left:
        st.markdown("**Most common skills among selected candidates**")
        top = list(cp.skill_frequency.items())[:15]
        if top:
            freq_df = pd.DataFrame(top, columns=["skill", "share"])
            fig = px.bar(
                freq_df.sort_values("share"), x="share", y="skill", orientation="h",
                labels={"share": "Share of selected candidates", "skill": ""}, height=430,
            )
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), xaxis_tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("**Where this company's emphasis sits**")
        if cp.category_emphasis:
            emph = pd.DataFrame(
                [{"area": k.replace("_", " ").title(), "emphasis": v} for k, v in cp.category_emphasis.items()]
            )
            fig = px.line_polar(emph, r="emphasis", theta="area", line_close=True, height=430)
            fig.update_traces(fill="toself")
            fig.update_layout(margin=dict(l=40, r=40, t=30, b=30))
            st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("What separated selected candidates from rejected ones")
    st.caption(
        "Compared against candidates who were **shortlisted but not selected**, so eligibility "
        "filtering does not inflate every gap. `AUC` is the chance a random selected candidate "
        "scores above a random rejected one — 0.5 means the factor made no difference."
    )

    numeric = svr.compare_numeric(df, cp.company)
    if numeric.empty:
        st.info("Not enough data for this comparison.")
    else:
        show = numeric.rename(
            columns={
                "feature": "Factor", "selected_median": "Selected (median)",
                "rejected_median": "Rejected (median)", "gap": "Gap",
                "auc": "AUC", "discriminative_power": "Discriminative power",
            }
        )
        show["Factor"] = show["Factor"].str.replace("_", " ").str.title()
        st.dataframe(
            show[["Factor", "Selected (median)", "Rejected (median)", "Gap", "AUC", "Discriminative power"]]
            .style.format({"AUC": "{:.3f}", "Discriminative power": "{:.3f}", "Gap": "{:+.2f}"})
            .background_gradient(subset=["Discriminative power"], cmap="Greens"),
            width="stretch", hide_index=True,
        )

    st.markdown("**Skills that were over-represented among selections**")
    skills_cmp = svr.compare_skills(df, cp.company).head(12)
    if skills_cmp.empty:
        st.info("Not enough skill data for this comparison.")
    else:
        melted = skills_cmp.melt(
            id_vars="skill", value_vars=["share_selected", "share_rejected"],
            var_name="group", value_name="share",
        )
        melted["group"] = melted["group"].map({"share_selected": "Selected", "share_rejected": "Rejected"})
        fig = px.bar(
            melted, x="share", y="skill", color="group", orientation="h", barmode="group",
            color_discrete_map={"Selected": "#2da44e", "Rejected": "#cf222e"},
            labels={"share": "Share of candidates", "skill": "", "group": ""}, height=460,
        )
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), xaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Apparent cutoffs**")
    thresholds = svr.detect_thresholds(df, cp.company)
    if thresholds.empty:
        st.info("Not enough data to look for cutoffs.")
    else:
        st.caption(
            "An *eligibility floor* is a value below which essentially nobody was selected — a gate. "
            "A *gradient* means more is better, with no magic number."
        )
        st.dataframe(
            thresholds.rename(
                columns={
                    "feature": "Factor", "practical_threshold": "Biggest jump at",
                    "eligibility_floor": "Eligibility floor", "pattern": "Pattern",
                    "selection_rate_below": "Rate below", "selection_rate_above": "Rate above",
                }
            )[["Factor", "Pattern", "Eligibility floor", "Biggest jump at", "Rate below", "Rate above"]]
            .style.format({"Rate below": "{:.1%}", "Rate above": "{:.1%}"}),
            width="stretch", hide_index=True,
        )

    strong = svr.strong_but_rejected(df, cp.company)
    if not strong.empty:
        share = strong.attrs.get("share_of_strong_profiles_rejected", 0)
        st.markdown("**Strong profiles that were still rejected**")
        st.info(
            f"{share:.0%} of candidates in the top quartile on technical strength were not selected here. "
            "Whatever decided those cases is not visible in resume data — interview performance, "
            "communication, or role fit. No score on this platform can capture it.",
            icon="ℹ️",
        )
        st.dataframe(strong.head(10), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Where candidates dropped out")
    rounds = svr.round_wise_elimination(df, cp.company)
    if rounds.empty:
        st.info("No round-level data available for this company.")
    else:
        left, right = st.columns([3, 2])
        with left:
            fig = px.bar(
                rounds, x="eliminated", y="round", orientation="h",
                labels={"eliminated": "Candidates eliminated", "round": ""}, height=340,
            )
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")
        with right:
            st.dataframe(
                rounds.rename(
                    columns={
                        "round": "Round", "eliminated": "Eliminated",
                        "weakest_factor": "Weakest factor", "gap_vs_selected_sd": "Gap (SD)",
                    }
                )[["Round", "Eliminated", "Weakest factor", "Gap (SD)"]],
                width="stretch", hide_index=True,
            )
        st.caption(
            "*Weakest factor* is the attribute where candidates eliminated at that round fell "
            "furthest below selected candidates, measured in standard deviations."
        )

# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Skill demand across the whole college")
    st.caption("Share of *selected* candidates listing each skill, by year — the evidence behind 'emerging trends'.")

    trend = skill_demand_trend(df, top_n=10)
    if trend.empty:
        st.info("Not enough multi-year data.")
    else:
        long = trend.reset_index().melt(id_vars="drive_year", var_name="skill", value_name="share")
        fig = px.line(
            long, x="drive_year", y="share", color="skill", markers=True,
            labels={"drive_year": "Year", "share": "Share of selected candidates", "skill": ""}, height=430,
        )
        fig.update_layout(yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

        rising = rising_skills(df)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Rising fastest**")
            st.dataframe(
                rising.head(8)[["skill", "first_year_share", "last_year_share", "change"]]
                .style.format({"first_year_share": "{:.1%}", "last_year_share": "{:.1%}", "change": "{:+.1%}"}),
                width="stretch", hide_index=True,
            )
        with c2:
            st.markdown("**Declining fastest**")
            st.dataframe(
                rising.tail(8).iloc[::-1][["skill", "first_year_share", "last_year_share", "change"]]
                .style.format({"first_year_share": "{:.1%}", "last_year_share": "{:.1%}", "change": "{:+.1%}"}),
                width="stretch", hide_index=True,
            )
