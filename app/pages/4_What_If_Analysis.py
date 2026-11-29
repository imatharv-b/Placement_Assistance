"""What-If scenario analysis and progress tracking."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (
    HISTORY_KEY,
    company_selector,
    get_data,
    get_profile,
    page_setup,
    require_profile,
    save_snapshot,
)

from src.analysis.selection_vs_rejection import discriminative_weights
from src.recommend import engine
from src.resume.skills_db import ALL_SKILLS
from src.scoring.company_fit import SCORE_ANCHOR_NOTE

page_setup("What-If Analysis", "🔮")

profile = require_profile()
if profile is None:
    st.stop()

df = get_data()
cp = company_selector("Target company")
weights = discriminative_weights(df, cp.company) or None

st.caption(
    "Change anything below and see the measured effect on your fit score and ML estimate. "
    "Nothing here modifies your saved profile until you choose to apply it."
)

# ---------------------------------------------------------------------------
st.subheader("Adjust your profile")

a, b, c = st.columns(3)
with a:
    dsa = st.slider("DSA proficiency", 0, 100, int(profile.get("dsa_score") or 50))
    cgpa = st.slider("CGPA", 0.0, 10.0, float(profile.get("cgpa") or 7.5), 0.05)
with b:
    projects = st.slider("Projects", 0, 15, int(profile.get("num_projects") or 0))
    internships = st.slider("Internships", 0, 6, int(profile.get("num_internships") or 0))
with c:
    certifications = st.slider("Certifications", 0, 20, int(profile.get("num_certifications") or 0))
    aptitude = st.slider("Aptitude", 0, 100, int(profile.get("aptitude_score") or 60))

communication = st.slider("Communication", 0, 100, int(profile.get("communication_score") or 60))

current_skills = set(profile.get("skills", []))
suggested = [g.skill for g in engine.skill_gap.analyse(profile, cp, df)["missing_skills"][:8]]
new_skills = st.multiselect(
    "Skills you plan to add",
    [s for s in ALL_SKILLS if s not in current_skills],
    default=[s for s in suggested[:3]],
    help="Pre-filled with this company's highest-priority gaps for you.",
)

changes = {
    "dsa_score": dsa,
    "cgpa": cgpa,
    "num_projects": projects,
    "num_internships": internships,
    "num_certifications": certifications,
    "aptitude_score": aptitude,
    "communication_score": communication,
}
if new_skills:
    changes["add_skills"] = new_skills
    changes["add_project_text"] = "Planned project using " + ", ".join(new_skills)

result = engine.what_if(profile, cp, changes, weights)

# ---------------------------------------------------------------------------
st.divider()
st.subheader("Projected impact")

c1, c2, c3 = st.columns(3)
c1.metric("Company-fit score", f"{result['fit_after']:.0f}",
          delta=f"{result['fit_change']:+.1f}")
if result["ml_before"] is not None and result["ml_after"] is not None:
    c2.metric("ML selection estimate", f"{result['ml_after'] * 100:.0f}%",
              delta=f"{result['ml_change'] * 100:+.1f} pp")
c3.metric("Band", result["band_after"].split(" - ")[0],
          delta="changed" if result["band_after"] != result["band_before"] else "same",
          delta_color="normal" if result["band_after"] != result["band_before"] else "off")
st.caption(SCORE_ANCHOR_NOTE)

comp = result["components"]
fig = go.Figure()
fig.add_trace(go.Bar(x=comp["component"], y=comp["before"], name="Now", marker_color="rgba(128,128,128,0.55)"))
fig.add_trace(go.Bar(x=comp["component"], y=comp["after"], name="After changes", marker_color="#2da44e"))
fig.update_layout(barmode="group", height=380, margin=dict(l=0, r=0, t=10, b=0),
                  yaxis_title="Component score", xaxis_title="", legend_title="")
st.plotly_chart(fig, width="stretch")

st.dataframe(
    comp.rename(columns={"component": "Component", "before": "Now", "after": "After", "change": "Change"}),
    width="stretch", hide_index=True,
)

if result["fit_change"] <= 0.5:
    st.info(
        "These changes barely move your score for this company. Check the *Recommended actions* tab "
        "on the Company Fit page — it ranks changes by measured impact.",
        icon="ℹ️",
    )

if st.button("Apply these changes to my profile", type="primary"):
    save_snapshot("Before what-if changes")
    st.session_state["student_profile"] = result["profile_after"]
    st.success("Profile updated. Your previous version was saved as a snapshot.")
    st.rerun()

# ---------------------------------------------------------------------------
st.divider()
st.subheader("Progress tracking")

history = st.session_state.get(HISTORY_KEY, [])
if not history:
    st.info(
        "No snapshots yet. Save one from the Student Profile page, then come back after you have "
        "improved something to see how far you have moved."
    )
else:
    labels = [h["label"] for h in history]
    chosen = st.selectbox("Compare against snapshot", labels, index=len(labels) - 1)
    previous = next(h["profile"] for h in history if h["label"] == chosen)

    delta = engine.progress_delta(previous, get_profile(), cp)
    c1, c2, c3 = st.columns(3)
    c1.metric("Fit then", f"{delta['fit_then']:.0f}")
    c2.metric("Fit now", f"{delta['fit_now']:.0f}", delta=f"{delta['change']:+.1f}")
    c3.metric("Snapshots saved", len(history))

    st.dataframe(
        delta["components"].rename(
            columns={"component": "Component", "then": "Then", "now": "Now", "change": "Change"}
        ),
        width="stretch", hide_index=True,
    )

    trend = pd.DataFrame(
        [{"snapshot": h["label"], "fit": engine.score_fit(h["profile"], cp, weights).overall} for h in history]
        + [{"snapshot": "Current", "fit": delta["fit_now"]}]
    )
    fig = go.Figure(go.Scatter(x=trend["snapshot"], y=trend["fit"], mode="lines+markers", line_color="#2da44e"))
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0),
                      yaxis_title=f"Fit score for {cp.company}", xaxis_title="")
    st.plotly_chart(fig, width="stretch")
