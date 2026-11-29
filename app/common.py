"""Shared helpers for the Streamlit app: bootstrapping, caching, profile state."""
from __future__ import annotations

import sys
from pathlib import Path

# Streamlit runs pages as scripts, so the project root is not on sys.path.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.analysis import company_intel as ci  # noqa: E402
from src.data.preprocess import load_processed  # noqa: E402

PROFILE_KEY = "student_profile"
HISTORY_KEY = "profile_history"

EMPTY_PROFILE: dict = {
    "student_name": "",
    "branch": "Computer Engineering",
    "cgpa": 7.5,
    "tenth_pct": 80.0,
    "twelfth_pct": 75.0,
    "backlogs": 0,
    "dsa_score": 50,
    "aptitude_score": 60,
    "communication_score": 60,
    "num_projects": 2,
    "num_internships": 0,
    "num_certifications": 1,
    "skills": [],
    "project_text": "",
    "github_url": "",
    "linkedin_url": "",
}


def page_setup(title: str, icon: str = "🎓") -> None:
    st.set_page_config(page_title=f"{title} | Placement Intelligence", page_icon=icon, layout="wide")
    st.title(title)


@st.cache_data(show_spinner="Loading placement data...")
def get_data() -> pd.DataFrame:
    return load_processed()


@st.cache_resource(show_spinner="Building company profiles...")
def get_profiles() -> dict[str, ci.CompanyProfile]:
    return ci.build_all_profiles(get_data())


def get_profile() -> dict:
    if PROFILE_KEY not in st.session_state:
        st.session_state[PROFILE_KEY] = dict(EMPTY_PROFILE)
    return st.session_state[PROFILE_KEY]


def set_profile(profile: dict) -> None:
    st.session_state[PROFILE_KEY] = profile


def save_snapshot(label: str) -> None:
    """Store a copy of the current profile for progress tracking."""
    history = st.session_state.setdefault(HISTORY_KEY, [])
    history.append({"label": label, "profile": dict(get_profile())})


def profile_is_filled() -> bool:
    p = st.session_state.get(PROFILE_KEY)
    return bool(p and p.get("skills"))


def require_profile() -> dict | None:
    """Guard used by pages that need a student profile to exist first."""
    if not profile_is_filled():
        st.info(
            "No student profile yet. Go to **Student Profile** to upload a resume "
            "or fill in your details, then come back to this page."
        )
        return None
    return get_profile()


def company_selector(label: str = "Target company", key: str = "company_select") -> ci.CompanyProfile:
    profiles = get_profiles()
    names = sorted(profiles)
    choice = st.selectbox(label, names, key=key)
    return profiles[choice]


def profile_sidebar_io() -> None:
    """Download / restore the profile as JSON.

    Streamlit session state lives only for as long as the browser tab's
    connection, so a refresh would otherwise throw away everything a student
    entered. This gives them a file they can keep and re-load later.
    """
    import json

    with st.sidebar:
        st.divider()
        st.caption("**Keep your profile**")
        st.download_button(
            "Download profile (.json)",
            data=json.dumps({"profile": get_profile(), "history": st.session_state.get(HISTORY_KEY, [])}, indent=2),
            file_name="placement_profile.json",
            mime="application/json",
            width="stretch",
        )
        restored = st.file_uploader("Restore a saved profile", type=["json"], key="profile_restore")
        if restored is not None:
            try:
                blob = json.load(restored)
            except Exception as exc:
                st.error(f"Could not read that file: {exc}")
            else:
                loaded = blob.get("profile", blob)
                if isinstance(loaded, dict):
                    set_profile({**EMPTY_PROFILE, **loaded})
                    if isinstance(blob.get("history"), list):
                        st.session_state[HISTORY_KEY] = blob["history"]
                    st.success("Profile restored.")
                else:
                    st.error("That file does not contain a profile.")
        st.caption("Your profile is not stored on any server - it lives in this browser session only.")


def fit_colour(score: float) -> str:
    if score >= 75:
        return "#1a7f37"
    if score >= 58:
        return "#2da44e"
    if score >= 42:
        return "#bf8700"
    if score >= 25:
        return "#d1691a"
    return "#cf222e"


def score_banner(score: float, band: str, caption: str = "") -> None:
    colour = fit_colour(score)
    st.markdown(
        f"""
        <div style="border-left:8px solid {colour};padding:0.8rem 1.2rem;background:rgba(128,128,128,0.08);
                    border-radius:6px;margin-bottom:0.8rem;">
          <div style="font-size:2.6rem;font-weight:700;color:{colour};line-height:1.1;">{score:.0f}<span
               style="font-size:1.1rem;font-weight:400;color:gray;">/100</span></div>
          <div style="font-size:1.05rem;font-weight:600;">{band}</div>
          <div style="font-size:0.85rem;color:gray;">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def disclaimer(text: str) -> None:
    st.caption(f":grey[{text}]")
