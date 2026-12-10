"""Streamlit UI for counsellors: score one student interactively.

Run with::

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st  # noqa: E402

from dropout_predictor.predictor import predict_student  # noqa: E402

st.set_page_config(page_title="Student Dropout Risk Predictor", page_icon="🎓")
st.title("🎓 Student Dropout Risk Predictor")
st.caption(
    "Early-warning demo trained on fully synthetic data. Use it to prioritise "
    "support conversations — never to punish or label a student."
)

with st.form("student"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=10, max_value=60, value=20)
        study_level = st.selectbox("Study level", ["school", "college", "university"], index=2)
        institution_type = st.selectbox("Institution type", ["public", "private"])
        attendance_pct = st.slider("Attendance (%)", 0, 100, 72)
        current_gpa = st.slider("Current GPA", 0.0, 4.0, 2.6, step=0.05)
        gpa_trend = st.slider("GPA trend (last two terms)", -2.0, 2.0, -0.1, step=0.05)
        failed_subjects = st.number_input("Failed subjects", 0, 20, 1)
        repeated_terms = st.number_input("Repeated terms", 0, 10, 0)
        fee_delay_days = st.number_input("Fee payment delay (days)", 0, 365, 20)
    with col2:
        scholarship = st.checkbox("Has scholarship")
        commute_km = st.number_input("Commute distance (km)", 0.0, 300.0, 12.0)
        part_time_hours_week = st.slider("Part-time work (hours/week)", 0, 80, 10)
        lms_logins_week = st.number_input("LMS logins per week", 0, 100, 7)
        assignments_submitted_pct = st.slider("Assignments submitted (%)", 0, 100, 68)
        extracurricular = st.checkbox("Extracurricular involvement")
        hostel_resident = st.checkbox("Hostel resident")
        family_support_score = st.slider("Family support (1-5)", 1, 5, 3)
    submitted = st.form_submit_button("Predict dropout risk")

if submitted:
    profile = {
        "age": int(age),
        "study_level": study_level,
        "institution_type": institution_type,
        "attendance_pct": float(attendance_pct),
        "current_gpa": float(current_gpa),
        "gpa_trend": float(gpa_trend),
        "failed_subjects": int(failed_subjects),
        "repeated_terms": int(repeated_terms),
        "fee_delay_days": int(fee_delay_days),
        "scholarship": bool(scholarship),
        "commute_km": float(commute_km),
        "part_time_hours_week": float(part_time_hours_week),
        "lms_logins_week": int(lms_logins_week),
        "assignments_submitted_pct": float(assignments_submitted_pct),
        "extracurricular": bool(extracurricular),
        "hostel_resident": bool(hostel_resident),
        "family_support_score": int(family_support_score),
    }
    result = predict_student(profile)
    band = result["risk_band"]
    colour = {"low": "green", "medium": "orange", "high": "red", "critical": "red"}[band]
    st.markdown(
        f"### Dropout probability: **{result['dropout_probability']:.0%}** "
        f"— risk band: :{colour}[**{band.upper()}**]"
    )
    if result["top_factors"]:
        st.subheader("Top contributing factors")
        for factor in result["top_factors"]:
            st.write(f"- **{factor['label']}** — {factor['explanation']} "
                     f"(risk-score contribution +{factor['impact']:.2f})")
    st.subheader("Recommended interventions")
    for action in result["recommended_interventions"]:
        st.write(f"- {action}")
    st.caption(f"Model used: {result['model_used']} · Synthetic-data demo — human review required.")
