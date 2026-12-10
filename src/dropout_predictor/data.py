"""Synthetic student dataset generation.

No real student data is used anywhere in this project. The generator below
creates a fully synthetic cohort whose feature relationships mirror the
patterns education researchers consistently report for dropout risk in
Pakistan and similar contexts:

* disengagement shows up together — low attendance, few LMS logins and
  missing assignments tend to occur in the same students;
* financial stress shows up together — late fee payments and long part-time
  work hours tend to occur in the same students;
* academic struggle compounds — low GPA, a falling GPA trend, failed
  subjects and repeated terms cluster together.

Three latent traits (engagement, financial stress, academic ability) drive
the observed features, and the dropout label is sampled from a logistic
model over those features plus noise, so the prediction task is realistic
but not trivially separable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_COLUMN = "dropout"

STUDY_LEVELS = ["school", "college", "university"]
INSTITUTION_TYPES = ["public", "private"]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def generate_students(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generate ``n`` synthetic students with a dropout label.

    Args:
        n: Number of students to generate.
        seed: Random seed; the same seed always produces the same cohort.

    Returns:
        DataFrame with one row per student: an id, the profile features
        described in :mod:`dropout_predictor.schemas`, and the binary
        ``dropout`` target (1 = left before completing the programme).
    """
    if n <= 0:
        raise ValueError("n must be a positive integer")
    rng = np.random.default_rng(seed)

    # --- latent traits ---------------------------------------------------
    engagement = rng.normal(0.0, 1.0, n)
    financial_stress = rng.normal(0.0, 1.0, n)
    ability = rng.normal(0.0, 1.0, n)

    # --- demographics ------------------------------------------------------
    study_level = rng.choice(STUDY_LEVELS, size=n, p=[0.30, 0.35, 0.35])
    age = np.where(
        study_level == "school",
        rng.normal(16.0, 1.2, n),
        np.where(
            study_level == "college",
            rng.normal(18.5, 1.3, n),
            rng.normal(21.5, 2.2, n),
        ),
    )
    age = np.clip(np.round(age), 14, 32).astype(int)
    institution_type = rng.choice(INSTITUTION_TYPES, size=n, p=[0.65, 0.35])
    hostel_resident = rng.random(n) < 0.25

    # --- academic signals --------------------------------------------------
    attendance_pct = np.clip(
        78 + 12 * engagement - 4 * financial_stress + rng.normal(0, 8, n), 5, 100
    )
    current_gpa = np.clip(
        2.7 + 0.45 * ability + 0.25 * engagement + rng.normal(0, 0.35, n), 0.0, 4.0
    )
    gpa_trend = np.clip(
        0.15 * engagement + 0.10 * ability - 0.10 * financial_stress
        + rng.normal(0, 0.35, n),
        -2.0,
        2.0,
    )
    failed_subjects = np.clip(
        rng.poisson(np.exp(0.2 - 0.5 * ability - 0.3 * engagement)), 0, 6
    )
    repeated_terms = np.clip(rng.poisson(np.exp(-1.2 - 0.4 * ability)), 0, 3)
    assignments_submitted_pct = np.clip(
        72 + 16 * engagement + 6 * ability + rng.normal(0, 10, n), 0, 100
    )
    lms_logins_week = np.clip(
        np.round(9 + 5 * engagement + rng.normal(0, 3.5, n)), 0, 30
    ).astype(int)

    # --- financial / life signals ------------------------------------------
    scholarship = rng.random(n) < _sigmoid(
        -0.8 + 0.6 * ability - 0.3 * financial_stress
    )
    fee_delay_days = np.clip(
        np.exp(2.6 + 0.7 * financial_stress + rng.normal(0, 0.7, n)) - 8, 0, 180
    )
    fee_delay_days = np.where(scholarship, fee_delay_days * 0.4, fee_delay_days)
    fee_delay_days = np.round(fee_delay_days).astype(int)

    commute_km = np.clip(np.exp(1.8 + rng.normal(0, 0.8, n)), 0.5, 80)
    commute_km = np.where(hostel_resident, rng.uniform(0.2, 3.0, n), commute_km)

    part_time_hours_week = np.clip(
        6 + 7 * financial_stress + rng.normal(0, 5, n), 0, 40
    )
    part_time_hours_week = np.where(
        rng.random(n) < 0.35, 0.0, part_time_hours_week
    )

    extracurricular = rng.random(n) < _sigmoid(-0.3 + 0.5 * engagement)
    family_support_score = np.clip(
        np.round(3.2 + 0.5 * engagement - 0.4 * financial_stress
                 + rng.normal(0, 0.9, n)),
        1,
        5,
    ).astype(int)

    # --- dropout label -------------------------------------------------------
    logit = (
        -2.7
        - 0.035 * (attendance_pct - 75)
        - 0.90 * (current_gpa - 2.7)
        - 0.80 * gpa_trend
        + 0.45 * failed_subjects
        + 0.55 * repeated_terms
        + 0.012 * fee_delay_days
        - 0.50 * scholarship.astype(float)
        + 0.020 * commute_km
        + 0.045 * part_time_hours_week
        - 0.06 * lms_logins_week
        - 0.02 * (assignments_submitted_pct - 70)
        - 0.35 * extracurricular.astype(float)
        - 0.30 * (family_support_score - 3)
        + rng.normal(0, 0.55, n)
    )
    dropout = (rng.random(n) < _sigmoid(logit)).astype(int)

    frame = pd.DataFrame(
        {
            "student_id": [f"STU-{i + 1:05d}" for i in range(n)],
            "age": age,
            "study_level": study_level,
            "institution_type": institution_type,
            "attendance_pct": np.round(attendance_pct, 1),
            "current_gpa": np.round(current_gpa, 2),
            "gpa_trend": np.round(gpa_trend, 2),
            "failed_subjects": failed_subjects.astype(int),
            "repeated_terms": repeated_terms.astype(int),
            "fee_delay_days": fee_delay_days,
            "scholarship": scholarship,
            "commute_km": np.round(commute_km, 1),
            "part_time_hours_week": np.round(part_time_hours_week, 1),
            "lms_logins_week": lms_logins_week,
            "assignments_submitted_pct": np.round(assignments_submitted_pct, 1),
            "extracurricular": extracurricular,
            "hostel_resident": hostel_resident,
            "family_support_score": family_support_score,
            TARGET_COLUMN: dropout,
        }
    )
    return frame
