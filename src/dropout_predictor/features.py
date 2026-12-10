"""Feature engineering: turn student profiles into a fixed numeric matrix.

The transformation is deliberately simple and deterministic — numeric
features pass through, booleans become 0/1 and the two categorical features
are one-hot encoded against a fixed category list — so training, the API,
the CLI and the Streamlit UI all see exactly the same columns in exactly
the same order.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd

from .data import INSTITUTION_TYPES, STUDY_LEVELS

NUMERIC_FEATURES: list[str] = [
    "age",
    "attendance_pct",
    "current_gpa",
    "gpa_trend",
    "failed_subjects",
    "repeated_terms",
    "fee_delay_days",
    "commute_km",
    "part_time_hours_week",
    "lms_logins_week",
    "assignments_submitted_pct",
    "family_support_score",
]

BOOLEAN_FEATURES: list[str] = [
    "scholarship",
    "extracurricular",
    "hostel_resident",
]

CATEGORICAL_FEATURES: dict[str, list[str]] = {
    "study_level": STUDY_LEVELS,
    "institution_type": INSTITUTION_TYPES,
}

# Raw profile fields a caller must supply (everything except the target/id).
PROFILE_FIELDS: list[str] = (
    NUMERIC_FEATURES + BOOLEAN_FEATURES + list(CATEGORICAL_FEATURES)
)

# Fixed model-input column order.
FEATURE_COLUMNS: list[str] = (
    NUMERIC_FEATURES
    + BOOLEAN_FEATURES
    + [
        f"{field}_{category}"
        for field, categories in CATEGORICAL_FEATURES.items()
        for category in categories
    ]
)

# Human-readable labels used in explanations and the UI.
FEATURE_LABELS: dict[str, str] = {
    "age": "Age",
    "attendance_pct": "Attendance (%)",
    "current_gpa": "Current GPA",
    "gpa_trend": "GPA trend (last two terms)",
    "failed_subjects": "Failed subjects",
    "repeated_terms": "Repeated terms",
    "fee_delay_days": "Fee payment delay (days)",
    "commute_km": "Commute distance (km)",
    "part_time_hours_week": "Part-time work (hours/week)",
    "lms_logins_week": "LMS logins per week",
    "assignments_submitted_pct": "Assignments submitted (%)",
    "family_support_score": "Family support (1-5)",
    "scholarship": "Has scholarship",
    "extracurricular": "Extracurricular involvement",
    "hostel_resident": "Hostel resident",
    "study_level": "Study level",
    "institution_type": "Institution type",
}


def build_feature_frame(records: pd.DataFrame | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Convert student profiles into the fixed numeric feature matrix.

    Args:
        records: A DataFrame of profiles (extra columns such as
            ``student_id`` or the target are ignored) or a sequence of
            profile mappings.

    Returns:
        DataFrame with exactly :data:`FEATURE_COLUMNS`, all numeric.

    Raises:
        ValueError: If a required profile field is missing, or a categorical
            field holds an unknown category.
    """
    frame = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))

    missing = [field for field in PROFILE_FIELDS if field not in frame.columns]
    if missing:
        raise ValueError(f"Missing required profile field(s): {', '.join(missing)}")

    out = pd.DataFrame(index=frame.index)
    for column in NUMERIC_FEATURES:
        out[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
    for column in BOOLEAN_FEATURES:
        out[column] = frame[column].astype(bool).astype(float)
    for field, categories in CATEGORICAL_FEATURES.items():
        values = frame[field].astype(str)
        unknown = sorted(set(values) - set(categories))
        if unknown:
            raise ValueError(
                f"Unknown {field} value(s): {', '.join(unknown)} "
                f"(expected one of: {', '.join(categories)})"
            )
        for category in categories:
            out[f"{field}_{category}"] = (values == category).astype(float)

    return out[FEATURE_COLUMNS]


def profile_to_frame(profile: Mapping[str, Any]) -> pd.DataFrame:
    """Convert a single student profile mapping to a one-row feature frame."""
    return build_feature_frame([dict(profile)])
