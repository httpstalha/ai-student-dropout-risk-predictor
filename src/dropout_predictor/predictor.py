"""Prediction, explanation and intervention recommendations.

Explanations use a model-agnostic occlusion method: each profile signal is
replaced, one at a time, with the typical (median/mode) value from the
training cohort, and the drop in predicted log-odds is that signal's
estimated contribution to this student's risk. Log-odds are used instead of
raw probability so contributions stay meaningful even when the predicted
probability saturates near 0 or 1. The largest positive contributions are
reported as the top factors, and each factor maps to a concrete
intervention a counsellor or administrator can actually offer.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .config import Settings, get_settings
from .features import FEATURE_LABELS, PROFILE_FIELDS, build_feature_frame
from .model import ModelBundle, get_bundle

# Intervention offered when a given signal is among the top risk factors.
FACTOR_INTERVENTIONS: dict[str, str] = {
    "attendance_pct": "Put the student on weekly attendance monitoring and check in after any missed week.",
    "current_gpa": "Offer subject tutoring / remedial classes and a study-plan review with a teacher.",
    "gpa_trend": "Schedule an academic review to find why grades are falling this term.",
    "failed_subjects": "Enrol the student in tutoring for failed subjects and plan re-sit preparation.",
    "repeated_terms": "Assign an academic mentor and agree a realistic completion plan for repeated terms.",
    "fee_delay_days": "Offer a fee instalment plan and review eligibility for financial aid or a hardship grant.",
    "scholarship": "Review scholarship and financial-aid eligibility with the student.",
    "commute_km": "Discuss transport support, timetable clustering, or hostel options to cut commute burden.",
    "part_time_hours_week": "Discuss timetable flexibility so part-time work does not clash with classes.",
    "lms_logins_week": "Check LMS access/device issues and set a weekly online-engagement check-in.",
    "assignments_submitted_pct": "Agree an assignment catch-up plan with deadline reminders from a mentor.",
    "family_support_score": "Invite the family/guardian to a counsellor meeting to build a support plan.",
    "extracurricular": "Connect the student with a society, sports team, or peer group to build belonging.",
    "hostel_resident": "Review hostel/accommodation support and check for homesickness or adjustment issues.",
    "age": "Offer age-appropriate mentoring and check for work/family responsibilities affecting study.",
    "study_level": "Confirm the programme level still fits the student's goals; discuss transfer options if not.",
    "institution_type": "Review what institutional support (aid, transport, tutoring) the student can access.",
}

# Actions triggered by the overall risk band, regardless of factors.
BAND_INTERVENTIONS: dict[str, list[str]] = {
    "low": ["No action needed; keep the student in routine term monitoring."],
    "medium": [
        "Flag for counsellor awareness and re-check signals next month.",
    ],
    "high": [
        "Book a counsellor meeting within two weeks to agree a support plan.",
    ],
    "critical": [
        "Book a counsellor meeting within one week — this student is at immediate risk of leaving.",
        "Notify the class teacher / programme coordinator so support is coordinated.",
    ],
}


def risk_band(probability: float, settings: Settings | None = None) -> str:
    """Map a dropout probability to a low/medium/high/critical band."""
    cfg = settings or get_settings()
    if probability >= cfg.critical_threshold:
        return "critical"
    if probability >= cfg.high_threshold:
        return "high"
    if probability >= cfg.medium_threshold:
        return "medium"
    return "low"


def _explain_factor(feature: str, value: Any, typical: Any) -> str:
    label = FEATURE_LABELS.get(feature, feature)
    if isinstance(value, bool):
        return f"{label}: {'yes' if value else 'no'} (typical student: {'yes' if typical else 'no'})"
    if isinstance(value, (int, float)) and isinstance(typical, (int, float)):
        return f"{label} is {value:g}, compared with a typical value of {typical:g}"
    return f"{label}: {value} (most common: {typical})"


def predict_student(
    profile: Mapping[str, Any],
    bundle: ModelBundle | None = None,
    settings: Settings | None = None,
    top_n: int = 4,
) -> dict[str, Any]:
    """Predict dropout risk for one student profile.

    Returns a dict with ``dropout_probability``, ``risk_band``,
    ``model_used``, ``top_factors`` (each with feature, label, value,
    impact and a plain-language explanation) and
    ``recommended_interventions``.
    """
    bundle = bundle or get_bundle()
    cfg = settings or get_settings()
    profile = {field: profile[field] for field in PROFILE_FIELDS}

    frame = build_feature_frame([profile])
    probability = float(bundle.serving_model.predict_proba(frame)[0, 1])
    band = risk_band(probability, cfg)

    # Occlusion explanations: swap each signal for its typical value and
    # measure how much the predicted log-odds fall.
    def log_odds(p: float) -> float:
        p = min(max(p, 1e-9), 1 - 1e-9)
        return math.log(p / (1 - p))

    variants: list[dict[str, Any]] = []
    for field in PROFILE_FIELDS:
        variant = dict(profile)
        variant[field] = bundle.profile_medians[field]
        variants.append(variant)
    variant_probabilities = bundle.serving_model.predict_proba(
        build_feature_frame(variants)
    )[:, 1]

    base_log_odds = log_odds(probability)
    factors: list[dict[str, Any]] = []
    for field, variant_probability in zip(PROFILE_FIELDS, variant_probabilities):
        impact = base_log_odds - log_odds(float(variant_probability))
        if impact > 0.05:  # only report signals materially raising risk
            factors.append(
                {
                    "feature": field,
                    "label": FEATURE_LABELS.get(field, field),
                    "value": profile[field],
                    "impact": round(impact, 4),
                    "explanation": _explain_factor(
                        field, profile[field], bundle.profile_medians[field]
                    ),
                }
            )
    factors.sort(key=lambda item: item["impact"], reverse=True)
    top_factors = factors[:top_n]

    interventions: list[str] = list(BAND_INTERVENTIONS[band])
    for factor in top_factors:
        action = FACTOR_INTERVENTIONS.get(factor["feature"])
        if action and action not in interventions:
            interventions.append(action)

    return {
        "dropout_probability": round(probability, 4),
        "risk_band": band,
        "model_used": bundle.serving_model_name,
        "top_factors": top_factors,
        "recommended_interventions": interventions,
    }


def predict_batch(
    profiles: Sequence[Mapping[str, Any]],
    bundle: ModelBundle | None = None,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Predict dropout risk for many students, preserving input order."""
    bundle = bundle or get_bundle()
    return [predict_student(p, bundle=bundle, settings=settings) for p in profiles]
