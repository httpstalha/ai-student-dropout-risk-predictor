"""Tests for feature engineering."""

import pytest

from dropout_predictor.features import (
    FEATURE_COLUMNS,
    build_feature_frame,
    profile_to_frame,
)
from tests.profiles import HIGH_RISK_PROFILE, LOW_RISK_PROFILE


def test_feature_columns_exact_and_ordered(cohort):
    frame = build_feature_frame(cohort)
    assert list(frame.columns) == FEATURE_COLUMNS
    assert len(frame) == len(cohort)


def test_all_features_numeric(cohort):
    frame = build_feature_frame(cohort)
    assert all(str(dtype) == "float64" for dtype in frame.dtypes)


def test_one_hot_groups_sum_to_one(cohort):
    frame = build_feature_frame(cohort)
    study = frame[["study_level_school", "study_level_college", "study_level_university"]]
    institution = frame[["institution_type_public", "institution_type_private"]]
    assert (study.sum(axis=1) == 1).all()
    assert (institution.sum(axis=1) == 1).all()


def test_booleans_become_zero_one():
    frame = profile_to_frame(LOW_RISK_PROFILE)
    assert frame.iloc[0]["scholarship"] == 1.0
    assert frame.iloc[0]["hostel_resident"] == 0.0
    assert frame.iloc[0]["study_level_university"] == 1.0
    assert frame.iloc[0]["study_level_school"] == 0.0


def test_extra_columns_ignored(cohort):
    with_extra = cohort.copy()
    with_extra["some_note"] = "ignore me"
    frame = build_feature_frame(with_extra)
    assert list(frame.columns) == FEATURE_COLUMNS


def test_missing_field_raises():
    profile = dict(LOW_RISK_PROFILE)
    del profile["attendance_pct"]
    with pytest.raises(ValueError, match="attendance_pct"):
        profile_to_frame(profile)


def test_unknown_category_raises():
    profile = dict(HIGH_RISK_PROFILE, study_level="phd")
    with pytest.raises(ValueError, match="study_level"):
        profile_to_frame(profile)


def test_batch_of_mappings():
    frame = build_feature_frame([LOW_RISK_PROFILE, HIGH_RISK_PROFILE])
    assert len(frame) == 2
    assert frame.iloc[0]["attendance_pct"] == 95.0
    assert frame.iloc[1]["attendance_pct"] == 42.0
