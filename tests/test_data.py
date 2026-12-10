"""Tests for the synthetic data generator."""

import pandas as pd
import pytest

from dropout_predictor.data import TARGET_COLUMN, generate_students
from dropout_predictor.features import PROFILE_FIELDS


def test_generate_shape_and_columns(cohort):
    assert len(cohort) == 1500
    for field in PROFILE_FIELDS:
        assert field in cohort.columns
    assert TARGET_COLUMN in cohort.columns
    assert "student_id" in cohort.columns


def test_student_ids_unique(cohort):
    assert cohort["student_id"].is_unique


def test_dropout_rate_is_plausible(cohort):
    rate = cohort[TARGET_COLUMN].mean()
    assert 0.05 < rate < 0.35


def test_target_is_binary(cohort):
    assert set(cohort[TARGET_COLUMN].unique()) <= {0, 1}


def test_same_seed_reproduces_cohort():
    first = generate_students(n=200, seed=99)
    second = generate_students(n=200, seed=99)
    pd.testing.assert_frame_equal(first, second)


def test_different_seed_differs():
    first = generate_students(n=200, seed=1)
    second = generate_students(n=200, seed=2)
    assert not first["attendance_pct"].equals(second["attendance_pct"])


def test_feature_ranges(cohort):
    assert cohort["attendance_pct"].between(0, 100).all()
    assert cohort["current_gpa"].between(0, 4).all()
    assert cohort["assignments_submitted_pct"].between(0, 100).all()
    assert cohort["family_support_score"].between(1, 5).all()
    assert (cohort["fee_delay_days"] >= 0).all()
    assert (cohort["commute_km"] >= 0).all()


def test_categories_are_valid(cohort):
    assert set(cohort["study_level"]) <= {"school", "college", "university"}
    assert set(cohort["institution_type"]) <= {"public", "private"}


def test_no_missing_values(cohort):
    assert not cohort.isna().any().any()


def test_attendance_negatively_correlates_with_dropout(cohort):
    assert cohort["attendance_pct"].corr(cohort[TARGET_COLUMN]) < -0.15


def test_fee_delay_positively_correlates_with_dropout(cohort):
    assert cohort["fee_delay_days"].corr(cohort[TARGET_COLUMN]) > 0.05


def test_invalid_n_raises():
    with pytest.raises(ValueError):
        generate_students(n=0)
