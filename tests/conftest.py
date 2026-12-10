"""Shared fixtures: one trained bundle reused across the suite."""

from __future__ import annotations

import pytest

from dropout_predictor.data import generate_students
from dropout_predictor.model import train_models


@pytest.fixture(scope="session")
def cohort():
    """A synthetic cohort for data/feature tests."""
    return generate_students(n=1500, seed=123)


@pytest.fixture(scope="session")
def bundle(cohort):
    """Both candidate models trained once for model/predictor tests."""
    return train_models(cohort, seed=123)
