"""Runtime configuration for the dropout risk predictor.

Settings are read from environment variables (see ``.env.example``) with
sensible defaults so the project runs out of the box with no setup.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Settings:
    """Application settings.

    Attributes:
        model_type: Which model serves predictions: ``"auto"`` picks the
            model with the best hold-out ROC-AUC, or force
            ``"logistic_regression"`` / ``"random_forest"``.
        random_seed: Seed for synthetic data generation and model training.
        n_train_samples: Size of the synthetic training set generated on load.
        medium_threshold: Probability at/above which risk is "medium".
        high_threshold: Probability at/above which risk is "high".
        critical_threshold: Probability at/above which risk is "critical".
    """

    model_type: str = "auto"
    random_seed: int = 42
    n_train_samples: int = 3000
    medium_threshold: float = 0.15
    high_threshold: float = 0.35
    critical_threshold: float = 0.60


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings built from the environment."""
    defaults = Settings()
    model_type = os.getenv("MODEL_TYPE", defaults.model_type).strip().lower()
    if model_type not in {"auto", "logistic_regression", "random_forest"}:
        model_type = "auto"
    return Settings(
        model_type=model_type,
        random_seed=_env_int("RANDOM_SEED", defaults.random_seed),
        n_train_samples=_env_int("N_TRAIN_SAMPLES", defaults.n_train_samples),
        medium_threshold=_env_float("MEDIUM_THRESHOLD", defaults.medium_threshold),
        high_threshold=_env_float("HIGH_THRESHOLD", defaults.high_threshold),
        critical_threshold=_env_float(
            "CRITICAL_THRESHOLD", defaults.critical_threshold
        ),
    )
