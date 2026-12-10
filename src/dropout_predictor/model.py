"""Model training: logistic regression vs random forest.

Both candidate models are trained on the synthetic cohort and compared on a
stratified hold-out split. The serving model is whichever wins on ROC-AUC
(unless ``MODEL_TYPE`` forces one). Training is fast (a few thousand rows),
so the bundle is trained on first use and cached in memory; it can also be
persisted to disk with :func:`save_bundle` / :func:`load_bundle`.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import get_settings
from .data import TARGET_COLUMN, generate_students
from .features import FEATURE_COLUMNS, build_feature_frame

LOGISTIC_REGRESSION = "logistic_regression"
RANDOM_FOREST = "random_forest"


@dataclass
class ModelBundle:
    """Everything needed to serve predictions."""

    models: dict[str, Any]
    metrics: dict[str, dict[str, float]]
    confusion_matrices: dict[str, list[list[int]]]
    serving_model_name: str
    feature_columns: list[str]
    feature_medians: dict[str, float]
    profile_medians: dict[str, Any]
    training_samples: int
    training_dropout_rate: float
    random_seed: int = field(default=42)

    @property
    def serving_model(self) -> Any:
        return self.models[self.serving_model_name]


def _candidate_models(seed: int) -> dict[str, Any]:
    return {
        LOGISTIC_REGRESSION: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, class_weight="balanced"),
                ),
            ]
        ),
        RANDOM_FOREST: RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
    }


def _evaluate(model: Any, x_test: pd.DataFrame, y_test: pd.Series) -> tuple[dict[str, float], list[list[int]]]:
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
    }
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()
    return metrics, matrix


def train_models(
    frame: pd.DataFrame,
    *,
    seed: int = 42,
    model_type: str = "auto",
    test_frame: pd.DataFrame | None = None,
) -> ModelBundle:
    """Train both candidate models and pick the serving model.

    Args:
        frame: Training cohort including the ``dropout`` target column.
        seed: Random seed for the split and the random forest.
        model_type: ``"auto"`` (best hold-out ROC-AUC wins) or a model name.
        test_frame: Optional separate evaluation cohort. When omitted, a
            stratified 25% hold-out split of ``frame`` is used.

    Returns:
        A :class:`ModelBundle` with fitted models and hold-out metrics.
    """
    if test_frame is None:
        train_frame, eval_frame = train_test_split(
            frame, test_size=0.25, random_state=seed, stratify=frame[TARGET_COLUMN]
        )
    else:
        train_frame, eval_frame = frame, test_frame

    x_train = build_feature_frame(train_frame)
    y_train = train_frame[TARGET_COLUMN].astype(int)
    x_eval = build_feature_frame(eval_frame)
    y_eval = eval_frame[TARGET_COLUMN].astype(int)

    models = _candidate_models(seed)
    metrics: dict[str, dict[str, float]] = {}
    matrices: dict[str, list[list[int]]] = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        metrics[name], matrices[name] = _evaluate(model, x_eval, y_eval)

    if model_type in models:
        serving = model_type
    else:
        serving = max(metrics, key=lambda name: metrics[name]["roc_auc"])

    profile_medians: dict[str, Any] = {}
    for column in train_frame.columns:
        if column in {"student_id", TARGET_COLUMN}:
            continue
        if train_frame[column].dtype == bool:
            profile_medians[column] = bool(train_frame[column].mode().iloc[0])
        elif pd.api.types.is_numeric_dtype(train_frame[column]):
            profile_medians[column] = float(train_frame[column].median())
        else:
            profile_medians[column] = str(train_frame[column].mode().iloc[0])

    return ModelBundle(
        models=models,
        metrics=metrics,
        confusion_matrices=matrices,
        serving_model_name=serving,
        feature_columns=list(FEATURE_COLUMNS),
        feature_medians={c: float(x_train[c].median()) for c in FEATURE_COLUMNS},
        profile_medians=profile_medians,
        training_samples=int(len(train_frame)),
        training_dropout_rate=float(y_train.mean()),
        random_seed=seed,
    )


@lru_cache(maxsize=1)
def get_bundle() -> ModelBundle:
    """Train (once) and return the serving bundle from current settings."""
    settings = get_settings()
    frame = generate_students(n=settings.n_train_samples, seed=settings.random_seed)
    return train_models(frame, seed=settings.random_seed, model_type=settings.model_type)


def save_bundle(bundle: ModelBundle, path: str | Path) -> Path:
    """Persist a trained bundle to ``path`` with pickle."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        pickle.dump(bundle, handle)
    return target


def load_bundle(path: str | Path) -> ModelBundle:
    """Load a bundle previously written by :func:`save_bundle`."""
    with Path(path).open("rb") as handle:
        bundle = pickle.load(handle)
    if not isinstance(bundle, ModelBundle):
        raise TypeError(f"{path} does not contain a ModelBundle")
    return bundle
