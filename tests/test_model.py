"""Tests for model training and persistence."""

from dropout_predictor.features import FEATURE_COLUMNS
from dropout_predictor.model import (
    LOGISTIC_REGRESSION,
    RANDOM_FOREST,
    load_bundle,
    save_bundle,
    train_models,
)
from tests.profiles import HIGH_RISK_PROFILE, LOW_RISK_PROFILE


def test_both_candidate_models_trained(bundle):
    assert set(bundle.models) == {LOGISTIC_REGRESSION, RANDOM_FOREST}
    assert set(bundle.metrics) == {LOGISTIC_REGRESSION, RANDOM_FOREST}


def test_metrics_are_valid_probabilities(bundle):
    for metrics in bundle.metrics.values():
        for value in metrics.values():
            assert 0.0 <= value <= 1.0


def test_both_models_beat_chance_comfortably(bundle):
    for name, metrics in bundle.metrics.items():
        assert metrics["roc_auc"] > 0.75, name


def test_auto_serving_model_has_best_auc(bundle):
    best = max(bundle.metrics, key=lambda name: bundle.metrics[name]["roc_auc"])
    assert bundle.serving_model_name == best


def test_forced_model_type_is_respected(cohort):
    forced = train_models(cohort, seed=5, model_type=LOGISTIC_REGRESSION)
    assert forced.serving_model_name == LOGISTIC_REGRESSION


def test_confusion_matrices_cover_holdout(bundle, cohort):
    holdout_size = round(len(cohort) * 0.25)
    for matrix in bundle.confusion_matrices.values():
        assert sum(sum(row) for row in matrix) == holdout_size


def test_bundle_metadata(bundle):
    assert bundle.feature_columns == FEATURE_COLUMNS
    assert set(bundle.feature_medians) == set(FEATURE_COLUMNS)
    assert 0.0 < bundle.training_dropout_rate < 0.5
    assert bundle.training_samples > 0


def test_serving_model_ranks_high_risk_above_low_risk(bundle):
    from dropout_predictor.features import build_feature_frame

    frame = build_feature_frame([LOW_RISK_PROFILE, HIGH_RISK_PROFILE])
    probabilities = bundle.serving_model.predict_proba(frame)[:, 1]
    assert probabilities[1] > probabilities[0]


def test_save_and_load_roundtrip(bundle, tmp_path):
    path = save_bundle(bundle, tmp_path / "bundle.pkl")
    loaded = load_bundle(path)
    assert loaded.serving_model_name == bundle.serving_model_name
    from dropout_predictor.features import build_feature_frame

    frame = build_feature_frame([HIGH_RISK_PROFILE])
    assert loaded.serving_model.predict_proba(frame)[0, 1] == (
        bundle.serving_model.predict_proba(frame)[0, 1]
    )
