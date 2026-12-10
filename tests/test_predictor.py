"""Tests for prediction, bands, explanations and interventions."""

from dropout_predictor.config import Settings
from dropout_predictor.predictor import predict_batch, predict_student, risk_band
from tests.profiles import FEE_DELAY_PROFILE, HIGH_RISK_PROFILE, LOW_RISK_PROFILE


def test_low_risk_profile_scores_low(bundle):
    result = predict_student(LOW_RISK_PROFILE, bundle=bundle)
    assert result["risk_band"] == "low"
    assert result["dropout_probability"] < 0.15


def test_high_risk_profile_scores_high(bundle):
    result = predict_student(HIGH_RISK_PROFILE, bundle=bundle)
    assert result["risk_band"] in {"high", "critical"}
    assert result["dropout_probability"] > 0.35


def test_probability_within_bounds(bundle):
    for profile in (LOW_RISK_PROFILE, HIGH_RISK_PROFILE, FEE_DELAY_PROFILE):
        result = predict_student(profile, bundle=bundle)
        assert 0.0 <= result["dropout_probability"] <= 1.0


def test_top_factors_sorted_by_impact(bundle):
    result = predict_student(HIGH_RISK_PROFILE, bundle=bundle)
    impacts = [factor["impact"] for factor in result["top_factors"]]
    assert impacts == sorted(impacts, reverse=True)
    assert len(impacts) >= 2


def test_top_factors_have_explanations(bundle):
    result = predict_student(HIGH_RISK_PROFILE, bundle=bundle)
    for factor in result["top_factors"]:
        assert factor["label"]
        assert factor["explanation"]
        assert factor["impact"] > 0


def test_top_n_is_respected(bundle):
    result = predict_student(HIGH_RISK_PROFILE, bundle=bundle, top_n=2)
    assert len(result["top_factors"]) <= 2


def test_fee_delay_triggers_instalment_intervention(bundle):
    result = predict_student(FEE_DELAY_PROFILE, bundle=bundle)
    joined = " ".join(result["recommended_interventions"]).lower()
    assert "instalment" in joined


def test_critical_band_recommends_urgent_meeting(bundle):
    result = predict_student(HIGH_RISK_PROFILE, bundle=bundle)
    if result["risk_band"] == "critical":
        joined = " ".join(result["recommended_interventions"]).lower()
        assert "within one week" in joined


def test_interventions_always_present(bundle):
    for profile in (LOW_RISK_PROFILE, HIGH_RISK_PROFILE):
        result = predict_student(profile, bundle=bundle)
        assert len(result["recommended_interventions"]) >= 1


def test_risk_band_thresholds():
    settings = Settings()
    assert risk_band(0.0, settings) == "low"
    assert risk_band(0.14, settings) == "low"
    assert risk_band(0.15, settings) == "medium"
    assert risk_band(0.35, settings) == "high"
    assert risk_band(0.60, settings) == "critical"
    assert risk_band(1.0, settings) == "critical"


def test_batch_preserves_order(bundle):
    results = predict_batch(
        [LOW_RISK_PROFILE, HIGH_RISK_PROFILE, FEE_DELAY_PROFILE], bundle=bundle
    )
    assert len(results) == 3
    assert results[0]["dropout_probability"] < results[1]["dropout_probability"]


def test_model_used_is_reported(bundle):
    result = predict_student(LOW_RISK_PROFILE, bundle=bundle)
    assert result["model_used"] == bundle.serving_model_name
