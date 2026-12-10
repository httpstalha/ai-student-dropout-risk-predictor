"""Tests for the command-line interface."""

import json

import pandas as pd

from dropout_predictor.cli import main
from dropout_predictor.data import generate_students
from tests.profiles import HIGH_RISK_PROFILE


def test_cli_info(capsys):
    assert main(["info"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["serving_model"] in {"logistic_regression", "random_forest"}
    assert body["training_samples"] > 0


def test_cli_demo_low_and_high(capsys):
    assert main(["predict", "--demo", "low"]) == 0
    low = json.loads(capsys.readouterr().out)
    assert main(["predict", "--demo", "high"]) == 0
    high = json.loads(capsys.readouterr().out)
    assert low["risk_band"] == "low"
    assert high["risk_band"] in {"high", "critical"}
    assert high["dropout_probability"] > low["dropout_probability"]


def test_cli_predict_from_json_file(tmp_path, capsys):
    input_path = tmp_path / "student.json"
    input_path.write_text(json.dumps(HIGH_RISK_PROFILE), encoding="utf-8")
    assert main(["predict", "--input", str(input_path)]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["top_factors"]
    assert body["recommended_interventions"]


def test_cli_predict_without_input_fails(capsys):
    assert main(["predict"]) == 2


def test_cli_batch_csv(tmp_path, capsys):
    frame = generate_students(n=25, seed=11).drop(columns=["dropout"])
    input_path = tmp_path / "students.csv"
    output_path = tmp_path / "scored.csv"
    frame.to_csv(input_path, index=False)
    assert main(["batch", "--input", str(input_path), "--output", str(output_path)]) == 0
    scored = pd.read_csv(output_path)
    assert len(scored) == 25
    assert scored["dropout_probability"].between(0, 1).all()
    assert set(scored["risk_band"]) <= {"low", "medium", "high", "critical"}
    assert "Scored 25 students" in capsys.readouterr().out


def test_cli_batch_missing_column_fails(tmp_path):
    frame = generate_students(n=5, seed=3).drop(columns=["dropout", "attendance_pct"])
    input_path = tmp_path / "bad.csv"
    frame.to_csv(input_path, index=False)
    assert main(["batch", "--input", str(input_path), "--output", str(tmp_path / "o.csv")]) == 2
