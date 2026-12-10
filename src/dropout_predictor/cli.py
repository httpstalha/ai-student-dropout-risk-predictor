"""Command-line interface for the dropout risk predictor.

Examples::

    python -m dropout_predictor.cli info
    python -m dropout_predictor.cli predict --demo high
    python -m dropout_predictor.cli predict --input student.json
    python -m dropout_predictor.cli batch --input students.csv --output scored.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from .config import get_settings
from .features import PROFILE_FIELDS
from .model import get_bundle
from .predictor import predict_batch, predict_student
from .schemas import StudentProfile

DEMO_PROFILES: dict[str, dict[str, Any]] = {
    "low": {
        "age": 20,
        "study_level": "university",
        "institution_type": "public",
        "attendance_pct": 94.0,
        "current_gpa": 3.6,
        "gpa_trend": 0.2,
        "failed_subjects": 0,
        "repeated_terms": 0,
        "fee_delay_days": 0,
        "scholarship": True,
        "commute_km": 4.0,
        "part_time_hours_week": 0.0,
        "lms_logins_week": 16,
        "assignments_submitted_pct": 98.0,
        "extracurricular": True,
        "hostel_resident": False,
        "family_support_score": 5,
    },
    "high": {
        "age": 21,
        "study_level": "university",
        "institution_type": "private",
        "attendance_pct": 48.0,
        "current_gpa": 1.7,
        "gpa_trend": -0.6,
        "failed_subjects": 3,
        "repeated_terms": 1,
        "fee_delay_days": 75,
        "scholarship": False,
        "commute_km": 32.0,
        "part_time_hours_week": 28.0,
        "lms_logins_week": 2,
        "assignments_submitted_pct": 40.0,
        "extracurricular": False,
        "hostel_resident": False,
        "family_support_score": 2,
    },
}


def _cmd_info(_args: argparse.Namespace) -> int:
    bundle = get_bundle()
    settings = get_settings()
    info = {
        "serving_model": bundle.serving_model_name,
        "candidate_models": bundle.metrics,
        "training_samples": bundle.training_samples,
        "training_dropout_rate": round(bundle.training_dropout_rate, 4),
        "feature_count": len(bundle.feature_columns),
        "risk_band_thresholds": {
            "medium": settings.medium_threshold,
            "high": settings.high_threshold,
            "critical": settings.critical_threshold,
        },
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    if args.demo:
        raw = DEMO_PROFILES[args.demo]
    elif args.input:
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    else:
        print("error: provide --input student.json or --demo {low,high}", file=sys.stderr)
        return 2
    profile = StudentProfile(**raw)
    result = predict_student(profile.model_dump())
    print(json.dumps(result, indent=2))
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    frame = pd.read_csv(args.input)
    missing = [field for field in PROFILE_FIELDS if field not in frame.columns]
    if missing:
        print(f"error: input CSV is missing column(s): {', '.join(missing)}", file=sys.stderr)
        return 2
    profiles = []
    for record in frame[PROFILE_FIELDS].to_dict(orient="records"):
        # CSV booleans arrive as strings/ints depending on the file; normalise.
        for field in ("scholarship", "extracurricular", "hostel_resident"):
            value = record[field]
            if isinstance(value, str):
                record[field] = value.strip().lower() in {"true", "1", "yes"}
            else:
                record[field] = bool(value)
        profiles.append(StudentProfile(**record).model_dump())
    results = predict_batch(profiles)
    scored = frame.copy()
    scored["dropout_probability"] = [r["dropout_probability"] for r in results]
    scored["risk_band"] = [r["risk_band"] for r in results]
    scored["top_factor"] = [
        r["top_factors"][0]["label"] if r["top_factors"] else "" for r in results
    ]
    scored.to_csv(args.output, index=False)
    counts = scored["risk_band"].value_counts().to_dict()
    print(f"Scored {len(scored)} students -> {args.output}  bands: {counts}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dropout-predictor",
        description="Predict student dropout risk with explanations and interventions.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("info", help="Show serving model and metrics")

    predict_parser = subparsers.add_parser("predict", help="Score one student")
    predict_parser.add_argument("--input", help="Path to a JSON file with one student profile")
    predict_parser.add_argument(
        "--demo", choices=sorted(DEMO_PROFILES), help="Score a built-in demo profile"
    )

    batch_parser = subparsers.add_parser("batch", help="Score a CSV of students")
    batch_parser.add_argument("--input", required=True, help="Input CSV path")
    batch_parser.add_argument("--output", required=True, help="Output CSV path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"info": _cmd_info, "predict": _cmd_predict, "batch": _cmd_batch}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
