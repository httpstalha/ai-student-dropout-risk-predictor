"""Offline evaluation: train on one synthetic cohort, test on a fresh one.

The evaluation cohort is generated with a different seed from training, so
the numbers below measure generalisation to unseen students rather than
memorisation. Results are printed and written to ``eval/results.json``.

Run from the repository root::

    python eval/run_eval.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dropout_predictor.data import generate_students  # noqa: E402
from dropout_predictor.model import train_models  # noqa: E402

TRAIN_SEED = 42
EVAL_SEED = 2026
N_TRAIN = 3000
N_EVAL = 5000


def main() -> int:
    train_frame = generate_students(n=N_TRAIN, seed=TRAIN_SEED)
    eval_frame = generate_students(n=N_EVAL, seed=EVAL_SEED)
    bundle = train_models(train_frame, seed=TRAIN_SEED, test_frame=eval_frame)

    print("AI Student Dropout Risk Predictor — offline evaluation")
    print(f"Train cohort: {N_TRAIN} synthetic students (seed {TRAIN_SEED}), "
          f"dropout rate {train_frame['dropout'].mean():.1%}")
    print(f"Eval cohort:  {N_EVAL} synthetic students (seed {EVAL_SEED}), "
          f"dropout rate {eval_frame['dropout'].mean():.1%}")
    print()
    header = f"{'model':<22}{'ROC-AUC':>9}{'precision':>11}{'recall':>9}{'F1':>8}"
    print(header)
    print("-" * len(header))
    for name, metrics in bundle.metrics.items():
        marker = "  <- serving" if name == bundle.serving_model_name else ""
        print(
            f"{name:<22}{metrics['roc_auc']:>9.3f}{metrics['precision']:>11.3f}"
            f"{metrics['recall']:>9.3f}{metrics['f1']:>8.3f}{marker}"
        )
    print()
    for name, matrix in bundle.confusion_matrices.items():
        (tn, fp), (fn, tp) = matrix
        print(f"{name} confusion matrix (threshold 0.5):")
        print(f"  true negatives {tn:>5}   false positives {fp:>5}")
        print(f"  false negatives {fn:>4}   true positives  {tp:>5}")
    print()
    print(f"Serving model (best ROC-AUC): {bundle.serving_model_name}")

    results = {
        "train_samples": N_TRAIN,
        "train_seed": TRAIN_SEED,
        "train_dropout_rate": round(float(train_frame["dropout"].mean()), 4),
        "eval_samples": N_EVAL,
        "eval_seed": EVAL_SEED,
        "eval_dropout_rate": round(float(eval_frame["dropout"].mean()), 4),
        "serving_model": bundle.serving_model_name,
        "models": {
            name: {
                **{key: round(value, 4) for key, value in metrics.items()},
                "confusion_matrix": bundle.confusion_matrices[name],
            }
            for name, metrics in bundle.metrics.items()
        },
        "data_note": "Fully synthetic data; no real student records.",
    }
    output_path = Path(__file__).resolve().parent / "results.json"
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
