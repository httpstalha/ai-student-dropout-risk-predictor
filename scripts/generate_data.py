"""Generate the committed synthetic sample dataset.

Usage::

    python scripts/generate_data.py                 # 200-row sample CSV
    python scripts/generate_data.py --rows 3000 --output data/students_full.csv

All data is synthetic — see ``dropout_predictor.data`` for how the cohort
is simulated. No real student records are involved.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dropout_predictor.data import generate_students  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic student data")
    parser.add_argument("--rows", type=int, default=200, help="Number of students")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent.parent / "data" / "students_sample.csv"),
        help="Output CSV path",
    )
    args = parser.parse_args(argv)

    frame = generate_students(n=args.rows, seed=args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(
        f"Wrote {len(frame)} synthetic students to {output} "
        f"(dropout rate {frame['dropout'].mean():.1%}, seed {args.seed})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
