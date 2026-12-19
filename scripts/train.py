"""Train a candidate model, log it to MLflow and register it as alias `candidate`.

python scripts/train.py                 # threshold chosen from out-of-fold predictions
python scripts/train.py --threshold 0.25   # force a fixed threshold
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn.data import load_dataset  # noqa: E402
from churn.tracking import log_training_run  # noqa: E402
from churn.training import fit_and_evaluate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--run-name", default="Scaled-LR")
    parser.add_argument("--no-register", action="store_true")
    args = parser.parse_args()

    df = load_dataset(args.data)
    result = fit_and_evaluate(df, threshold=args.threshold)
    info = log_training_run(result, run_name=args.run_name, register=not args.no_register)
    print(
        json.dumps(
            {
                **info,
                "threshold": result.threshold,
                "threshold_strategy": result.threshold_strategy,
                "cv": {k: round(v, 4) for k, v in result.cv.items() if isinstance(v, float)},
                "test": {k: round(v, 4) if isinstance(v, float) else v for k, v in result.test_metrics.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
