"""Score a CSV of customers with the bundled model.

    python scripts/batch_predict.py --input customers.csv --output scored.csv [--model-dir models/champion]

The CSV needs the ten feature columns; any other columns (ids, Exited, Complain...) are kept
in the output but never used by the model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn.data import DataValidationError  # noqa: E402
from churn.predictor import ChurnPredictor  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model-dir", default=None)
    a = p.parse_args()
    predictor = ChurnPredictor.from_bundle(a.model_dir)
    df = pd.read_csv(a.input)
    try:
        scored = predictor.predict_frame(df)
    except DataValidationError as exc:
        print(f"REFUSED: input failed validation: {exc}", file=sys.stderr)
        return 2
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    pd.concat([df, scored], axis=1).to_csv(a.output, index=False)
    print(
        f"scored {len(df)} rows with {predictor.model_version} (threshold {predictor.threshold}); churn rate predicted {scored['predicted_class'].mean():.2%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
