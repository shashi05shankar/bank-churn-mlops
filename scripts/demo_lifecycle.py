"""Demonstrate the model lifecycle on the real registry: train -> gate -> promote -> rollback -> rejected candidate.

    python scripts/demo_lifecycle.py --approver shashi [--reset]

--reset deletes ./mlflow and ./models/champion first (a clean demonstration).
Every number printed is read back from MLflow; nothing is hardcoded.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn import config as cfg  # noqa: E402
from churn import registry  # noqa: E402
from churn.data import load_dataset  # noqa: E402
from churn.tracking import log_training_run  # noqa: E402
from churn.training import fit_and_evaluate  # noqa: E402


def banner(text: str) -> None:
    print(f"\n=== {text}")


def show_checks(decision) -> None:
    for c in decision.checks:
        value = f"{c.value:.4f}" if isinstance(c.value, float) else c.value
        print(f"   [{'PASS' if c.passed else 'FAIL'}] {c.name}: {value}  (required {c.requirement})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--approver", required=True)
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()
    if a.reset:
        shutil.rmtree(cfg.MLFLOW_DIR, ignore_errors=True)
        shutil.rmtree(cfg.MODEL_DIR, ignore_errors=True)

    df = load_dataset()

    banner("1. Train v1 (threshold chosen from out-of-fold predictions), register, gate, promote")
    r1 = fit_and_evaluate(df)
    v1 = log_training_run(r1, run_name="Scaled-LR")["model_version"]
    d = registry.check_promotion(v1)
    show_checks(d)
    registry.promote(v1, approved_by=a.approver)
    print(f"   champion = v{registry.champion_version()}  threshold={r1.threshold}")
    registry.export_bundle(cfg.ALIAS_CHAMPION, cfg.MODEL_DIR)

    banner("2. Train v2 with the notebook's fixed threshold 0.25, promote it")
    r2 = fit_and_evaluate(df, threshold=0.25)
    v2 = log_training_run(r2, run_name="Scaled-LR-Threshold-025")["model_version"]
    d = registry.check_promotion(v2)
    show_checks(d)
    registry.promote(v2, approved_by=a.approver)
    print(f"   champion = v{registry.champion_version()}")

    banner("3. Roll back to the previous champion")
    print("  ", json.dumps(registry.rollback(approved_by=a.approver)))
    registry.export_bundle(cfg.ALIAS_CHAMPION, cfg.MODEL_DIR)
    print(f"   champion = v{registry.champion_version()} (bundle re-exported to {cfg.MODEL_DIR})")

    banner("4. A bad candidate (labels shuffled = corrupted training data) must be rejected")
    bad_df = df.assign(**{cfg.TARGET: df[cfg.TARGET].sample(frac=1.0, random_state=0).to_numpy()})
    r3 = fit_and_evaluate(bad_df)
    v3 = log_training_run(r3, run_name="BAD-shuffled-labels")["model_version"]
    d = registry.check_promotion(v3)
    show_checks(d)
    try:
        registry.promote(v3, approved_by=a.approver)
        print("   !!! promoted (unexpected)")
        return 1
    except registry.PromotionRejected as exc:
        print(f"   REFUSED: {exc}")
    print(f"   champion is still v{registry.champion_version()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
