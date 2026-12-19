"""Train -> register -> run promotion gates -> promote (named approver) -> export serving bundle.

    python scripts/build_bundle.py --approved-by shashi

Exit code 2 (and NO bundle) when any promotion gate fails. This is what CI runs before
the Docker image is built, so an unapproved model can never end up in an image.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn import config as cfg  # noqa: E402
from churn import registry  # noqa: E402
from churn.data import load_dataset  # noqa: E402
from churn.tracking import log_training_run  # noqa: E402
from churn.training import fit_and_evaluate  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--approved-by", required=True, help="who approves promotion (recorded on the model version)")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--out", default=str(cfg.MODEL_DIR))
    p.add_argument("--data", default=None)
    a = p.parse_args()

    result = fit_and_evaluate(load_dataset(a.data), threshold=a.threshold)
    info = log_training_run(result, run_name="build-bundle")
    version = info["model_version"]
    print(f"registered version {version} (run {info['run_id']}), threshold {result.threshold}")
    try:
        decision = registry.promote(version, approved_by=a.approved_by)
    except registry.PromotionRejected as exc:
        print(f"PROMOTION REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"promoted_version": decision.version, "checks_passed": len(decision.checks)}))
    print(registry.export_bundle(cfg.ALIAS_CHAMPION, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
