"""Registry operations.

python scripts/registry_cli.py check 1
python scripts/registry_cli.py promote 1 --approved-by shashi
python scripts/registry_cli.py rollback --approved-by shashi
python scripts/registry_cli.py export champion --out models/champion
python scripts/registry_cli.py status
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlflow.tracking import MlflowClient  # noqa: E402

from churn import config as cfg  # noqa: E402
from churn import registry  # noqa: E402
from churn.tracking import configure_mlflow  # noqa: E402


def status() -> dict:
    configure_mlflow()
    client = MlflowClient()
    out = []
    for found in client.search_model_versions(f"name='{cfg.REGISTERED_MODEL_NAME}'"):
        mv = client.get_model_version(cfg.REGISTERED_MODEL_NAME, found.version)  # search results omit aliases
        out.append(
            {
                "version": mv.version,
                "aliases": list(mv.aliases),
                "threshold": mv.tags.get("threshold"),
                "run_id": mv.run_id,
            }
        )
    return {"model": cfg.REGISTERED_MODEL_NAME, "versions": sorted(out, key=lambda r: int(r["version"]))}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    c = sub.add_parser("check")
    c.add_argument("version")
    pr = sub.add_parser("promote")
    pr.add_argument("version")
    pr.add_argument("--approved-by", required=True)
    rb = sub.add_parser("rollback")
    rb.add_argument("--approved-by", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("ref")
    ex.add_argument("--out", default=str(cfg.MODEL_DIR))
    a = p.parse_args()

    try:
        if a.cmd == "status":
            print(json.dumps(status(), indent=2))
        elif a.cmd == "check":
            d = registry.check_promotion(a.version)
            print(json.dumps(d.to_dict(), indent=2))
            return 0 if d.passed else 2
        elif a.cmd == "promote":
            print(json.dumps(registry.promote(a.version, a.approved_by).to_dict(), indent=2))
        elif a.cmd == "rollback":
            print(json.dumps(registry.rollback(a.approved_by), indent=2))
        elif a.cmd == "export":
            print(registry.export_bundle(a.ref, a.out))
    except (registry.PromotionRejected, registry.RegistryError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
