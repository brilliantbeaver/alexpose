"""Pin and verify full-normal predictors before executing the unchanged detector producer."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from aaai_gait.data import file_sha256
from aaai_gait.draft04_detector_windows import EXPERIMENT

PREDICTION_ID = "1efe49eb061c780c78f9"
RECEIPT = EXPERIMENT / "docs/draft04/evidence/detection/full_model_contract.json"
MODEL_ROOT = EXPERIMENT / "artifacts/draft04/prediction" / PREDICTION_ID


def measure(models):
    path = models / "protocol.json"
    design = json.loads(path.read_text())
    identity = hashlib.sha256(json.dumps(design,sort_keys=True).encode()).hexdigest()[:20]
    if identity != PREDICTION_ID:
        raise ValueError(f"Unexpected normal-only prediction protocol {identity}")
    files = [f"seed_{s}_fold_{f}.joblib" for s in (42,1042) for f in range(4)]
    if sorted(p.name for p in models.glob("*.joblib")) != sorted(files):
        raise ValueError("The eight declared seed/fold checkpoints are required")
    return dict(prediction_identity=identity,training_protocol_sha256=file_sha256(path),
                training_inputs_sha256=design["accepted_sha256"],training_roles_sha256=design["roles_sha256"],
                checkpoints_sha256={n:file_sha256(models/n) for n in files})


def check(models):
    expected=json.loads(RECEIPT.read_text())["model_contract"]
    if measure(models)!=expected:
        raise ValueError("The full detector requires the frozen full-normal prediction checkpoints")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=["pin","check","run"])
    p.add_argument("accepted",type=Path,nargs="?")
    p.add_argument("--models",type=Path,default=MODEL_ROOT)
    p.add_argument("--seed",action="append",type=int,choices=(42,1042))
    p.add_argument("--freeze-only",action="store_true")
    args=p.parse_args()
    if args.operation=="pin":
        if RECEIPT.exists():
            check(args.models)
        else:
            record=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),scope="Pinned before full focal or broad outcome access",
                        model_contract=measure(args.models))
            with RECEIPT.open("x") as handle:
                handle.write(json.dumps(record,sort_keys=True,indent=2)+"\n")
    else:
        check(args.models)
    if args.operation=="run":
        if args.accepted is None:
            p.error("Supply the full accepted observation table")
        command=[sys.executable,str(EXPERIMENT/"scripts/draft04_detector_catalog_run.py"),str(args.accepted),
                 "--schedule","full","--models",str(args.models)]
        for seed in args.seed or []:
            command.extend(["--seed",str(seed)])
        if args.freeze_only:
            command.append("--freeze-only")
        subprocess.run(command,check=True)
