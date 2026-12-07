"""Apply the fixed challenge and normal checkpoints with the final reviewed recording registry."""
import argparse
from pathlib import Path
import draft04_detector_run as detector


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("accepted",type=Path)
    p.add_argument("--models",type=Path)
    p.add_argument("--schedule",choices=["full","reduced"],required=True)
    p.add_argument("--seed",type=int,action="append",choices=(42,1042))
    p.add_argument("--freeze-only",action="store_true")
    args=p.parse_args()
    relative="docs/draft04/evidence/detection/final_catalog_roles.csv"
    detector.ROLES=detector.EXPERIMENT/relative
    detector.CONFIG=detector.CONFIG | dict(role_table=relative,
        coverage=("All reviewed sequences, 32-sample nonoverlapping schedule." if args.schedule=="full"
                  else "One reviewed interval per upload, 32-sample nonoverlapping schedule."),
        grouping_revision="Final annotated-footage review before catalog scoring. Confirmed copy groups contribute one rank.")
    detector.SOURCES=detector.SOURCES+[relative,"scripts/draft04_detector_catalog_run.py","scripts/draft04_detector_catalog.py",
                                      "docs/draft04/evidence/detection/design_freeze.json","docs/draft04/evidence/cohort/full_related_recordings.csv",
                                      "docs/draft04/evidence/cohort/reused_recordings.csv"]
    output=detector.EXPERIMENT/"artifacts/draft04/detection"
    if args.freeze_only:
        print(detector.prepare(args.accepted,output)[-1])
    elif args.models is None:
        p.error("Supply --models for scoring")
    else:
        detector.run(args.accepted,args.models,output,args.seed or [42,1042],False)
