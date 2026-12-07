"""Run the unchanged paired analysis with the reviewed recording groups."""
import argparse
from pathlib import Path

import draft04_detector_run as detector


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accepted",type=Path)
    parser.add_argument("--schedule",choices=["reduced","full"],required=True)
    parser.add_argument("--models",type=Path)
    parser.add_argument("--freeze-only",action="store_true")
    parser.add_argument("--seed",type=int,action="append",choices=(42,1042))
    args=parser.parse_args()
    detector.ROLES=detector.EVIDENCE/"reviewed_catalog_roles.csv"
    schedule=("All admissible nonoverlapping windows of every reviewed sequence." if args.schedule=="full"
              else "One systematically selected interval per reviewed recording.")
    detector.CONFIG=dict(detector.CONFIG,coverage=schedule,
                         grouping_revision="Review identified common takes across two Parkinsons uploads, combined into one recording.")
    detector.SOURCES=detector.SOURCES+["scripts/draft04_detector_reviewed.py","scripts/draft04_detector_reviewed_roles.py",
                                      "docs/draft04/evidence/detection/reviewed_catalog_roles.csv",
                                      "docs/draft04/evidence/detection/design_freeze.json"]
    output=detector.EXPERIMENT/"artifacts/draft04/detection"
    if args.freeze_only:
        print(detector.prepare(args.accepted,output)[-1])
    elif args.models is None:
        parser.error("supply --models after freezing the selected input")
    else:
        detector.run(args.accepted,args.models,output,args.seed or [42,1042],False)
