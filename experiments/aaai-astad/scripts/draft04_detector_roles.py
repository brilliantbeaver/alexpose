"""Recover historical roles and assign only additional uploads to test folds."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

from aaai_gait.data import file_sha256
from aaai_gait.study_data import build_study_manifest, source_table

EXPERIMENT = Path(__file__).resolve().parents[1]
REGISTRY_HASH = "b6796eb942e55cddaeb6c181e7be15266f2facc2559489dddf986546d40a57f9"
CONFIRMED_DUPLICATES = (("9bofHbaHTVY", "TxqRbz0bh94"),)


def build_roles(registry, inventory, groups):
    if file_sha256(registry) != REGISTRY_HASH:
        raise ValueError("Historical source registry digest mismatch")
    previous = pd.read_csv(registry, keep_default_na=False).set_index("source_id")
    membership = source_table(inventory).set_index("source_id")
    links = {s: s for s in membership.index}

    def root(s):
        while links[s] != s:
            s = links[s]
        return s

    for group in groups:
        roots = sorted({root(s) for s in group})
        for s in roots:
            links[s] = roots[0]
    rows = []
    for key, part in membership.groupby(lambda s: root(s)):
        members = sorted(part.index)
        labels = sorted({v for cell in part.categories for v in cell.split("|")})
        mixed = len(set(part.binary_label)) != 1
        prior = previous.reindex([s for s in members if s in previous.index])
        historic = len(prior) > 0
        keys = ["outer_fold"] + [f"{kind}_fold_{f}" for kind in ("role", "inner") for f in range(4)]
        if historic:
            # Assign the entire series the complete role vector of its lexical first archived upload.
            roles = prior.iloc[0][keys].to_dict()
        else:
            outer = int(hashlib.sha256(f"draft04:42:{key}".encode()).hexdigest(), 16) % 4
            roles = {"outer_fold": outer, **{f"role_fold_{f}": "test" if f == outer else "auxiliary" for f in range(4)},
                     **{f"inner_fold_{f}": -1 for f in range(4)}}
        if mixed:
            for f in range(4):
                roles[f"role_fold_{f}"], roles[f"inner_fold_{f}"] = "excluded_mixed_group", -1
        for source in members:
            duplicate = next((g for g in CONFIRMED_DUPLICATES if source in g), (source,))
            history = {f"historical_role_fold_{f}": previous.loc[source, f"role_fold_{f}"] if source in previous.index else "none" for f in range(4)}
            rows.append(dict(source_id=source, cluster_id=f"recording:{key}",
                             recording_id=f"recording:{min(duplicate)}", categories=part.loc[source,"categories"],
                             binary_label=int(part.loc[source, "binary_label"]), historical=source in previous.index,
                             **roles, **history))
    result = pd.DataFrame(rows).sort_values("source_id")
    normals = result[result.historical & result.binary_label.eq(0)]
    for f in range(4):
        counts = normals[f"historical_role_fold_{f}"].value_counts().to_dict()
        if counts != {"train": 16, "reference": 5, "test": 7}:
            raise ValueError(f"Historical normal role mismatch: {counts}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path, help="Archived iteration02 source_registry.csv")
    parser.add_argument("--groups", type=Path, help="Optional CSV with source_id,group_id for confirmed related uploads")
    args = parser.parse_args()
    groups = list(CONFIRMED_DUPLICATES)
    if args.groups:
        group_table = pd.read_csv(args.groups)
        col = "group_id" if "group_id" in group_table else "series"
        groups.extend(group_table.groupby(col).source_id.apply(list))
    roles = build_roles(args.registry, build_study_manifest(EXPERIMENT.parents[1]), groups)
    output = EXPERIMENT / "docs/draft04/evidence/detection"
    output.mkdir(exist_ok=True, parents=True)
    roles.to_csv(output / "catalog_roles.csv", index=False)
    roles[roles.binary_label.eq(0)].to_csv(output / "normal_roles.csv", index=False)
    print(roles.groupby(["historical", "binary_label"]).size().to_string())
