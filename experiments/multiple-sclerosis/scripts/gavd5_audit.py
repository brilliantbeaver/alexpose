"""Independently reconcile the teaching artifacts with the held-out prediction tables."""
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

import nbformat
import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
DATA = EXP / "artifacts/gavd5"
LABELS = ("normal", "parkinsons", "stroke", "cerebral palsy", "myopathic")
METHODS = {"majority", "rf", "visibility_rf", "untrained", "normal_pretrained", "adapted"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_links(path, text):
    for link in re.findall(r"\]\(([^)]+)\)", text):
        url = urlsplit(link)
        if not url.scheme and url.path:
            require((path.parent / unquote(url.path)).exists(), f"Broken local link in {path.name}: {link}")


def canonical_svg(svg):
    root = ElementTree.fromstring(svg)
    # IPython serializes path attribute newlines as spaces.
    for path in root.iter("{http://www.w3.org/2000/svg}path"):
        path.set("d", " ".join(path.attrib["d"].split()))
    return ElementTree.canonicalize(ElementTree.tostring(root, encoding="unicode"), strip_text=True)


def check_lessons():
    documents = [EXP / "README.md", EXP / "docs/GAVD-five-condition-tutorial.md"]
    for path in documents:
        check_links(path, path.read_text())
    exported = set()
    books = sorted(EXP.glob("[0-9][0-9]_*.ipynb"))
    require([book.name[:2] for book in books] == [f"{i:02d}" for i in range(7)], "Expected lessons 00–06")
    for path in books:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        count = charts = tables = 0
        for cell in notebook.cells:
            if cell.cell_type == "markdown":
                require(not re.search(r"^ {4,}\S", cell.source, re.MULTILINE), f"Indented lesson prose in {path.name}")
                check_links(path, cell.source)
                continue
            count += 1
            require(cell.execution_count == count, f"Unexecuted or out-of-order code in {path.name}")
            for output in cell.outputs:
                require(output.output_type != "error", f"Execution error in {path.name}")
                data = output.get("data", {})
                tables += int("<table" in data.get("text/html", ""))
                if "image/svg+xml" in data:
                    svg = data["image/svg+xml"]
                    tree = ElementTree.fromstring(svg)
                    require(tree.find(".//{http://www.w3.org/2000/svg}image") is None,
                            f"Raster layer in the vector figure in {path.name}")
                    exported.add(canonical_svg(svg))
                    charts += 1
        require(min(charts, tables) > 0, f"Missing charts or tables in {path.name}")
        print(f"{path.name[:2]} · {count} executed cells, {charts} vector charts, {tables} tables")
    for figure in (EXP / "docs/gavd5-figures").glob("*.svg"):
        require(canonical_svg(figure.read_text()) in exported,
                f"Figure differs from saved notebook output: {figure.name}")


def check_bootstrap(primary):
    rates = primary.assign(correct=primary.label.eq(primary.predicted)).groupby(
        ["label", "source_id", "model"]).correct.mean().unstack()
    observed = pd.read_csv(DATA / "models/intervals.csv").set_index("comparison")
    rng = np.random.default_rng(20261206)
    draws = np.zeros((2000, 2))
    for label in LABELS:
        pairs = rates.loc[label, ["rf", "adapted"]].sort_index().to_numpy()
        indices = rng.integers(len(pairs), size=(len(draws), len(pairs)))
        draws += pairs[indices].mean(axis=1) / len(LABELS)
    for method, samples in (("rf", draws[:, 0]), ("adapted", draws[:, 1]),
                            ("adapted_minus_rf", draws[:, 1] - draws[:, 0])):
        np.testing.assert_allclose(np.percentile(samples, [2.5, 97.5]),
                                   observed.loc[method, ["lower", "upper"]].to_numpy(float),
                                   rtol=0, atol=1e-12)


def check_scores():
    cohort = pd.read_csv(DATA / "cohort.csv")
    pose = pd.read_csv(DATA / "poses_index.csv")
    csv_ids = {f.stem for label in LABELS for f in (EXP.parents[1] / "data/gavd" / label).glob("*.csv")}
    require(csv_ids == set(cohort.seq) == set(pose.seq), "Inventory disagrees with the five CSV directories")
    ready = pose.loc[pose.pose_eligible, ["seq", "source_id", "label", "fold"]]
    primary = pd.read_csv(DATA / "models/predictions.csv").assign(split_seed=42)
    check_bootstrap(primary)
    repeats = pd.read_csv(DATA / "robustness/predictions.csv")
    folds = pd.concat([pd.read_csv(DATA / "folds.csv").assign(split_seed=42),
                       pd.read_csv(DATA / "robustness/folds.csv")])
    reported = pd.read_csv(DATA / "robustness/summary.csv").set_index("split_seed")
    scores = pd.read_csv(DATA / "models/metrics.csv").set_index("model")
    all_predictions = pd.concat([primary, repeats], ignore_index=True)
    for seed, split in all_predictions.groupby("split_seed"):
        assignments = folds[folds.split_seed == seed]
        expected = ready.drop(columns="fold").merge(assignments, on=["source_id", "label"], validate="many_to_one")
        require(expected.groupby("fold").label.nunique().eq(len(LABELS)).all(), "Class absent from a fold")
        require(set(expected.seq) == set(ready.seq), "Membership omits an eligible sequence")
        require(set(split.model) == METHODS, f"Missing comparator in split {seed}")
        for model, group in split.groupby("model"):
            audit = expected.merge(group, how="outer", on=list(expected.columns), indicator=True, validate="one_to_one")
            require(audit._merge.eq("both").all(), f"Held-out roster differs in split {seed}, {model}")
            correct = group.label.eq(group.predicted)
            by_source = correct.groupby([group.label, group.source_id]).mean()
            value = by_source.groupby(level=0).mean().mean()
            if seed == 42:
                np.testing.assert_allclose(value, scores.at[model, "source_macro_recall"])
            if model in ("rf", "adapted"):
                np.testing.assert_allclose(value, reported.at[seed, model])
    require(set(all_predictions.split_seed) == {42, 43, 44}, "Missing planned split")
    print(f"{len(csv_ids)} inventoried sequences · {len(ready)} evaluated · {ready.source_id.nunique()} sources")


if __name__ == "__main__":
    check_scores()
    check_lessons()
