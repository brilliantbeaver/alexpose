"""Build, execute, or check the seven current GAVD teaching notebooks."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

from gavd5_lessons import lessons

EXP = Path(__file__).resolve().parents[1]


def build(name, cells):
    book = nb.v4.new_notebook(metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    })
    for i, (kind, source) in enumerate(cells):
        make = nb.v4.new_markdown_cell if kind == "markdown" else nb.v4.new_code_cell
        cell = make(source.strip())
        cell.id = f"gavd5-{name[:2]}-{i:02d}"
        book.cells.append(cell)
    return book


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="compare cell source, allowing saved outputs")
    group.add_argument("--execute", action="store_true", help="use the active project kernel and save its outputs")
    parser.add_argument("--only", nargs="+", choices=[f"{i:02d}" for i in range(7)])
    parser.add_argument("--output-dir", type=Path, default=EXP)
    args = parser.parse_args()
    # The python3 kernelspec launches 'python'. Prefer this process's interpreter.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, cells in lessons():
        if args.only and name[:2] not in args.only:
            continue
        target = args.output_dir / name
        book = build(name, cells)
        if args.check:
            current = nb.read(target, as_version=4)
            nb.validate(current)
            if [(c.cell_type, c.source, c.id) for c in current.cells] != [(c.cell_type, c.source, c.id) for c in book.cells]:
                raise SystemExit(f"Source mismatch in {target}")
            print("Checked", name)
            continue
        if args.execute:
            NotebookClient(book, timeout=14400, kernel_name="python3", record_timing=False).execute(cwd=str(EXP))
        nb.validate(book)
        temporary = target.with_suffix(".ipynb.tmp")
        nb.write(book, temporary)
        temporary.replace(target)
        print(name, hashlib.sha256(target.read_bytes()).hexdigest()[:12], flush=True)


if __name__ == "__main__":
    main()
