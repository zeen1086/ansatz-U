"""Offline preparation and exchange analysis. No scheduler or solver calls."""
import argparse
import json
from pathlib import Path

from .geometry import Crystal, Cell
from .exchange import analyse, enumerate_bonds, frozen_pairs
from .qe import register, targets, render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("bonds")
    sub.add_parser("inspect").add_argument("inputs", nargs="+", type=Path)
    prep = sub.add_parser("prepare")
    prep.add_argument("template", type=Path)
    prep.add_argument("case", type=Path)
    prep.add_argument("--pseudo-dir", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    for method in ("mapping", "dlm", "force"):
        command = sub.add_parser(method)
        command.add_argument("records", type=Path)
        command.add_argument("--legacy", action="store_true",
                             help="Explicitly import a wholly unlabelled historical table")
    args = parser.parse_args()
    spec = json.loads(args.material.read_text())
    crystal = Crystal(spec)
    if args.action == "prepare":
        case = json.loads(args.case.read_text())
        cell = Cell(crystal, case["rows"])
        text = render(cell, args.template.read_text(), case["spins"], args.pseudo_dir,
                      case["penalty_Ry"], case.get("primitive_fft"))
        with args.output.open("x") as handle:
            handle.write(text)
        return
    bonds = enumerate_bonds(crystal, spec["cutoff_A"], True)
    result = dict(crystal_id=crystal.identity, operations=len(list(crystal.actions())),
                  bonds=[dict(distance_A=b.distance_A, members=b.members) for b in bonds])
    if args.action == "inspect":
        rows = []
        for file in args.inputs:
            data = register(crystal, file.read_text())
            matrix = data["cell"].rows.tolist()
            rows.append(dict(source=str(file), rows=matrix, group=str(matrix),
                             magnetic_qe_indices=data["magnetic"], spins=targets(data).tolist()))
        result.update(targets=rows, target_design=analyse(crystal, bonds, rows, "mapping"))
    elif args.action == "force":
        result["force"] = frozen_pairs(bonds, json.loads(args.records.read_text()), legacy=args.legacy)
    elif args.action != "bonds":
        result[args.action] = analyse(
            crystal, bonds, json.loads(args.records.read_text()), args.action, legacy=args.legacy)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
