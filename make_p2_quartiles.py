#!/usr/bin/env python
"""Rebuild the project-2 docking quartiles used by 08_crosscheck.py.

A docking run often stores its result as a ranking rather than a structure
set: a csv with rank, ligand_id, score and a pose filename, but no SMILES.
The structures live in the SDF that was fed to the run. This joins the two on
the numeric part of the ligand id and writes the best and worst score
quartiles as plain SMILES files, ready to pass to 08_crosscheck.py.

Kept as a separate tool rather than folded into 08 because it encodes one
particular id convention, which nothing else should depend on.

Substitute your own paths -- there are no defaults:

    python -u tools/make_p2_quartiles.py \
        --sdf /path/to/the/sdf/that/was/docked.sdf \
        --ranking /path/to/docking/candidates_ranked.csv \
        --outdir results

If your ligand ids encode a different SDF property, pass --id-prop.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sdf", required=True, help="the SDF that was docked")
    ap.add_argument("--ranking", required=True,
                    help="csv with ligand_id and score columns")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--id-prop", default="record_index",
                    help="SDF property holding the id that ligand_id encodes")
    ap.add_argument("--quartile", type=float, default=0.25)
    args = ap.parse_args()

    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    sdf = Path(args.sdf).expanduser()
    ranking = Path(args.ranking).expanduser()
    for p in (sdf, ranking):
        if not p.exists():
            C.die(f"not found: {p}")

    by_id = {}
    for mol in Chem.ForwardSDMolSupplier(str(sdf)):
        if mol is None:
            continue
        if not mol.HasProp(args.id_prop):
            continue
        by_id[str(mol.GetProp(args.id_prop))] = Chem.MolToSmiles(mol)
    if not by_id:
        C.die(f"{sdf.name}: no molecule carries the property "
              f"'{args.id_prop}'. Pass --id-prop with the right name.")
    C.log(f"{sdf.name}: {len(by_id):,} structures indexed by {args.id_prop}")

    rows, total = [], 0
    with open(ranking) as f:
        reader = csv.DictReader(f)
        for col in ("ligand_id", "score"):
            if col not in (reader.fieldnames or []):
                C.die(f"{ranking.name}: no '{col}' column. "
                      f"Columns: {reader.fieldnames}")
        for r in reader:
            total += 1
            smi = by_id.get(re.sub(r"\D", "", r["ligand_id"]))
            if smi:
                rows.append((float(r["score"]), smi))

    C.log(f"matched {len(rows)} of {total} ranked ligands")
    if len(rows) < 0.5 * total:
        C.die(f"only {len(rows)}/{total} ligand ids mapped to structures. "
              f"The id convention differs; inspect a few ligand_id values "
              f"against the '{args.id_prop}' property before trusting this.")

    rows.sort()  # most negative Vina score first
    q = max(1, int(len(rows) * args.quartile))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, part in (("p2_best_quartile", rows[:q]),
                       ("p2_worst_quartile", rows[-q:])):
        path = outdir / f"{name}.smi"
        with C.atomic_write(path, "w") as fh:
            fh.write("\n".join(s for _, s in part) + "\n")
        C.log(f"{name}: {len(part)} molecules, score "
              f"{part[0][0]:.2f} .. {part[-1][0]:.2f} -> {path}")
        written.append(str(path))
    print("\n".join(written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
