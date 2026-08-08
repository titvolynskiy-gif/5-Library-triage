#!/usr/bin/env python
"""Run this triage over the hits selected by the earlier projects.

The four preceding projects each ended with a shortlist: 200 similarity hits
from a 4.7M ligand-based screen, the survivors of a Vina docking campaign,
11,380 hits from a 485-billion-product synthon space. Each of those was
selected for one property -- similarity, docking score, combinatorial
reachability -- and none of them asked whether the molecule is worth making.

This script asks. It applies exactly the same chain as 07 (the same helper
functions, not a re-implementation) plus the trained ADMET models, and
reports what fraction of each shortlist survives. Approved drugs and a random
slice of the collection are included as the two reference points: a shortlist
that fares worse than the catalogue it was drawn from has been enriched in
the wrong direction.

Sets are given as NAME=PATH. SDF, .smi, .ism, .csv and .tsv are all accepted;
the structure column is detected.

    python -u 08_crosscheck.py \\
        similarity_hits=/path/to/your/top_hits.sdf \\
        synthon_hits=/path/to/your/synthon_search_hits.csv

    python -u 08_crosscheck.py --highlight "COc1ccccc1" myset=/path/to/set.smi

NAME is whatever label you want in the report; PATH is where the file lives
on your machine. Nothing here has a default: these are outputs of other work,
and only you know where they are.

Writes results/08_crosscheck.json.
"""

from __future__ import annotations

# %%
import argparse
import gc
import importlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

T = importlib.import_module("03_train_admet")
R = importlib.import_module("07_report")

SDF_SUFFIXES = {".sdf", ".sd", ".mol"}


def load_set(path: Path, limit: int | None, smiles_col: str | None) -> list:
    """Read molecules from whatever format the earlier project left behind.

    An empty result file is returned as an empty list rather than treated as
    an error. Project 4 ended with exactly such a file: the exhaustive
    enumeration of 48 million products found nothing above the threshold, and
    that header-only CSV is the evidence for the claim. Refusing to read it
    would treat a proven negative as a broken input.
    """
    if not path.exists():
        C.die(f"set file not found: {path}")
    if path.suffix.lower() in SDF_SUFFIXES or path.name.endswith(".sdf.gz"):
        mols = []
        for _, mol in C.iter_sdf(path, limit=limit,
                                 progress_label=f"read {path.stem}"):
            mol = C.standardize(mol)
            if mol is not None:
                mols.append(mol)
        C.log(f"{path.stem}: {len(mols):,} molecules from SDF")
        return mols
    mols, stats = C.load_smiles_any(path, limit=limit, smiles_col=smiles_col,
                                    label=f"read {path.stem}", allow_empty=True)
    if stats.get("empty"):
        C.log(f"{path.stem}: EMPTY -- {stats.get('reason')}. Recorded as a "
              f"set of size zero, not an error.", level="WARN")
        return []
    C.log(f"{path.stem}: {stats['loaded']:,} molecules from column "
          f"'{stats['smiles_column']}' ({stats['failed']} rows failed)")
    return mols


def collection_reference(n: int, seed: int) -> list:
    """A random slice of the catalogue, as the baseline every set is judged against."""
    path = C.require_collection()
    mols = []
    for _, mol in C.sample_sdf(path, n, seed=seed, progress_label="collection ref"):
        mol = C.standardize(mol)
        if mol is not None:
            mols.append(mol)
    return mols


def approved_reference() -> list:
    import csv

    from rdkit import Chem
    from rdkit import RDLogger

    path = C.DATA / "reference" / "chembl_approved.tab"
    if not path.exists():
        return []
    RDLogger.DisableLog("rdApp.*")
    mols = []
    with open(path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row.get("molecule_type") != "Small molecule":
                continue
            m = C.standardize(Chem.MolFromSmiles(row["smiles"]))
            if m is not None:
                mols.append(m)
    RDLogger.EnableLog("rdApp.*")
    return mols


# ---------------------------------------------------------------------------
# The triage, applied identically
# ---------------------------------------------------------------------------


def triage_set(name: str, mols: list, catalogs: dict, alert_names: list,
               sa_max: float) -> dict:
    """Same rules as 07, molecule by molecule, with per-molecule survival."""
    n = len(mols)
    ro5 = np.zeros(n, dtype=bool)
    veber = np.zeros(n, dtype=bool)
    sa_ok = np.zeros(n, dtype=bool)
    sa_vals = np.zeros(n, dtype=np.float32)
    flags = np.zeros((n, len(alert_names)), dtype=bool)

    prog = C.Progress(f"triage:{name}", total=n)
    for i, m in enumerate(mols):
        p = C.physchem(m)
        ro5[i] = C.passes_ro5(p)
        veber[i] = C.passes_veber(p)
        sa_vals[i] = C.sa_score(m)
        sa_ok[i] = sa_vals[i] <= sa_max
        for j, cat in enumerate(alert_names):
            flags[i, j] = catalogs[cat].GetFirstMatch(m) is not None
        prog.update(1)
    prog.done()

    clean = ro5 & veber & sa_ok & ~flags.any(axis=1)
    return {
        "n": n,
        "passing_ro5": round(float(ro5.mean()), 4),
        "passing_veber": round(float(veber.mean()), 4),
        f"sa_under_{sa_max}": round(float(sa_ok.mean()), 4),
        "sa_median": round(float(np.median(sa_vals)), 3),
        "rejected_per_catalog": {c: round(float(flags[:, j].mean()), 4)
                                 for j, c in enumerate(alert_names)},
        "flagged_by_any": round(float(flags.any(axis=1).mean()), 4),
        "survival_rate": round(float(clean.mean()), 4),
        "survivors": int(clean.sum()),
        "_clean": clean,
    }


def score_set(name: str, mols: list, endpoints: dict, significance: float) -> dict:
    """Predict every endpoint for one set, with AD and conformal status."""
    import joblib

    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=T.FP_RADIUS_MODEL, fpSize=T.FP_BITS_MODEL)
    X_fp = np.zeros((len(mols), T.FP_BITS_MODEL), dtype=np.uint8)
    X_desc = np.zeros((len(mols), len(C.PHYSCHEM_COLS)), dtype=np.float32)
    for i, m in enumerate(mols):
        X_fp[i] = gen.GetFingerprintAsNumPy(m)
        p = C.physchem(m)
        X_desc[i] = [p[c] for c in C.PHYSCHEM_COLS]
    fp_packed = C.pack_matrix(mols)

    out = {}
    for ep in endpoints:
        mdir = C.MODELS / ep
        meta = C.read_json(mdir / "meta.json")
        if not meta:
            continue
        model = joblib.load(mdir / "model.joblib")
        ref = np.load(mdir / "ad_reference.npz")
        kind = meta["model_kind"]

        if kind == "rf_fp":
            X = X_fp
        elif kind == "rf_fp_desc":
            X = np.hstack([X_fp, X_desc])
        else:
            X = X_desc[:, :6]

        if meta["task"] == "classification":
            proba = model.predict_proba(X)
            pred = proba[:, 1] if proba.shape[1] > 1 else np.zeros(len(mols))
            cal = {"alpha": {int(k): np.asarray(v)
                             for k, v in meta["conformal"]["alpha"].items()}}
            pv = C.icp_pvalues(cal, np.column_stack([1 - pred, pred]))
            sets = C.icp_prediction_set(pv, significance=significance)
            informative = sets.sum(axis=1) == 1
            summary = {"mean_prediction": round(float(pred.mean()), 4),
                       "fraction_informative": round(float(informative.mean()), 4)}
        else:
            pred = model.predict(X)
            cal = {"alpha": np.asarray(meta["conformal"]["alpha"]),
                   "beta": meta["conformal"]["beta"],
                   "n": meta["conformal"]["n"]}
            lo, hi = C.icp_interval(cal, pred, significance=significance)
            summary = {"mean_prediction": round(float(pred.mean()), 4),
                       "mean_interval_width": round(float((hi - lo).mean()), 4)}

        sim, _ = C.tanimoto_max(fp_packed, ref["train_fp"])
        cutoff = float(meta["ad_threshold"])
        summary.update({
            "task": meta["task"],
            "model_kind": kind,
            "mean_ad_similarity": round(float(sim.mean()), 4),
            "fraction_in_domain": round(float((sim >= cutoff).mean()), 4),
            "ad_cutoff": round(cutoff, 4),
        })
        out[ep] = summary
        del model
        gc.collect()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="*", metavar="NAME=PATH",
                    help="molecule sets from earlier projects")
    ap.add_argument("--alert-catalogs", nargs="+",
                    default=R.DEFAULT_ALERT_CATALOGS)
    ap.add_argument("--sa-max", type=float, default=4.5)
    ap.add_argument("--significance", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=20000,
                    help="cap molecules read from each set")
    ap.add_argument("--smiles-col", default=None,
                    help="force the structure column in delimited files")
    ap.add_argument("--collection-n", type=int, default=5000,
                    help="size of the random collection reference")
    ap.add_argument("--skip-collection", action="store_true")
    ap.add_argument("--skip-approved", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="fail if any named set file is missing, instead of "
                         "skipping it")
    ap.add_argument("--highlight", nargs="*", default=[], metavar="SMILES",
                    help="report these specific molecules individually")
    args = ap.parse_args()

    C.ensure_dirs()
    C.open_logfile("08_crosscheck")
    C.banner("08_crosscheck.py", args)

    # The standardiser narrates every step to RDKit's logger, which lands on
    # stdout and interleaves with the report tables.
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")

    unknown = [c for c in args.alert_catalogs if c not in C.ALERT_CATALOGS]
    if unknown:
        C.die(f"unknown catalog(s) {unknown}. Available: {C.ALERT_CATALOGS}")

    # Missing files are collected and reported together rather than aborting
    # on the first one: this is usually invoked with several sets at once,
    # often unattended, and losing a whole run to one stale path is a bad
    # trade. --strict restores fail-fast behaviour.
    sets: dict[str, list] = {}
    missing = []
    empty_sets: list[str] = []
    for spec in args.sets:
        if "=" not in spec:
            C.die(f"expected NAME=PATH, got '{spec}'. "
                  f"Example: my_hits=/path/to/top_hits.sdf "
                  f"(NAME is a label of your choosing, PATH is the file)")
        name, _, raw = spec.partition("=")
        path = Path(raw).expanduser()
        if not path.exists():
            missing.append((name, path))
            continue
        mols = load_set(path, args.limit, args.smiles_col)
        if not mols:
            empty_sets.append(name)
            continue
        sets[name] = mols

    if empty_sets:
        C.log(f"{len(empty_sets)} set(s) contained no molecules and are "
              f"reported as size zero: {empty_sets}", level="WARN")
    if missing:
        for name, path in missing:
            C.log(f"{name}: not found at {path}", level="WARN")
        if args.strict:
            C.die(f"{len(missing)} set(s) missing and --strict was given")
        C.log(f"continuing without {len(missing)} missing set(s)", level="WARN")

    if not args.skip_approved:
        approved = approved_reference()
        if approved:
            sets["_approved_drugs"] = approved
            C.log(f"approved drugs reference: {len(approved):,}")
    if not args.skip_collection:
        sets["_collection_random"] = collection_reference(args.collection_n, 0)
        C.log(f"collection reference: {len(sets['_collection_random']):,}")

    if not sets:
        C.die("nothing to check. Every named set was missing, and the "
              "reference sets are switched off. Pass at least one existing "
              "NAME=PATH, or drop --skip-collection / --skip-approved.")

    if args.highlight:
        from rdkit import Chem

        hl = []
        for smi in args.highlight:
            m = C.standardize(Chem.MolFromSmiles(smi))
            if m is None:
                C.die(f"--highlight molecule does not parse: {smi}")
            hl.append(m)
        sets["_highlight"] = hl

    report03 = C.read_json(C.RESULTS / "03_model_report.json", default={}) or {}
    catalogs = C.build_catalogs(args.alert_catalogs)

    results = {}
    for name, mols in sets.items():
        t0 = time.time()
        C.log(f"=== {name} ({len(mols):,} molecules) ===")
        tri = triage_set(name, mols, catalogs, args.alert_catalogs, args.sa_max)
        clean = tri.pop("_clean")
        entry = {"triage": tri}
        if report03:
            entry["admet"] = score_set(name, mols, list(report03),
                                       args.significance)
            if clean.any():
                entry["admet_survivors_only"] = score_set(
                    f"{name}:clean", [m for m, k in zip(mols, clean) if k],
                    list(report03), args.significance)
        entry["minutes"] = round((time.time() - t0) / 60, 2)
        results[name] = entry
        C.write_json(C.RESULTS / "08_crosscheck.json",
                     {"sets": results, "alert_catalogs": args.alert_catalogs,
                      "sa_max": args.sa_max, "empty_sets": empty_sets,
                      "missing_sets": [n for n, _ in missing]})
        gc.collect()

    # -- report -----------------------------------------------------------
    order = ([k for k in results if not k.startswith("_")]
             + [k for k in results if k.startswith("_")])

    print("\n" + "=" * 100)
    print(f"SURVIVAL OF THE SAME TRIAGE CHAIN "
          f"({'+'.join(args.alert_catalogs)}, SA<={args.sa_max})")
    print("-" * 100)
    print(f"{'set':26s} {'n':>8s} {'Ro5':>7s} {'Veber':>7s} {'SA ok':>7s} "
          f"{'alerted':>8s} {'SURVIVE':>9s}")
    for name in order:
        t = results[name]["triage"]
        print(f"{name:26s} {t['n']:>8,} {t['passing_ro5']:>6.1%} "
              f"{t['passing_veber']:>6.1%} "
              f"{t[f'sa_under_{args.sa_max}']:>6.1%} "
              f"{t['flagged_by_any']:>7.1%} {t['survival_rate']:>8.1%}")

    print("\n" + "=" * 100)
    print("REJECTION BY CATALOG")
    print("-" * 100)
    print(f"{'set':26s}" + "".join(f"{c[:14]:>15s}"
                                   for c in args.alert_catalogs))
    for name in order:
        row = f"{name:26s}"
        for c in args.alert_catalogs:
            row += f"{results[name]['triage']['rejected_per_catalog'][c]:>14.1%} "
        print(row)

    if report03:
        print("\n" + "=" * 100)
        print("ADMET ON EACH SET (all molecules, before triage)")
        print("-" * 100)
        eps = list(report03)
        for ep in eps:
            task = report03[ep]["task"]
            label = ("informative" if task == "classification"
                     else "interval width")
            print(f"\n{ep}  ({task})")
            print(f"  {'set':26s} {'prediction':>11s} {'in domain':>10s} "
                  f"{'mean sim':>9s} {label:>14s}")
            for name in order:
                a = results[name].get("admet", {}).get(ep)
                if not a:
                    continue
                extra = a.get("fraction_informative",
                              a.get("mean_interval_width", float("nan")))
                fmt = ("{:>13.1%}" if task == "classification"
                       else "{:>13.3f}")
                print(f"  {name:26s} {a['mean_prediction']:>11.4f} "
                      f"{a['fraction_in_domain']:>9.1%} "
                      f"{a['mean_ad_similarity']:>9.3f} "
                      + fmt.format(extra))

    print("\n" + "=" * 100)
    print("READING THIS TABLE")
    print("-" * 100)
    ref = results.get("_collection_random", {}).get("triage", {})
    if not ref:
        print("  No catalogue baseline in this run (--skip-collection), so "
              "these\n  survival rates have nothing to be compared against. "
              "Rerun without\n  --skip-collection to get the comparison that "
              "makes them meaningful.")
    if ref:
        base = ref["survival_rate"]
        print(f"  Catalogue baseline: {base:.1%} of a random draw survives.")
        for name in order:
            if name.startswith("_"):
                continue
            s = results[name]["triage"]["survival_rate"]
            verdict = ("BETTER than the catalogue" if s > base + 0.02 else
                       "WORSE than the catalogue" if s < base - 0.02 else
                       "indistinguishable from the catalogue")
            print(f"    {name:26s} {s:6.1%}  {verdict}")
        print("\n  A shortlist that survives less often than a random draw was "
              "enriched\n  in something that trades against developability.")

    print(f"\nwrote {C.RESULTS / '08_crosscheck.json'}")
    C.log("08_crosscheck.py finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
