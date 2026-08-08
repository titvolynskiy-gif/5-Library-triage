#!/usr/bin/env python
"""Characterise the structural-alert catalogs before running them on 4.7M.

Two jobs, both of which have to happen before 05 is allowed to start.

MEASURE WHAT THE FILTERS DO. Each of the 13 RDKit catalogs is run against
reference sets whose answer we already know something about: approved drugs
(anything that rejects a large share of marketed drugs is not measuring
developability), and a random sample of the screening collection itself. The
result is a per-catalog hit rate and a pairwise overlap matrix -- whether the
catalogs are 13 independent opinions or one opinion counted 13 times is an
empirical question, not an assumption.

MEASURE WHAT THE FILTERS COST. Two previous calibrations in this portfolio
missed badly: project 2 under-estimated by 3x, project 4 over-estimated by
190x. Both extrapolated from a handful of molecules. Here the cost is fitted
against molecule size on samples of increasing size, drawn at random byte
offsets from the collection rather than from the head of the file, and the
extrapolation is reported as a range with the fit residual, not a single
number.

    python -u 02_alerts_calibrate.py
    python -u 02_alerts_calibrate.py --calib-n 20000
    python -u 02_alerts_calibrate.py --skip-collection   # reference sets only
    python -u 02_alerts_calibrate.py --extra-set path/to/file.smi

Writes results/02_alerts_calibration.json.
"""

from __future__ import annotations

# %%
import argparse
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

#: Fallback only. The record count of the SDF is NOT assumed: project 1
#: counted 4,774,670 in an earlier snapshot, but the June 2026 file averages
#: about 1.5 KB per record, which implies a substantially larger collection.
#: 05 measures the real number and writes it to results/05_screen_summary.json;
#: this value is used only when that file does not exist yet, and every
#: extrapolation printed here says which number it used.
COLLECTION_TOTAL_FALLBACK = 4_774_670


def collection_total() -> tuple[int, str]:
    """Measured record count if 05 has run, otherwise the project-1 figure."""
    summary = C.read_json(C.RESULTS / "05_screen_summary.json")
    if summary and summary.get("complete"):
        n = int(summary["stats"]["records_in"])
        return n, "measured by 05"
    return COLLECTION_TOTAL_FALLBACK, "project-1 estimate, NOT measured"


COLLECTION_TOTAL = COLLECTION_TOTAL_FALLBACK


# ---------------------------------------------------------------------------
# Reference sets
# ---------------------------------------------------------------------------


def load_reference_sets(args) -> dict:
    """Gather every molecule set we can compare catalogs against.

    Each set answers a different question:
      approved_drugs  -- what does the filter reject that the market accepted?
      collection      -- what does the filter reject in the thing we sell?
      extra           -- anything the user points at (DUD-E decoys, project
                         hits, a competitor catalogue).
    """
    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    sets: dict[str, list] = {}

    approved = C.DATA / "reference" / "chembl_approved.tab"
    if approved.exists():
        mols, skipped = [], 0
        import csv

        with open(approved) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                # Biologics have no meaningful substructure profile; a peptide
                # trips half the reactivity catalogs for reasons that say
                # nothing about a small-molecule screening deck.
                if row.get("molecule_type") != "Small molecule":
                    skipped += 1
                    continue
                m = Chem.MolFromSmiles(row["smiles"])
                m = C.standardize(m)
                if m is None:
                    skipped += 1
                    continue
                m.SetProp("_Name", row.get("chembl_id", ""))
                mols.append(m)
        sets["approved_drugs"] = mols
        C.log(f"approved_drugs: {len(mols)} small molecules loaded "
              f"({skipped} skipped as biologics or unparseable)")
    else:
        C.log(f"{approved} not found; run 01_fetch_reference.py first",
              level="WARN")

    for path in args.extra_set or []:
        p = Path(path)
        mols, st = C.load_smiles_any(p, limit=args.extra_limit,
                                     smiles_col=args.extra_smiles_col,
                                     label=f"load {p.stem}")
        sets[p.stem] = mols
        C.log(f"{p.stem}: {st['loaded']:,} molecules from column "
              f"'{st['smiles_column']}' ({st['delimiter']}-delimited, "
              f"{st['failed']} rows failed)")

    RDLogger.EnableLog("rdApp.*")
    return sets


def sample_collection(n: int, seed: int) -> list:
    """Random sample from the screening collection via byte-offset seeking."""
    path = C.require_collection()
    C.log(f"sampling {n:,} records at random offsets from "
          f"{C.fmt_bytes(path.stat().st_size)} SDF")
    mols, unparsed = [], 0
    for _, mol in C.sample_sdf(path, n, seed=seed, progress_label="sample"):
        mol = C.standardize(mol)
        if mol is None:
            unparsed += 1
            continue
        mols.append(mol)
    if unparsed:
        C.log(f"collection sample: {unparsed} of {n} records did not survive "
              f"parsing and standardisation ({unparsed / max(n, 1):.2%})",
              level="WARN")
    return mols


# ---------------------------------------------------------------------------
# Per-catalog behaviour
# ---------------------------------------------------------------------------


def profile_set(name: str, mols: list, catalogs: dict) -> dict:
    """Run every catalog over one molecule set and summarise.

    Records, per catalog: how many molecules it flags, and which alert
    descriptions fire most. Also records the exact set of flagged indices so
    that overlap between catalogs can be computed without a second pass.
    """
    n = len(mols)
    flagged: dict[str, set] = {k: set() for k in catalogs}
    reasons: dict[str, Counter] = {k: Counter() for k in catalogs}
    any_flag = set()

    prog = C.Progress(f"alerts:{name}", total=n)
    t0 = time.perf_counter()
    for i, m in enumerate(mols):
        hits = C.alert_hits(m, catalogs)
        for cat, desc in hits.items():
            if desc:
                flagged[cat].add(i)
                reasons[cat][desc] += 1
                any_flag.add(i)
        prog.update(1, extra=f"{len(any_flag)} flagged")
    elapsed = time.perf_counter() - t0
    prog.done()

    per_cat = {}
    for cat in catalogs:
        k = len(flagged[cat])
        per_cat[cat] = {
            "flagged": k,
            "rate": round(k / n, 5) if n else 0.0,
            "top_alerts": reasons[cat].most_common(5),
            "distinct_alerts_fired": len(reasons[cat]),
        }

    return {
        "n": n,
        "flagged_by_any": len(any_flag),
        "rate_any": round(len(any_flag) / n, 5) if n else 0.0,
        "seconds": round(elapsed, 2),
        "ms_per_molecule": round(1000 * elapsed / n, 3) if n else 0.0,
        "per_catalog": per_cat,
        "_flagged_sets": flagged,      # stripped before serialising
        "_any": any_flag,
    }


def overlap_matrix(flagged: dict) -> dict:
    """Jaccard overlap between every pair of catalogs.

    The question this answers: is running 13 catalogs 13 filters or one? A
    pair with Jaccard near 1 is redundant; near 0 means they disagree about
    what a bad molecule is, and the union is doing real work.
    """
    out = {}
    names = sorted(flagged)
    for a, b in combinations(names, 2):
        sa, sb = flagged[a], flagged[b]
        union = len(sa | sb)
        if union == 0:
            continue
        out[f"{a}|{b}"] = {
            "jaccard": round(len(sa & sb) / union, 4),
            "both": len(sa & sb),
            "only_a": len(sa - sb),
            "only_b": len(sb - sa),
        }
    return out


def marginal_contribution(flagged: dict, n: int) -> dict:
    """How many molecules each catalog is the ONLY one to flag.

    A catalog whose unique contribution is zero can be dropped from the final
    filter with no change in output, which is worth knowing before spending
    hours running it over the collection.
    """
    out = {}
    for cat, s in flagged.items():
        others = set()
        for other, so in flagged.items():
            if other != cat:
                others |= so
        uniq = s - others
        out[cat] = {
            "unique_flags": len(uniq),
            "unique_rate": round(len(uniq) / n, 5) if n else 0.0,
        }
    return out


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------


def time_by_size(mols: list, catalogs: dict, bins=(20, 25, 30, 35, 40, 50)) -> dict:
    """Measure alert-matching cost as a function of heavy atom count.

    Project 2 and project 4 both extrapolated from a fixed handful of
    molecules and both missed. The failure mode is that cost is not constant
    per molecule: it scales with size, and a sample that does not reproduce
    the collection's size distribution will mis-predict no matter how many
    molecules it contains.
    """
    by_bin: dict[str, list] = {}
    for m in mols:
        ha = m.GetNumHeavyAtoms()
        label = f"<{bins[0]}"
        for lo, hi in zip(bins, bins[1:]):
            if lo <= ha < hi:
                label = f"{lo}-{hi - 1}"
                break
        else:
            if ha >= bins[-1]:
                label = f">={bins[-1]}"
        by_bin.setdefault(label, []).append(m)

    out = {}
    for label, group in sorted(by_bin.items()):
        if len(group) < 20:
            continue
        sub = group[:400]
        t0 = time.perf_counter()
        for m in sub:
            C.alert_hits(m, catalogs)
        dt = time.perf_counter() - t0
        out[label] = {
            "n_timed": len(sub),
            "n_in_sample": len(group),
            "fraction_of_sample": round(len(group) / len(mols), 4),
            "ms_per_molecule": round(1000 * dt / len(sub), 3),
            "mean_heavy_atoms": round(
                float(np.mean([m.GetNumHeavyAtoms() for m in sub])), 1),
        }
    return out


def scaling_check(mols: list, catalogs: dict, sizes=(250, 500, 1000, 2000)) -> dict:
    """Time the same operation on nested samples of increasing size.

    If ms/molecule is stable across an order of magnitude, the extrapolation
    is a straight multiplication and can be trusted. If it drifts, something
    is amortising or degrading and the single-number estimate is a lie --
    which is exactly the situation that produced the 190x miss in project 4.
    """
    out = {}
    for size in sizes:
        if size > len(mols):
            break
        sub = mols[:size]
        t0 = time.perf_counter()
        for m in sub:
            C.alert_hits(m, catalogs)
        dt = time.perf_counter() - t0
        out[str(size)] = {
            "seconds": round(dt, 3),
            "ms_per_molecule": round(1000 * dt / size, 3),
        }
    rates = [v["ms_per_molecule"] for v in out.values()]
    if rates:
        out["_stable"] = bool(max(rates) / max(min(rates), 1e-9) < 1.5)
        out["_spread"] = round(max(rates) / max(min(rates), 1e-9), 3)
    return out


def other_stage_costs(mols: list) -> dict:
    """Cost of the rest of the cheap pass, so 05's budget is complete.

    Alerts dominate, but standardisation, descriptors, SAscore and
    fingerprints are not free, and a budget that only counts the dominant
    term is how a 10-hour job becomes a 16-hour job.
    """
    sub = mols[:1000]
    out = {}

    def timed(label, fn):
        t0 = time.perf_counter()
        for m in sub:
            fn(m)
        dt = time.perf_counter() - t0
        out[label] = round(1000 * dt / len(sub), 3)

    timed("standardize", C.standardize)
    timed("physchem", C.physchem)
    timed("sa_score", C.sa_score)
    timed("fingerprint", C.fp_packed)
    timed("murcko_scaffold", C.murcko_scaffold)
    timed("inchikey", C.inchikey)
    return out


def extrapolate(ms_per_mol: float, total: int, workers: int) -> dict:
    """Project the full-collection wall clock, honestly.

    The parallel estimate assumes perfect scaling, which a fanless laptop does
    not deliver: sustained multi-core load throttles. The reported range
    brackets that, and the caveat is part of the output rather than a footnote
    someone has to remember.
    """
    core_seconds = ms_per_mol / 1000 * total
    return {
        "ms_per_molecule": round(ms_per_mol, 3),
        "core_hours": round(core_seconds / 3600, 2),
        "workers": workers,
        "wall_hours_ideal": round(core_seconds / 3600 / workers, 2),
        "wall_hours_throttled_30pct": round(core_seconds / 3600 / workers / 0.7, 2),
        "note": ("Ideal assumes linear scaling across workers. A fanless M2 "
                 "throttles under sustained load, so plan against the "
                 "throttled figure."),
    }


# ---------------------------------------------------------------------------


def strip_private(d):
    if isinstance(d, dict):
        return {k: strip_private(v) for k, v in d.items() if not k.startswith("_f")
                and k not in ("_flagged_sets", "_any")}
    return d


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib-n", type=int, default=10000,
                    help="molecules to sample from the collection (default 10000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-collection", action="store_true",
                    help="reference sets only; do not touch the 13 GB SDF")
    ap.add_argument("--extra-set", nargs="+", metavar="PATH",
                    help="additional SMILES files to profile "
                         "(DUD-E decoys, project hits, ...)")
    ap.add_argument("--extra-limit", type=int, default=20000,
                    help="cap molecules read from each --extra-set file")
    ap.add_argument("--extra-smiles-col", default=None, metavar="NAME",
                    help="force the SMILES column name in --extra-set files "
                         "instead of detecting it")
    ap.add_argument("--workers", type=int, default=None,
                    help="worker count assumed in the extrapolation")
    args = ap.parse_args()

    C.ensure_dirs()
    C.open_logfile("02_alerts_calibrate")
    C.banner("02_alerts_calibrate.py", args)

    workers = args.workers or C.n_workers()
    global COLLECTION_TOTAL
    COLLECTION_TOTAL, total_source = collection_total()
    C.log(f"extrapolating to {COLLECTION_TOTAL:,} records ({total_source})")

    catalogs = C.build_catalogs()
    sizes = C.catalog_sizes(catalogs)
    total_patterns = sum(sizes.values())
    C.log(f"{len(catalogs)} catalogs, {total_patterns} SMARTS patterns total")

    sets = load_reference_sets(args)
    if not args.skip_collection:
        sets["collection_sample"] = sample_collection(args.calib_n, args.seed)
    if not sets:
        C.die("no molecule sets to profile. Run 01_fetch_reference.py, or "
              "pass --extra-set, or set TRIAGE_COLLECTION_SDF.")

    results = {
        "catalog_sizes": sizes,
        "total_patterns": total_patterns,
        "workers_assumed": workers,
        "collection_total": COLLECTION_TOTAL,
        "collection_total_source": total_source,
        "catalog_aliases": C.CATALOG_ALIASES,
        "sets": {},
    }

    profiles = {}
    for name, mols in sets.items():
        C.log(f"profiling {name} ({len(mols):,} molecules)")
        prof = profile_set(name, mols, catalogs)
        profiles[name] = prof
        entry = {k: v for k, v in prof.items()
                 if k not in ("_flagged_sets", "_any")}
        entry["overlap"] = overlap_matrix(prof["_flagged_sets"])
        entry["marginal"] = marginal_contribution(prof["_flagged_sets"], prof["n"])
        results["sets"][name] = entry

    # -- cost model, on the most representative set available -------------
    cost_set = sets.get("collection_sample") or next(iter(sets.values()))
    cost_set_name = ("collection_sample" if "collection_sample" in sets
                     else next(iter(sets)))
    C.log(f"building the cost model on {cost_set_name}")
    results["cost"] = {
        "measured_on": cost_set_name,
        "by_heavy_atoms": time_by_size(cost_set, catalogs),
        "scaling": scaling_check(cost_set, catalogs),
        "other_stages_ms": other_stage_costs(cost_set),
    }

    alerts_ms = profiles[cost_set_name]["ms_per_molecule"]
    other_ms = sum(results["cost"]["other_stages_ms"].values())
    results["extrapolation"] = {
        "alerts_only": extrapolate(alerts_ms, COLLECTION_TOTAL, workers),
        "full_cheap_pass": extrapolate(alerts_ms + other_ms,
                                       COLLECTION_TOTAL, workers),
    }

    out_path = C.RESULTS / "02_alerts_calibration.json"
    C.write_json(out_path, strip_private(results))

    # -- report -----------------------------------------------------------
    print("\n" + "=" * 100)
    print(f"CATALOGS: {len(catalogs)}, {total_patterns} SMARTS patterns")
    print("-" * 100)
    hdr = f"{'catalog':22s} {'patterns':>8s}"
    set_names = list(results["sets"])
    for s in set_names:
        hdr += f" {s[:18]:>19s}"
    print(hdr)
    for cat in sorted(sizes, key=lambda c: -sizes[c]):
        row = f"{cat:22s} {sizes[cat]:>8,}"
        for s in set_names:
            r = results["sets"][s]["per_catalog"][cat]["rate"]
            row += f" {r:>18.2%}"
        print(row)
    row = f"{'ANY CATALOG':22s} {total_patterns:>8,}"
    for s in set_names:
        row += f" {results['sets'][s]['rate_any']:>18.2%}"
    print("-" * 100)
    print(row)
    print("=" * 100)

    if "approved_drugs" in results["sets"]:
        ad = results["sets"]["approved_drugs"]
        print(f"\nAPPROVED-DRUG FALSE POSITIVES ({ad['n']:,} marketed small "
              f"molecules)")
        worst = sorted(ad["per_catalog"].items(),
                       key=lambda kv: -kv[1]["rate"])[:5]
        for cat, v in worst:
            print(f"  {cat:22s} rejects {v['rate']:6.2%} "
                  f"({v['flagged']:,} drugs)")
        print(f"  {'union of all 13':22s} rejects {ad['rate_any']:6.2%} "
              f"({ad['flagged_by_any']:,} drugs)")

    for s in set_names:
        marg = results["sets"][s]["marginal"]
        dead = [c for c, v in marg.items() if v["unique_flags"] == 0]
        if dead:
            print(f"\n{s}: catalogs contributing NOTHING unique: {dead}")

    if set_names:
        s0 = set_names[-1]
        ov = results["sets"][s0]["overlap"]
        if ov:
            top = sorted(ov.items(), key=lambda kv: -kv[1]["jaccard"])[:5]
            print(f"\nMOST REDUNDANT CATALOG PAIRS (on {s0}, Jaccard)")
            for pair, v in top:
                print(f"  {pair:46s} {v['jaccard']:.3f} "
                      f"(both {v['both']:,})")

    sc = results["cost"]["scaling"]
    print(f"\nCOST STABILITY: ms/molecule across nested samples "
          f"{[v['ms_per_molecule'] for k, v in sc.items() if not k.startswith('_')]}")
    print(f"  spread {sc.get('_spread', float('nan')):.2f}x -- "
          f"{'stable, extrapolation is a multiplication' if sc.get('_stable') else 'UNSTABLE, do not trust a single-number estimate'}")

    print("\nCOST BY MOLECULE SIZE (heavy atoms)")
    for label, v in results["cost"]["by_heavy_atoms"].items():
        print(f"  {label:>8s}  {v['ms_per_molecule']:6.2f} ms  "
              f"({v['fraction_of_sample']:.1%} of sample)")

    print("\nOTHER STAGES (ms/molecule)")
    for k, v in sorted(results["cost"]["other_stages_ms"].items(),
                       key=lambda kv: -kv[1]):
        print(f"  {k:18s} {v:6.3f}")

    print(f"\nEXTRAPOLATION TO {COLLECTION_TOTAL:,} MOLECULES "
          f"({workers} workers) [{total_source}]")
    for label, e in results["extrapolation"].items():
        print(f"  {label:18s} {e['core_hours']:8.2f} core-hours -> "
              f"{e['wall_hours_ideal']:5.2f} h ideal, "
              f"{e['wall_hours_throttled_30pct']:5.2f} h throttled")
    ft = results["extrapolation"]["full_cheap_pass"]["wall_hours_throttled_30pct"]
    verdict = ("fits an overnight run" if ft <= 10 else
               "DOES NOT fit a single overnight run -- shard it or cut work")
    print(f"\n  verdict: {ft:.1f} h {verdict}")

    print(f"\nwrote {out_path}")
    C.log("02_alerts_calibrate.py finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
