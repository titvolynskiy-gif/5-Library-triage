#!/usr/bin/env python
"""Assemble the triage result: the funnel, the overlaps, the clean subset.

Everything before this script measured something. This one decides what the
measurements mean for the catalogue and writes the deliverable.

Four parts:

THE FUNNEL. How many molecules survive each filter, in the order a supplier
would apply them, plus each filter's marginal contribution -- how many
molecules it is the only one to reject. A filter with zero marginal
contribution is dead weight and gets named as such.

THE OVERLAP. Pairwise Jaccard between catalogs across all 4.7M molecules,
with the two known aliases collapsed first. Without collapsing, two pairs
score exactly 1.000 and look like a discovery instead of an RDKit packaging
artefact.

WHAT THE CONFORMAL PREDICTOR ACTUALLY SAID. 06 reported the fraction of empty
prediction sets and it was zero everywhere, which is easy to misread as "the
models are confident". It is not. For a molecule far outside the domain the
classifier sits near 0.5, which is unremarkable for BOTH classes, so both
p-values are large and the prediction set is {0, 1} -- "could be either".
That is the real measure of an uninformative prediction, and it is computed
here from the p-values 06 stored.

THE CONTROL. The same filter chain is applied to approved drugs. A triage
rule that rejects most of the molecules that reached the market is measuring
something other than developability, and the number belongs next to the
funnel rather than in a footnote.

    python -u 07_report.py
    python -u 07_report.py --alert-catalogs PAINS_A PAINS_B PAINS_C BRENK NIH
    python -u 07_report.py --sa-max 4.5 --require-in-domain herg_karim ames
    python -u 07_report.py --no-export        # statistics only, no subset file

Writes results/07_triage_report.json and results/clean_subset.smi.gz.
"""

from __future__ import annotations

# %%
import argparse
import gzip
import importlib
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

V = importlib.import_module("04_ad_validate")

#: Default alert set for the clean subset. Deliberately NOT all 13: the
#: measurement in 02 and 05 showed the broad medicinal-chemistry catalogs
#: reject 40% of the collection and 78% of approved drugs, which is not a
#: developability signal. PAINS and Brenk are the two sets with a published
#: rationale tied to assay interference and reactivity.
DEFAULT_ALERT_CATALOGS = ["PAINS_A", "PAINS_B", "PAINS_C", "BRENK"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_screen(shard_dir: Path, limit: int | None = None) -> dict:
    """Read every 05 shard into compact in-memory arrays.

    Alert flags are packed into one uint16 bitmask per molecule rather than a
    13-column uint8 matrix: 9.5 MB instead of 62 MB for the full collection,
    and every overlap question becomes a bitwise operation.
    """
    shards = sorted(shard_dir.glob("shard_*.npz"))
    if not shards:
        C.die(f"no shards in {shard_dir}. Run 05_screen_collection.py first.")
    if limit:
        shards = shards[:limit]

    idx_parts, mask_parts, rule_parts, sa_parts = [], [], [], []
    prog = C.Progress("load screen", total=len(shards))
    for path in shards:
        d = np.load(path)
        flags = d["flags"]
        if flags.shape[1] != len(C.ALERT_CATALOGS):
            C.die(f"{path.name}: {flags.shape[1]} alert columns but "
                  f"{len(C.ALERT_CATALOGS)} catalogs are declared. The shard "
                  f"was written by a different version; rerun 05.")
        weights = (1 << np.arange(flags.shape[1], dtype=np.uint16))
        mask_parts.append((flags.astype(np.uint16) * weights).sum(axis=1)
                          .astype(np.uint16))
        idx_parts.append(d["idx"])
        rule_parts.append(d["rules"])
        sa_parts.append(d["sa"])
        prog.update(1)
    prog.done()

    return {
        "shards": shards,
        "idx": np.concatenate(idx_parts),
        "mask": np.concatenate(mask_parts),
        "rules": np.concatenate(rule_parts),
        "sa": np.concatenate(sa_parts),
    }


def catalog_bit(name: str) -> int:
    return C.ALERT_CATALOGS.index(name)


def flagged_by(mask: np.ndarray, name: str) -> np.ndarray:
    return (mask & np.uint16(1 << catalog_bit(name))) != 0


# ---------------------------------------------------------------------------
# Funnel and overlap
# ---------------------------------------------------------------------------


def build_funnel(screen: dict, alert_catalogs: list, sa_max: float) -> dict:
    """Sequential survivor counts, in the order a supplier would apply them."""
    n = len(screen["idx"])
    alive = np.ones(n, dtype=bool)
    steps = [{"filter": "parsed and standardised", "removed": 0, "remaining": n}]

    def apply(label, keep):
        nonlocal alive
        before = int(alive.sum())
        alive = alive & keep
        after = int(alive.sum())
        steps.append({"filter": label, "removed": before - after,
                      "remaining": after,
                      "removed_pct_of_start": round((before - after) / n, 5)})

    apply("Lipinski Ro5 (<=1 violation)", screen["rules"][:, 0] == 1)
    apply("Veber", screen["rules"][:, 1] == 1)
    apply(f"SAscore <= {sa_max}", screen["sa"] <= sa_max)
    for cat in alert_catalogs:
        apply(f"no {cat} alert", ~flagged_by(screen["mask"], cat))

    return {"n_start": n, "steps": steps, "n_final": int(alive.sum()),
            "survival_rate": round(float(alive.mean()), 5), "mask": alive}


def overlap_and_marginals(mask: np.ndarray, catalogs: list) -> dict:
    """Jaccard and unique contribution for every catalog, over all molecules."""
    sets = {c: flagged_by(mask, c) for c in catalogs}
    n = len(mask)

    pairs = {}
    for a, b in combinations(catalogs, 2):
        inter = int((sets[a] & sets[b]).sum())
        union = int((sets[a] | sets[b]).sum())
        if union == 0:
            continue
        pairs[f"{a}|{b}"] = {"jaccard": round(inter / union, 4),
                             "both": inter,
                             "only_a": int((sets[a] & ~sets[b]).sum()),
                             "only_b": int((sets[b] & ~sets[a]).sum())}

    marg = {}
    for cat in catalogs:
        others = np.zeros(n, dtype=bool)
        for other in catalogs:
            if other != cat:
                others |= sets[other]
        uniq = int((sets[cat] & ~others).sum())
        marg[cat] = {"flagged": int(sets[cat].sum()),
                     "rate": round(float(sets[cat].mean()), 5),
                     "unique_flags": uniq,
                     "unique_rate": round(uniq / n, 6)}

    any_flag = np.zeros(n, dtype=bool)
    for cat in catalogs:
        any_flag |= sets[cat]
    return {"pairs": pairs, "marginal": marg,
            "flagged_by_any": int(any_flag.sum()),
            "rate_any": round(float(any_flag.mean()), 5)}


# ---------------------------------------------------------------------------
# What the conformal predictor actually said
# ---------------------------------------------------------------------------


def conformal_informativeness(pred_dir: Path, endpoint: str, task: str,
                              significance: float) -> dict:
    """Recover the fraction of predictions that carry no information.

    For a classifier, a prediction set containing BOTH labels means the model
    declined to choose; an EMPTY set means the molecule was atypical of both
    classes. 06 reported only the second, which is close to zero by
    construction and reads as false confidence. Both are computed here.

    For a regressor the analogue is interval width: an interval wider than
    the spread of the training labels is formally valid and practically
    useless, so it is reported as a fraction of the label range.
    """
    files = sorted(pred_dir.glob(f"{endpoint}_shard_*.npz"))
    if not files:
        return {"available": False, "reason": "no prediction shards"}

    n = both = empty = 0
    widths = []
    prog = C.Progress(f"conformal:{endpoint}", total=len(files))
    for f in files:
        d = np.load(f)
        if task == "classification":
            if "p_positive" not in d.files:
                return {"available": False,
                        "reason": "prediction shards carry no p-values; "
                                  "rerun 06"}
            pv = np.column_stack([d["p_negative"], d["p_positive"]])
            sets = pv > significance
            both += int(sets.all(axis=1).sum())
            empty += int((~sets).all(axis=1).sum())
            n += len(pv)
        else:
            if "interval_hi" not in d.files:
                return {"available": False,
                        "reason": "prediction shards carry no intervals; "
                                  "rerun 06"}
            widths.append(d["interval_hi"] - d["interval_lo"])
            n += len(d["interval_hi"])
        prog.update(1)
    prog.done()

    if task == "classification":
        return {
            "available": True, "n": n,
            "fraction_both_labels": round(both / max(n, 1), 4),
            "fraction_empty": round(empty / max(n, 1), 4),
            "fraction_decisive": round(1 - (both + empty) / max(n, 1), 4),
            "note": ("'both labels' is the model declining to choose. It is "
                     "the honest measure of an uninformative prediction; "
                     "'empty' requires atypicality for both classes at once "
                     "and is near zero by construction."),
        }
    w = np.concatenate(widths)
    return {"available": True, "n": n,
            "median_width": round(float(np.median(w)), 4),
            "p90_width": round(float(np.percentile(w, 90)), 4)}


# ---------------------------------------------------------------------------
# Approved-drug control
# ---------------------------------------------------------------------------


def approved_control(alert_catalogs: list, sa_max: float) -> dict:
    """Run the identical chain over marketed drugs.

    The comparison only means something if the rules are byte-identical to
    the ones applied to the collection, so the same helpers are used rather
    than a re-implementation.
    """
    import csv

    from rdkit import Chem
    from rdkit import RDLogger

    path = C.DATA / "reference" / "chembl_approved.tab"
    if not path.exists():
        return {"available": False, "reason": f"{path} not found"}

    RDLogger.DisableLog("rdApp.*")
    catalogs = C.build_catalogs(alert_catalogs)
    n = ro5 = veber = sa_ok = 0
    per_cat = {c: 0 for c in alert_catalogs}
    survivors = 0
    prog = C.Progress("approved control")
    with open(path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row.get("molecule_type") != "Small molecule":
                continue
            mol = C.standardize(Chem.MolFromSmiles(row["smiles"]))
            if mol is None:
                continue
            n += 1
            p = C.physchem(mol)
            ok_ro5 = C.passes_ro5(p)
            ok_veber = C.passes_veber(p)
            sa = C.sa_score(mol)
            ro5 += ok_ro5
            veber += ok_veber
            sa_ok += sa <= sa_max
            fired = False
            for cat, catalog in catalogs.items():
                if catalog.GetFirstMatch(mol) is not None:
                    per_cat[cat] += 1
                    fired = True
            if ok_ro5 and ok_veber and sa <= sa_max and not fired:
                survivors += 1
            prog.update(1)
    prog.done()
    RDLogger.EnableLog("rdApp.*")

    if n == 0:
        return {"available": False, "reason": "no small molecules parsed"}
    return {
        "available": True, "n": n,
        "passing_ro5": round(ro5 / n, 4),
        "passing_veber": round(veber / n, 4),
        f"sa_under_{sa_max}": round(sa_ok / n, 4),
        "per_catalog_rejected": {c: round(v / n, 4) for c, v in per_cat.items()},
        "surviving_full_chain": survivors,
        "survival_rate": round(survivors / n, 4),
    }


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_subset(screen: dict, keep: np.ndarray, endpoints: dict,
                  out_path: Path, significance: float = 0.1) -> dict:
    """Write the surviving molecules with their predictions and AD flags."""
    keep_idx = set(screen["idx"][keep].tolist())
    ep_names = list(endpoints)

    # Predictions are stored per shard in the same row order as the screen
    # shards, so they can be zipped together shard by shard without holding
    # the whole collection in memory.
    written = 0
    tmp = out_path.with_suffix(out_path.suffix + ".partial")
    prog = C.Progress("export", total=len(screen["shards"]))
    with gzip.open(tmp, "wt") as out:
        header = ["record_index", "smiles", "inchikey", "sascore"]
        for e in ep_names:
            header += [f"{e}_pred", f"{e}_ad_similarity", f"{e}_in_domain",
                       f"{e}_informative"]
        out.write("\t".join(header) + "\n")

        for shard_path in screen["shards"]:
            d = np.load(shard_path)
            smi_path = shard_path.with_suffix("").with_suffix(".smi.gz")
            rows = []
            with gzip.open(smi_path, "rt") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    rows.append((int(parts[0]), parts[1],
                                 parts[2] if len(parts) > 2 else ""))
            preds = {}
            for e in ep_names:
                p = (C.RESULTS / "predictions" /
                     f"{e}_{shard_path.stem}.npz")
                if not p.exists():
                    continue
                dd = np.load(p)
                # "Informative" is a stronger and more useful flag than
                # in-domain: for a classifier it means the conformal set
                # named exactly one label; for a regressor it means the
                # interval is narrower than the training label spread.
                if "p_positive" in dd.files:
                    sets = np.column_stack(
                        [dd["p_negative"], dd["p_positive"]]) > significance
                    inf = sets.sum(axis=1) == 1
                elif "interval_hi" in dd.files:
                    width = dd["interval_hi"] - dd["interval_lo"]
                    spread = endpoints[e].get("label_spread")
                    inf = (width < spread) if spread else np.ones(
                        len(width), dtype=bool)
                else:
                    inf = np.zeros(len(dd["prediction"]), dtype=bool)
                preds[e] = (dd["prediction"], dd["ad_similarity"], inf)
            sa = d["sa"]
            for i, (rec, smi, key) in enumerate(rows):
                if rec not in keep_idx:
                    continue
                fields = [str(rec), smi, key, f"{sa[i]:.3f}"]
                for e in ep_names:
                    if e in preds:
                        pr, sim, inf = preds[e]
                        cutoff = endpoints[e]["cutoff"]
                        fields += [f"{pr[i]:.4f}", f"{sim[i]:.3f}",
                                   "1" if sim[i] >= cutoff else "0",
                                   "1" if inf[i] else "0"]
                    else:
                        fields += ["", "", "", ""]
                out.write("\t".join(fields) + "\n")
                written += 1
            prog.update(1)
    prog.done()
    tmp.replace(out_path)
    return {"path": str(out_path), "rows": written,
            "bytes": out_path.stat().st_size}


# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alert-catalogs", nargs="+", default=DEFAULT_ALERT_CATALOGS,
                    metavar="NAME",
                    help="catalogs used to reject in the clean subset")
    ap.add_argument("--sa-max", type=float, default=4.5,
                    help="maximum SAscore for the clean subset")
    ap.add_argument("--require-in-domain", nargs="*", default=[], metavar="EP",
                    help="also require the molecule to be inside these "
                         "endpoints' applicability domains")
    ap.add_argument("--significance", type=float, default=0.1)
    ap.add_argument("--limit-shards", type=int, default=None)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--skip-control", action="store_true")
    args = ap.parse_args()

    C.ensure_dirs()
    C.open_logfile("07_report")
    C.banner("07_report.py", args)

    unknown = [c for c in args.alert_catalogs if c not in C.ALERT_CATALOGS]
    if unknown:
        C.die(f"unknown catalog(s) {unknown}. Available: {C.ALERT_CATALOGS}")

    t0 = time.time()
    screen = load_screen(C.RESULTS / "collection", args.limit_shards)
    n = len(screen["idx"])
    C.log(f"{n:,} screened molecules loaded, "
          f"{C.fmt_bytes(screen['mask'].nbytes + screen['sa'].nbytes)} in memory")

    report06 = C.read_json(C.RESULTS / "06_prediction_report.json",
                           default={}) or {}
    endpoints = report06.get("endpoints", {})

    # -- domain requirement -----------------------------------------------
    bad_ep = [e for e in args.require_in_domain if e not in endpoints]
    if bad_ep:
        C.die(f"no predictions for {bad_ep}. Available: {list(endpoints)}")

    report03 = C.read_json(C.RESULTS / "03_model_report.json", default={}) or {}
    ep_cutoffs = {}
    for e, v in endpoints.items():
        spread = None
        cv = (report03.get(e) or {}).get("cv_scaffold", {})
        const = cv.get("constant", {})
        if v["task"] == "regression" and "RMSE" in const:
            # The constant baseline's RMSE is the training label spread; an
            # interval wider than that says nothing the mean did not say.
            spread = 2 * float(const["RMSE"])
        ep_cutoffs[e] = {"cutoff": v["cutoff_derived_p5"], "task": v["task"],
                         "label_spread": spread}

    funnel = build_funnel(screen, args.alert_catalogs, args.sa_max)
    keep = funnel.pop("mask")

    for e in args.require_in_domain:
        sim_all = np.zeros(n, dtype=np.float32)
        pos = 0
        for shard_path in screen["shards"]:
            p = C.RESULTS / "predictions" / f"{e}_{shard_path.stem}.npz"
            if not p.exists():
                C.die(f"missing prediction shard {p.name}; rerun 06")
            s = np.load(p)["ad_similarity"]
            sim_all[pos:pos + len(s)] = s
            pos += len(s)
        before = int(keep.sum())
        keep &= sim_all >= ep_cutoffs[e]["cutoff"]
        funnel["steps"].append({
            "filter": f"inside {e} applicability domain",
            "removed": before - int(keep.sum()),
            "remaining": int(keep.sum()),
            "removed_pct_of_start": round((before - int(keep.sum())) / n, 5)})
    funnel["n_final"] = int(keep.sum())
    funnel["survival_rate"] = round(float(keep.mean()), 5)

    # -- overlap over the distinct catalogs only --------------------------
    distinct = [c for c in C.ALERT_CATALOGS if c not in C.CATALOG_ALIASES]
    overlap = overlap_and_marginals(screen["mask"], distinct)

    # -- conformal informativeness ----------------------------------------
    conformal = {}
    for e, meta in endpoints.items():
        conformal[e] = conformal_informativeness(
            C.RESULTS / "predictions", e, meta["task"], args.significance)

    control = ({} if args.skip_control
               else approved_control(args.alert_catalogs, args.sa_max))

    export = None
    if not args.no_export:
        export = export_subset(screen, keep, ep_cutoffs,
                               C.RESULTS / "clean_subset.smi.gz",
                               significance=args.significance)

    payload = {
        "n_screened": n,
        "alert_catalogs_used": args.alert_catalogs,
        "sa_max": args.sa_max,
        "require_in_domain": args.require_in_domain,
        "distinct_catalogs": distinct,
        "catalog_aliases": C.CATALOG_ALIASES,
        "funnel": funnel,
        "overlap": overlap,
        "conformal": conformal,
        "approved_control": control,
        "export": export,
        "minutes": round((time.time() - t0) / 60, 2),
    }
    C.write_json(C.RESULTS / "07_triage_report.json", payload)

    # -- report -----------------------------------------------------------
    print("\n" + "=" * 92)
    print(f"TRIAGE FUNNEL  ({n:,} molecules in)")
    print("-" * 92)
    print(f"{'filter':44s} {'removed':>12s} {'remaining':>12s} {'kept':>8s}")
    for s in funnel["steps"]:
        print(f"{s['filter']:44s} {s['removed']:>12,} {s['remaining']:>12,} "
              f"{s['remaining'] / n:>7.2%}")
    print("-" * 92)
    print(f"{'FINAL CLEAN SUBSET':44s} {'':>12s} {funnel['n_final']:>12,} "
          f"{funnel['survival_rate']:>7.2%}")

    if control.get("available"):
        print("\n" + "=" * 92)
        print(f"THE SAME CHAIN APPLIED TO {control['n']:,} APPROVED DRUGS")
        print("-" * 92)
        print(f"  passing Ro5              {control['passing_ro5']:7.2%}")
        print(f"  passing Veber            {control['passing_veber']:7.2%}")
        for cat in args.alert_catalogs:
            print(f"  rejected by {cat:20s} "
                  f"{control['per_catalog_rejected'][cat]:7.2%}")
        print(f"  SURVIVING THE FULL CHAIN {control['survival_rate']:7.2%} "
              f"({control['surviving_full_chain']:,} drugs)")
        print(f"\n  collection survival {funnel['survival_rate']:.2%} vs "
              f"approved-drug survival {control['survival_rate']:.2%}")

    print("\n" + "=" * 92)
    print(f"CATALOG CONTRIBUTION ACROSS ALL {n:,} MOLECULES "
          f"({len(distinct)} distinct rule sets)")
    print("-" * 92)
    print(f"{'catalog':24s} {'flags':>12s} {'rate':>8s} {'unique':>12s} "
          f"{'unique rate':>12s}")
    for cat in sorted(overlap["marginal"],
                      key=lambda c: -overlap["marginal"][c]["flagged"]):
        m = overlap["marginal"][cat]
        print(f"{cat:24s} {m['flagged']:>12,} {m['rate']:>7.2%} "
              f"{m['unique_flags']:>12,} {m['unique_rate']:>11.3%}")
    dead = [c for c, m in overlap["marginal"].items() if m["unique_flags"] == 0]
    print(f"\n  union of all {len(distinct)}: {overlap['flagged_by_any']:,} "
          f"({overlap['rate_any']:.2%})")
    if dead:
        print(f"  contributing nothing unique: {dead}")

    print("\n" + "=" * 92)
    print("MOST REDUNDANT CATALOG PAIRS (aliases already collapsed)")
    print("-" * 92)
    top = sorted(overlap["pairs"].items(), key=lambda kv: -kv[1]["jaccard"])[:8]
    for pair, v in top:
        print(f"  {pair:48s} J={v['jaccard']:.3f}  both {v['both']:>10,}")

    print("\n" + "=" * 92)
    print("HOW OFTEN THE CONFORMAL PREDICTOR DECLINED TO ANSWER")
    print("-" * 92)
    for e, c in conformal.items():
        if not c.get("available"):
            print(f"  {e:28s} {c.get('reason')}")
        elif "fraction_both_labels" in c:
            print(f"  {e:28s} both labels {c['fraction_both_labels']:7.2%}   "
                  f"empty {c['fraction_empty']:6.2%}   "
                  f"decisive {c['fraction_decisive']:7.2%}")
        else:
            print(f"  {e:28s} median interval width {c['median_width']:.3f}, "
                  f"p90 {c['p90_width']:.3f}")

    if export:
        print(f"\nwrote {export['rows']:,} molecules to {export['path']} "
              f"({C.fmt_bytes(export['bytes'])})")
    print(f"wrote {C.RESULTS / '07_triage_report.json'}")
    C.log("07_report.py finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
