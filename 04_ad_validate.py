#!/usr/bin/env python
"""Test whether the applicability domain is a real signal or decoration.

An AD metric is only worth reporting if error actually degrades as it says it
should. That is a measurable claim, so it gets measured here rather than
asserted. For each endpoint:

  1. A three-way scaffold-disjoint split: train / calibrate / validate. All
     three are re-derived here, independently of the model 03 saved, so the
     coverage numbers are not computed on the same molecules that set the
     conformal quantiles.
  2. Validation molecules are binned by their similarity to the training set.
     If prediction error does not worsen monotonically across those bins, the
     AD metric carries no information and the honest thing is to say so.
  3. Empirical conformal coverage, overall and per AD bin. Conformal validity
     is guaranteed only under exchangeability; a screening collection is not
     exchangeable with a set of drugs, so coverage is expected to break
     outside the domain. Watching where it breaks is the point.
  4. The same AD distance computed for a random sample of the collection,
     giving the number this whole project exists to produce: what fraction of
     what we sell is outside the domain of each model.
  5. Throughput of the AD calculation, so 05 can be sized rather than guessed.

    python -u 04_ad_validate.py
    python -u 04_ad_validate.py --only ames herg_karim
    python -u 04_ad_validate.py --collection-n 20000
    python -u 04_ad_validate.py --skip-collection

Writes results/04_ad_report.json.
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

#: Similarity bins for the AD sweep. The lowest bin is where a screening
#: collection is expected to land relative to a set of drugs.
AD_BINS = [0.0, 0.20, 0.30, 0.40, 0.50, 0.60, 1.01]


def three_way_split(scaffolds, seed: int, frac_train=0.6, frac_cal=0.2):
    """Scaffold-disjoint train / calibration / validation.

    Splitting twice with the existing helper would put calibration and
    validation scaffolds in the same pool. Here the groups are dealt out
    explicitly so all three sides are mutually scaffold-disjoint.
    """
    groups: dict[str, list] = {}
    for i, s in enumerate(scaffolds):
        groups.setdefault(s, []).append(i)
    order = sorted(groups.values(), key=lambda g: (-len(g), scaffolds[g[0]]))
    n = len(scaffolds)
    want = [int(frac_train * n), int(frac_cal * n)]
    train, cal, val = [], [], []
    for grp in order:
        if len(train) < want[0]:
            train.extend(grp)
        elif len(cal) < want[1]:
            cal.extend(grp)
        else:
            val.extend(grp)
    if not val or not cal:
        C.die("three_way_split: a side came out empty; too few scaffolds")
    return (np.array(sorted(train)), np.array(sorted(cal)),
            np.array(sorted(val)))


def bin_by_similarity(sim: np.ndarray):
    """Assign each molecule to an AD bin; returns (labels, index arrays)."""
    labels, idx = [], []
    for lo, hi in zip(AD_BINS, AD_BINS[1:]):
        mask = (sim >= lo) & (sim < hi)
        labels.append(f"{lo:.2f}-{min(hi, 1.0):.2f}")
        idx.append(np.where(mask)[0])
    return labels, idx


def monotonic_verdict(values, task: str, min_bins: int = 4) -> dict:
    """Does error actually fall as similarity to the training set rises?

    Uses Spearman correlation between bin index and bin error. A metric that
    fails this test is not an applicability domain, whatever it is called.
    """
    from scipy.stats import spearmanr

    pairs = [(i, v) for i, v in enumerate(values) if v is not None
             and np.isfinite(v)]
    if len(pairs) < min_bins:
        return {"testable": False,
                "reason": f"only {len(pairs)} populated bins; {min_bins} are "
                          f"needed before a Spearman verdict has any power"}
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    rho = float(spearmanr(xs, ys).statistic)
    # For regression, error should FALL as similarity rises (rho < 0).
    # For classification we bin AUC, which should RISE (rho > 0).
    good = rho < -0.5 if task == "regression" else rho > 0.5
    return {
        "testable": True,
        "spearman_bin_vs_performance": round(rho, 3),
        "informative": bool(good),
        "verdict": ("AD is informative: performance tracks similarity"
                    if good else
                    "AD carries little or no signal on this endpoint"),
    }


def evaluate_endpoint(name: str, task: str, kind: str, args, workers: int) -> dict:
    table = C.DATA / "reference" / f"{name}.tab"
    if not table.exists():
        C.log(f"{name}: {table} missing", level="WARN")
        return {}

    data = T.prepare_endpoint(name, table, task)
    tr, cal, val = three_way_split(data["scaffolds"], args.seed)
    C.log(f"{name}: train {len(tr):,} / calibrate {len(cal):,} / "
          f"validate {len(val):,} (scaffold-disjoint)")

    pred_cal, sigma_cal, model = T.fit_predict(
        kind, data, tr, cal, args.quick, workers, args.seed, want_sigma=True)
    pred_val, sigma_val, _ = T.fit_predict(
        kind, data, tr, val, args.quick, workers, args.seed, want_sigma=True)
    del model
    gc.collect()

    y_val = data["y"][val]
    train_fp = data["fp_packed"][tr]

    # -- AD distance for the validation set --
    t0 = time.perf_counter()
    sim_val, _ = C.tanimoto_max(data["fp_packed"][val], train_fp,
                                label=f"ad:{name}")
    ad_seconds = time.perf_counter() - t0

    loo, _ = C.tanimoto_self_max(train_fp)
    cutoff = float(np.percentile(loo, 5))

    out = {
        "task": task,
        "model_kind": kind,
        "n_train": int(len(tr)),
        "n_calibration": int(len(cal)),
        "n_validation": int(len(val)),
        "ad_cutoff_p5": round(cutoff, 4),
        "train_self_similarity_median": round(float(np.median(loo)), 4),
        "validation_similarity": {
            "min": round(float(sim_val.min()), 4),
            "median": round(float(np.median(sim_val)), 4),
            "max": round(float(sim_val.max()), 4),
            "fraction_below_cutoff": round(float((sim_val < cutoff).mean()), 4),
        },
        "overall": T.score(task, y_val, pred_val),
    }

    # -- performance by AD bin --
    labels, bins = bin_by_similarity(sim_val)
    metric = "MAE" if task == "regression" else "ROC-AUC"
    per_bin, series = {}, []
    for label, idx in zip(labels, bins):
        if len(idx) < 20:
            per_bin[label] = {"n": int(len(idx)), "note": "too few to score"}
            series.append(None)
            continue
        s = T.score(task, y_val[idx], pred_val[idx])
        s["n"] = int(len(idx))
        per_bin[label] = s
        series.append(s.get(metric))
    out["by_ad_bin"] = per_bin
    out["ad_verdict"] = monotonic_verdict(series, task)

    # -- conformal coverage, overall and by bin --
    if task == "regression":
        icp = C.icp_calibrate_regression(data["y"][cal], pred_cal, sigma_cal)
        lo, hi = C.icp_interval(icp, pred_val, sigma_val,
                               significance=args.significance)
        covered = (y_val >= lo) & (y_val <= hi)
        width = hi - lo
        out["conformal"] = {
            "nominal_coverage": 1 - args.significance,
            "empirical_coverage": round(float(covered.mean()), 4),
            "median_interval_width": round(float(np.median(width)), 4),
        }
        by_bin = {}
        for label, idx in zip(labels, bins):
            if len(idx) < 20:
                continue
            by_bin[label] = {
                "n": int(len(idx)),
                "coverage": round(float(covered[idx].mean()), 4),
                "median_width": round(float(np.median(width[idx])), 4),
            }
        out["conformal"]["by_ad_bin"] = by_bin
    else:
        proba_cal = np.column_stack([1 - pred_cal, pred_cal])
        proba_val = np.column_stack([1 - pred_val, pred_val])
        icp = C.icp_calibrate_classification(data["y"][cal], proba_cal)
        pv = C.icp_pvalues(icp, proba_val)
        sets = C.icp_prediction_set(pv, significance=args.significance)
        yb = data["y"][val].astype(int)
        covered = sets[np.arange(len(yb)), yb]
        empty = (~sets).all(axis=1)
        both = sets.all(axis=1)
        out["conformal"] = {
            "nominal_coverage": 1 - args.significance,
            "empirical_coverage": round(float(covered.mean()), 4),
            "empty_prediction_sets": round(float(empty.mean()), 4),
            "both_labels_possible": round(float(both.mean()), 4),
            "note": ("An empty prediction set is the conformal way of saying "
                     "'unlike anything I was calibrated on'."),
        }
        by_bin = {}
        for label, idx in zip(labels, bins):
            if len(idx) < 20:
                continue
            by_bin[label] = {
                "n": int(len(idx)),
                "coverage": round(float(covered[idx].mean()), 4),
                "empty_sets": round(float(empty[idx].mean()), 4),
            }
        out["conformal"]["by_ad_bin"] = by_bin

    out["_train_fp"] = train_fp
    out["_ad_seconds"] = ad_seconds
    out["_ad_pairs"] = int(len(val)) * int(len(tr))
    del data
    gc.collect()
    return out


def collection_coverage(results: dict, n: int, seed: int) -> dict:
    """How much of the collection sits outside each model's domain.

    This is the number the project exists to produce. A model with excellent
    scaffold-CV metrics that cannot legitimately be applied to 90% of the
    catalogue is not a triage tool, and saying so with a measurement is the
    deliverable.
    """
    path = C.require_collection()
    mols = []
    for _, mol in C.sample_sdf(path, n, seed=seed, progress_label="collection"):
        mol = C.standardize(mol)
        if mol is not None:
            mols.append(mol)
    C.log(f"collection sample: {len(mols):,} usable molecules")
    fp = C.pack_matrix(mols, label="fingerprint collection")

    out = {"n_sampled": len(mols), "per_endpoint": {}}
    for name, r in results.items():
        if "_train_fp" not in r:
            continue
        t0 = time.perf_counter()
        sim, _ = C.tanimoto_max(fp, r["_train_fp"], label=f"ad-collection:{name}")
        dt = time.perf_counter() - t0
        cutoff = r["ad_cutoff_p5"]
        labels, bins = bin_by_similarity(sim)
        out["per_endpoint"][name] = {
            "ad_cutoff": cutoff,
            "fraction_outside_ad": round(float((sim < cutoff).mean()), 4),
            "similarity_median": round(float(np.median(sim)), 4),
            "similarity_p95": round(float(np.percentile(sim, 95)), 4),
            "histogram": {lab: int(len(idx)) for lab, idx in zip(labels, bins)},
            "seconds": round(dt, 2),
            "pairs_per_second": int(len(mols) * r["n_train"] / max(dt, 1e-9)),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="NAME")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--significance", type=float, default=0.1,
                    help="conformal significance; 0.1 means 90%% nominal coverage")
    ap.add_argument("--collection-n", type=int, default=20000)
    ap.add_argument("--skip-collection", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    C.ensure_dirs()
    C.open_logfile("04_ad_validate")
    C.banner("04_ad_validate.py", args)
    workers = args.workers or C.n_workers()

    report03 = C.read_json(C.RESULTS / "03_model_report.json", default={}) or {}
    if not report03:
        C.die("results/03_model_report.json not found. Run 03_train_admet.py "
              "first -- 04 validates the model kind that 03 selected.")

    names = list(report03)
    if args.only:
        unknown = [n for n in args.only if n not in report03]
        if unknown:
            C.die(f"Not trained: {unknown}. Available: {names}")
        names = args.only

    results = {}
    for name in names:
        e = report03[name]
        kind = e.get("selected_model", "rf_fp")
        C.log(f"=== {name} ({e['task']}, validating {kind}) ===")
        r = evaluate_endpoint(name, e["task"], kind, args, workers)
        if r:
            results[name] = r

    collection = None
    if not args.skip_collection:
        collection = collection_coverage(results, args.collection_n, args.seed)

    serialisable = {
        n: {k: v for k, v in r.items() if not k.startswith("_")}
        for n, r in results.items()
    }
    payload = {"endpoints": serialisable, "significance": args.significance,
               "ad_bins": AD_BINS}
    if collection:
        payload["collection"] = collection

        # Size the full pass from the measured throughput rather than a guess.
        rates = [v["pairs_per_second"] for v in collection["per_endpoint"].values()]
        if rates:
            total_pairs = sum(
                4_774_670 * results[n]["n_train"]
                for n in collection["per_endpoint"])
            hours = total_pairs / float(np.median(rates)) / 3600
            payload["full_collection_ad_estimate"] = {
                "median_pairs_per_second": int(np.median(rates)),
                "total_pairs_all_endpoints": int(total_pairs),
                "hours_single_core": round(hours, 2),
                "note": ("Measured, not extrapolated from a toy. If this does "
                         "not fit the budget, 05 must either restrict the "
                         "predictive stage to a sample or reduce each "
                         "endpoint's AD reference set."),
            }
    C.write_json(C.RESULTS / "04_ad_report.json", payload)

    # -- report -----------------------------------------------------------
    print("\n" + "=" * 100)
    print("DOES THE APPLICABILITY DOMAIN PREDICT ERROR?")
    print("-" * 100)
    for name, r in results.items():
        metric = "MAE" if r["task"] == "regression" else "ROC-AUC"
        v = r["ad_verdict"]
        print(f"\n{name}  ({metric}, cutoff {r['ad_cutoff_p5']:.3f})")
        for label, s in r["by_ad_bin"].items():
            if "note" in s:
                print(f"    sim {label}   n={s['n']:>6,}   {s['note']}")
            else:
                print(f"    sim {label}   n={s['n']:>6,}   "
                      f"{metric} {s.get(metric, float('nan')):7.4f}")
        if v.get("testable"):
            print(f"    -> rho {v['spearman_bin_vs_performance']:+.3f}  "
                  f"{v['verdict']}")
        else:
            print(f"    -> not testable: {v['reason']}")

    print("\n" + "=" * 100)
    print(f"CONFORMAL COVERAGE (nominal {1 - args.significance:.0%})")
    print("-" * 100)
    for name, r in results.items():
        c = r["conformal"]
        extra = (f"median width {c['median_interval_width']:.3f}"
                 if "median_interval_width" in c
                 else f"empty sets {c['empty_prediction_sets']:.1%}")
        print(f"\n{name}: empirical {c['empirical_coverage']:.1%}  ({extra})")
        for label, b in c.get("by_ad_bin", {}).items():
            print(f"    sim {label}   n={b['n']:>6,}   "
                  f"coverage {b['coverage']:.1%}")

    if collection:
        print("\n" + "=" * 100)
        print(f"HOW MUCH OF THE COLLECTION IS OUT OF DOMAIN "
              f"(sample of {collection['n_sampled']:,})")
        print("-" * 100)
        for name, v in collection["per_endpoint"].items():
            print(f"  {name:28s} {v['fraction_outside_ad']:7.2%} outside "
                  f"(cutoff {v['ad_cutoff']:.3f}, median sim "
                  f"{v['similarity_median']:.3f})")
        est = payload.get("full_collection_ad_estimate")
        if est:
            print(f"\n  AD over the full 4,774,670 x 7 endpoints: "
                  f"{est['hours_single_core']:.1f} h single core "
                  f"({est['median_pairs_per_second']:,} pairs/s measured)")

    print(f"\nwrote {C.RESULTS / '04_ad_report.json'}")
    C.log("04_ad_validate.py finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
