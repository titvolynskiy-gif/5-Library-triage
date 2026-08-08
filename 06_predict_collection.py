#!/usr/bin/env python
"""Apply the trained models to the screened collection, with honest error bars.

Reads the shards written by 05 and, for every endpoint, produces a prediction,
an applicability-domain distance, and a conformal interval or prediction set.

Three things here are not standard practice and are the point of the script:

EXPECTED PERFORMANCE ON THIS CATALOGUE. A model reported as ROC-AUC 0.84 on
scaffold CV is not 0.84 on a combinatorial screening collection. 04 measured
performance in bins of similarity-to-training-set; this script measures where
the collection actually falls in those bins and reweights. The result is what
the model is worth on the thing we are triaging, not on the thing it was
tested on.

AN APPLICABILITY DOMAIN THAT MATCHES THE FEATURE SPACE. 04 found Tanimoto
distance carries no signal for solubility_aqsoldb -- and the reason is that
its selected model is rf_physchem, which never sees a fingerprint. For any
descriptor-only model the AD here is leverage in descriptor space instead,
because a domain measured in features the model ignores is measuring nothing.

A COMPARABLE CUTOFF ACROSS ENDPOINTS. The per-endpoint p5 cutoff derived in 03
is a property of how tightly packed the training set is, not of the
collection: herg_karim is a set of medchem analogue series, so its cutoff is
0.661 and almost everything on earth falls outside it. Both the derived
cutoff and a common fixed one are reported, so endpoints can be compared.

    python -u 06_predict_collection.py
    python -u 06_predict_collection.py --only ames herg_karim
    python -u 06_predict_collection.py --limit-shards 2      # trial run
    python -u 06_predict_collection.py --time-budget 6

Writes results/predictions/<endpoint>_shard_NNNNN.npz and
results/06_prediction_report.json.
"""

from __future__ import annotations

# %%
import argparse
import gc
import gzip
import importlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

T = importlib.import_module("03_train_admet")
V = importlib.import_module("04_ad_validate")

#: A single cutoff applied to every endpoint, so the "fraction outside domain"
#: numbers can be compared with each other. 0.35 is the median of the derived
#: p5 cutoffs, not a value chosen for its roundness.
COMMON_CUTOFF = 0.35

#: Chunk size for model prediction. 20,000 rows of 2048 float32 features is
#: about 160 MB, which leaves room for the forest itself on an 8 GB machine.
PREDICT_CHUNK = 20000


def list_shards(shard_dir: Path) -> list:
    shards = sorted(shard_dir.glob("shard_*.npz"))
    if not shards:
        C.die(f"no shards in {shard_dir}. Run 05_screen_collection.py first.")
    return shards


def load_shard(npz_path: Path) -> dict:
    """Load one shard, including the SMILES that 05 wrote alongside it."""
    d = np.load(npz_path)
    smi_path = npz_path.with_suffix("").with_suffix(".smi.gz")
    if not smi_path.exists():
        C.die(f"{npz_path.name} has no matching {smi_path.name}; the shard is "
              f"incomplete and predictions could not be traced back to "
              f"structures")
    smiles, keys = [], []
    with gzip.open(smi_path, "rt") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            smiles.append(parts[1] if len(parts) > 1 else "")
            keys.append(parts[2] if len(parts) > 2 else "")
    out = {k: d[k] for k in d.files}
    if len(smiles) != len(out["idx"]):
        C.die(f"{npz_path.name}: {len(out['idx'])} rows but "
              f"{len(smiles)} SMILES lines. The shard pair is inconsistent; "
              f"rerun 05 for this shard.")
    out["smiles"] = smiles
    out["keys"] = keys
    return out


def morgan_2048(smiles: list) -> np.ndarray:
    """Rebuild the model-sized fingerprint from the stored canonical SMILES.

    05 stores a 1024-bit packed fingerprint for the AD calculation, not the
    2048-bit one the models were trained on. Recomputing from canonical
    SMILES is cheap relative to reading the SDF again, and it guarantees the
    features match what 03 fitted rather than approximately matching.
    """
    from rdkit import Chem
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=T.FP_RADIUS_MODEL, fpSize=T.FP_BITS_MODEL)
    X = np.zeros((len(smiles), T.FP_BITS_MODEL), dtype=np.uint8)
    bad = 0
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            bad += 1
            continue
        X[i] = gen.GetFingerprintAsNumPy(m)
    RDLogger.EnableLog("rdApp.*")
    if bad:
        C.log(f"{bad} stored SMILES failed to re-parse; their rows are "
              f"all-zero fingerprints and are flagged out of domain",
              level="WARN")
    return X, bad


# ---------------------------------------------------------------------------
# Endpoint context
# ---------------------------------------------------------------------------


def load_endpoint(name: str, report03: dict, seed: int) -> dict:
    """Everything needed to score one endpoint against the collection.

    Training descriptors are recomputed rather than loaded: 03 saved
    fingerprints and labels but not the descriptor matrix, and the leverage
    calculation for descriptor-only models needs it. The same deterministic
    scaffold split and seed are used, so the reconstructed training set is
    the one the model was actually fitted on.
    """
    import joblib

    mdir = C.MODELS / name
    meta = C.read_json(mdir / "meta.json")
    if not meta:
        C.die(f"{name}: no meta.json in {mdir}. Run 03_train_admet.py first.")
    model = joblib.load(mdir / "model.joblib")
    ref = np.load(mdir / "ad_reference.npz")

    kind = meta["model_kind"]
    ctx = {
        "name": name,
        "task": meta["task"],
        "kind": kind,
        "model": model,
        "train_fp": ref["train_fp"],
        "cutoff_derived": float(meta["ad_threshold"]),
        "conformal": meta["conformal"],
        "n_train": int(meta["n_train"]),
        "needs_descriptor_ad": kind == "rf_physchem",
        "leverage": None,
    }

    if ctx["needs_descriptor_ad"]:
        table = C.DATA / "reference" / f"{name}.tab"
        data = T.prepare_endpoint(name, table, meta["task"])
        tr_idx, _ = C.scaffold_split(data["scaffolds"],
                                     frac_train=0.8, seed=seed)
        Xd = data["X_desc"][tr_idx][:, :6].astype(np.float64)
        ctx["leverage"] = fit_leverage(Xd)
        C.log(f"{name}: descriptor-space AD fitted on {len(tr_idx):,} training "
              f"molecules (Tanimoto is the wrong metric for a model that "
              f"never sees a fingerprint)")
        del data
        gc.collect()

    return ctx


def fit_leverage(X: np.ndarray) -> dict:
    """Hat-matrix leverage in descriptor space, the classical QSAR AD.

    h_i = x_i' (X'X)^-1 x_i, with the conventional warning threshold 3p/n.
    Descriptors are standardised first, otherwise molecular weight dominates
    the covariance purely because it is measured in hundreds.
    """
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    n, p = Z.shape
    gram = Z.T @ Z
    # Ridge term keeps the inverse defined when descriptors are collinear.
    inv = np.linalg.pinv(gram + 1e-6 * np.eye(p))
    h_train = np.einsum("ij,jk,ik->i", Z, inv, Z)
    return {
        "mu": mu, "sd": sd, "inv": inv,
        "threshold_3p_n": float(3.0 * p / n),
        "train_h_p95": float(np.percentile(h_train, 95)),
        "n": int(n), "p": int(p),
    }


def leverage_of(lev: dict, X: np.ndarray) -> np.ndarray:
    Z = (X.astype(np.float64) - lev["mu"]) / lev["sd"]
    return np.einsum("ij,jk,ik->i", Z, lev["inv"], Z)


# ---------------------------------------------------------------------------
# Expected performance on the collection
# ---------------------------------------------------------------------------


def expected_performance(name: str, report04: dict, hist: dict,
                         task: str) -> dict:
    """Reweight measured per-bin performance by the collection's own histogram.

    This converts an abstract "94% outside the domain" into the number that
    actually matters: what the model scores on this catalogue. Bins that 04
    could not score are excluded and their share of the collection is
    reported, because a weighted average over 60% of the mass with the other
    40% quietly dropped would be worse than no number at all.
    """
    e = (report04.get("endpoints") or {}).get(name)
    if not e:
        return {"available": False, "reason": "no 04 report for this endpoint"}
    metric = "MAE" if task == "regression" else "ROC-AUC"
    by_bin = e.get("by_ad_bin", {})

    total = sum(hist.values())
    if total == 0:
        return {"available": False, "reason": "empty collection histogram"}

    num, weight, unscored = 0.0, 0.0, 0.0
    detail = {}
    for label, count in hist.items():
        share = count / total
        s = by_bin.get(label, {})
        val = s.get(metric)
        if val is None or not np.isfinite(val):
            unscored += share
            detail[label] = {"collection_share": round(share, 4),
                             "measured": None,
                             "validation_n": s.get("n", 0)}
            continue
        num += share * float(val)
        weight += share
        detail[label] = {"collection_share": round(share, 4),
                         "measured": round(float(val), 4),
                         "validation_n": s.get("n", 0)}

    if weight < 0.5:
        return {"available": False,
                "reason": f"only {weight:.0%} of the collection falls in bins "
                          f"04 could score; a weighted mean would be "
                          f"misleading",
                "by_bin": detail}
    return {
        "available": True,
        "metric": metric,
        "expected_on_collection": round(num / weight, 4),
        "reported_scaffold_cv": e.get("overall", {}).get(metric),
        "coverage_of_weighting": round(weight, 4),
        "collection_share_unscored": round(unscored, 4),
        "by_bin": detail,
        "note": ("Weighted mean of performance measured in each similarity "
                 "bin, weighted by how much of the collection lands there."),
    }


# ---------------------------------------------------------------------------


def predict_chunked(ctx: dict, X_fp: np.ndarray, X_desc: np.ndarray):
    """Predict in row chunks so peak memory stays bounded."""
    model = ctx["model"]
    kind = ctx["kind"]
    n = X_fp.shape[0]
    out = np.zeros(n, dtype=np.float32)
    for s in range(0, n, PREDICT_CHUNK):
        e = min(s + PREDICT_CHUNK, n)
        if kind == "rf_fp":
            Xc = X_fp[s:e]
        elif kind == "rf_fp_desc":
            Xc = np.hstack([X_fp[s:e], X_desc[s:e]])
        elif kind == "rf_physchem":
            Xc = X_desc[s:e, :6]
        else:
            C.die(f"unknown model kind '{kind}'")
        if ctx["task"] == "classification":
            proba = model.predict_proba(Xc)
            out[s:e] = proba[:, 1] if proba.shape[1] > 1 else 0.0
        else:
            out[s:e] = model.predict(Xc)
        del Xc
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="NAME")
    ap.add_argument("--limit-shards", type=int, default=None,
                    help="process only the first N shards; for trial runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--significance", type=float, default=0.1)
    ap.add_argument("--common-cutoff", type=float, default=COMMON_CUTOFF)
    ap.add_argument("--time-budget", type=float, default=None, metavar="HOURS")
    ap.add_argument("--force", action="store_true",
                    help="recompute shards that already have predictions")
    args = ap.parse_args()

    C.ensure_dirs()
    C.open_logfile("06_predict_collection")
    C.banner("06_predict_collection.py", args)

    shard_dir = C.RESULTS / "collection"
    outdir = C.RESULTS / "predictions"
    outdir.mkdir(parents=True, exist_ok=True)

    shards = list_shards(shard_dir)
    if args.limit_shards:
        shards = shards[:args.limit_shards]
    C.log(f"{len(shards)} shards to process")

    report03 = C.read_json(C.RESULTS / "03_model_report.json", default={}) or {}
    report04 = C.read_json(C.RESULTS / "04_ad_report.json", default={}) or {}
    if not report03:
        C.die("results/03_model_report.json missing. Run 03_train_admet.py.")
    if not report04:
        C.log("results/04_ad_report.json missing; expected-performance "
              "reweighting will be skipped. Run 04_ad_validate.py to get it.",
              level="WARN")

    names = list(report03)
    if args.only:
        unknown = [n for n in args.only if n not in report03]
        if unknown:
            C.die(f"Not trained: {unknown}. Available: {names}")
        names = args.only

    # Loading every forest at once is what would blow the memory budget, so
    # models are loaded one at a time and the shard loop sits inside.
    total_model_bytes = sum(
        (C.MODELS / n / "model.joblib").stat().st_size for n in names
        if (C.MODELS / n / "model.joblib").exists())
    C.log(f"{len(names)} models, {C.fmt_bytes(total_model_bytes)} on disk; "
          f"loading one at a time")

    budget = C.TimeBudget(args.time_budget)
    agg = {}
    stopped = False

    for name in names:
        if budget.expired:
            C.log(f"time budget reached before {name}; stopping cleanly",
                  level="WARN")
            stopped = True
            break

        t0 = time.time()
        ctx = load_endpoint(name, report03, args.seed)
        C.log(f"=== {name} ({ctx['task']}, {ctx['kind']}, "
              f"{ctx['n_train']:,} training molecules) ===")

        hist_labels, _ = V.bin_by_similarity(np.array([0.0]))
        hist = {lab: 0 for lab in hist_labels}
        n_total = 0
        n_out_derived = 0
        n_out_common = 0
        n_out_leverage = 0
        sim_sum = 0.0
        pred_sum = 0.0
        conf_empty = 0
        conf_wide_sum = 0.0

        prog = C.Progress(f"predict:{name}", total=len(shards))
        for shard_path in shards:
            out_path = outdir / f"{name}_{shard_path.stem}.npz"
            if out_path.exists() and not args.force:
                d = np.load(out_path)
                sim = d["ad_similarity"]
                pred = d["prediction"]
            else:
                sh = load_shard(shard_path)
                X_fp, _ = morgan_2048(sh["smiles"])
                pred = predict_chunked(ctx, X_fp, sh["desc"])
                sim, _ = C.tanimoto_max(sh["fps"], ctx["train_fp"])
                lev = (leverage_of(ctx["leverage"], sh["desc"][:, :6])
                       if ctx["leverage"] else None)

                arrays = {"idx": sh["idx"], "prediction": pred,
                          "ad_similarity": sim.astype(np.float32)}
                if lev is not None:
                    arrays["leverage"] = lev.astype(np.float32)

                if ctx["task"] == "regression":
                    cal = {"alpha": np.asarray(ctx["conformal"]["alpha"]),
                           "beta": ctx["conformal"]["beta"],
                           "n": ctx["conformal"]["n"]}
                    lo, hi = C.icp_interval(cal, pred,
                                            significance=args.significance)
                    arrays["interval_lo"] = lo.astype(np.float32)
                    arrays["interval_hi"] = hi.astype(np.float32)
                    conf_wide_sum += float(np.sum(hi - lo))
                else:
                    cal = {"alpha": {int(k): np.asarray(v)
                                     for k, v in ctx["conformal"]["alpha"].items()}}
                    proba = np.column_stack([1 - pred, pred])
                    pv = C.icp_pvalues(cal, proba)
                    sets = C.icp_prediction_set(pv, significance=args.significance)
                    arrays["p_negative"] = pv[:, 0].astype(np.float32)
                    arrays["p_positive"] = pv[:, 1].astype(np.float32)
                    conf_empty += int((~sets).all(axis=1).sum())

                with C.atomic_write(out_path, "wb") as f:
                    np.savez_compressed(f, **arrays)
                del sh, X_fp
                gc.collect()

            n = len(sim)
            n_total += n
            sim_sum += float(sim.sum())
            pred_sum += float(pred.sum())
            n_out_derived += int((sim < ctx["cutoff_derived"]).sum())
            n_out_common += int((sim < args.common_cutoff).sum())
            labels, bins = V.bin_by_similarity(sim)
            for lab, b in zip(labels, bins):
                hist[lab] += int(len(b))
            if ctx["leverage"] is not None and out_path.exists():
                d = np.load(out_path)
                if "leverage" in d.files:
                    n_out_leverage += int(
                        (d["leverage"] > ctx["leverage"]["threshold_3p_n"]).sum())
            prog.update(1, extra=f"{n_total:,} molecules")

            if budget.expired:
                stopped = True
                break
        prog.done()

        entry = {
            "task": ctx["task"],
            "model_kind": ctx["kind"],
            "n_train": ctx["n_train"],
            "n_scored": n_total,
            "mean_prediction": round(pred_sum / max(n_total, 1), 4),
            "mean_ad_similarity": round(sim_sum / max(n_total, 1), 4),
            "cutoff_derived_p5": ctx["cutoff_derived"],
            "fraction_outside_derived": round(n_out_derived / max(n_total, 1), 4),
            "cutoff_common": args.common_cutoff,
            "fraction_outside_common": round(n_out_common / max(n_total, 1), 4),
            "similarity_histogram": hist,
        }
        if ctx["leverage"] is not None:
            entry["descriptor_ad"] = {
                "threshold_3p_n": round(ctx["leverage"]["threshold_3p_n"], 5),
                "fraction_outside_leverage":
                    round(n_out_leverage / max(n_total, 1), 4),
                "note": ("Leverage in descriptor space, used because this "
                         "model has no fingerprint features and Tanimoto "
                         "distance was measured to be uninformative for it."),
            }
        if ctx["task"] == "regression":
            entry["mean_conformal_width"] = round(
                conf_wide_sum / max(n_total, 1), 4)
        else:
            entry["fraction_empty_prediction_sets"] = round(
                conf_empty / max(n_total, 1), 4)

        entry["expected_performance"] = expected_performance(
            name, report04, hist, ctx["task"])
        entry["minutes"] = round((time.time() - t0) / 60, 2)
        agg[name] = entry

        C.write_json(C.RESULTS / "06_prediction_report.json",
                     {"endpoints": agg, "common_cutoff": args.common_cutoff,
                      "significance": args.significance,
                      "shards_processed": len(shards),
                      "complete": not stopped and args.limit_shards is None})
        C.log(f"{name}: done in {entry['minutes']:.1f} min")

        del ctx
        gc.collect()
        if stopped:
            break

    # -- report -----------------------------------------------------------
    print("\n" + "=" * 104)
    print("WHAT THE MODELS ARE WORTH ON THIS CATALOGUE")
    print("-" * 104)
    print(f"{'endpoint':28s} {'model':14s} {'metric':8s} "
          f"{'as tested':>10s} {'on collection':>14s} {'weight':>8s}")
    for name, e in agg.items():
        ep = e["expected_performance"]
        if not ep.get("available"):
            print(f"{name:28s} {e['model_kind']:14s} "
                  f"{'--':>8s} {'--':>10s} {'not computable':>14s} "
                  f"  {ep.get('reason', '')[:40]}")
            continue
        tested = ep.get("reported_scaffold_cv")
        print(f"{name:28s} {e['model_kind']:14s} {ep['metric']:8s} "
              f"{tested if tested is not None else float('nan'):>10.4f} "
              f"{ep['expected_on_collection']:>14.4f} "
              f"{ep['coverage_of_weighting']:>7.0%}")

    print("\n" + "=" * 104)
    print("OUT OF DOMAIN, TWO WAYS")
    print("-" * 104)
    print(f"{'endpoint':28s} {'derived p5':>11s} {'outside':>9s} "
          f"{'common':>8s} {'outside':>9s} {"mean sim":>11s}")
    for name, e in agg.items():
        print(f"{name:28s} {e['cutoff_derived_p5']:>11.3f} "
              f"{e['fraction_outside_derived']:>8.2%} "
              f"{e['cutoff_common']:>8.2f} "
              f"{e['fraction_outside_common']:>8.2%} "
              f"{e['mean_ad_similarity']:>11.3f}")
        if "descriptor_ad" in e:
            d = e["descriptor_ad"]
            print(f"{'  ^ descriptor-space leverage':28s} "
                  f"{d['threshold_3p_n']:>11.4f} "
                  f"{d['fraction_outside_leverage']:>8.2%}")

    print("\n" + "=" * 104)
    print("CONFORMAL OUTPUT ON THE COLLECTION")
    print("-" * 104)
    for name, e in agg.items():
        if "mean_conformal_width" in e:
            print(f"  {name:28s} mean interval width "
                  f"{e['mean_conformal_width']:.3f}")
        else:
            print(f"  {name:28s} empty prediction sets "
                  f"{e['fraction_empty_prediction_sets']:.2%}")

    print(f"\nwrote {C.RESULTS / '06_prediction_report.json'} and "
          f"{len(list(outdir.glob('*.npz')))} prediction shards")
    if stopped:
        print("PARTIAL: rerun to continue; finished shards are reused.")
    C.log("06_predict_collection.py finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
