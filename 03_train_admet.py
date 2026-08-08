#!/usr/bin/env python
"""Train one ADMET model per endpoint, with the baselines that could beat it.

The default assumption in this field is that a random forest on fingerprints
wins. Project 3 measured that assumption and it was false: 1-NN Tanimoto beat
RF on every one of five external metrics while losing on scaffold-split CV.
So no model here is accepted without the trivial alternatives measured on the
same splits.

Baselines, per endpoint:
  constant        mean or majority class -- the floor any model must clear
  physchem RF     6 descriptors only, no structure; catches datasets where
                  size and lipophilicity explain everything
  1-NN Tanimoto   nearest training neighbour's label; the method from
                  project 1, and the one that won in project 3
  Crippen logP    for lipophilicity only: a free calculated answer that a
                  trained model has no excuse to lose to

Three evaluation protocols, because they disagree and the disagreement is
itself a result:
  random CV       optimistic; reported only to show the size of the gap
  scaffold CV     pooled out-of-fold, the honest internal number
  official split  the TDC benchmark split, so the number is comparable to
                  the published leaderboard

Each endpoint also gets an inductive conformal calibration and an
applicability-domain threshold derived from the training set's own
leave-one-out similarity distribution, both saved for use on the collection.

    python -u 03_train_admet.py                      # all endpoints
    python -u 03_train_admet.py --only ames caco2_wang
    python -u 03_train_admet.py --quick              # small forests, for a smoke test
    python -u 03_train_admet.py --time-budget 6      # stop cleanly after 6 hours

Writes results/models/<endpoint>/ and results/03_model_report.json.
Re-running skips endpoints that already finished unless --force.
"""

from __future__ import annotations

# %%
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

LEADERBOARD_URL = "https://tdcommons.ai/benchmark/admet_group/overview/"

#: Endpoint -> (task, official metric name). Official metrics are the ones the
#: TDC leaderboard ranks on; we report ours alongside so the comparison is
#: like for like. No published numbers are hardcoded here -- look them up at
#: LEADERBOARD_URL when writing the README, do not trust a number from memory.
ENDPOINT_TASKS = {
    "solubility_aqsoldb": ("regression", "MAE"),
    "ld50_zhu": ("regression", "MAE"),
    "lipophilicity_astrazeneca": ("regression", "MAE"),
    "caco2_wang": ("regression", "MAE"),
    "herg_karim": ("classification", "ROC-AUC"),
    "ames": ("classification", "ROC-AUC"),
    "cyp3a4_veith": ("classification", "PR-AUC"),
}

#: Endpoints that exist in the official ADMET_Group benchmark. herg_karim does
#: not: it is a larger community dataset outside the group, so it gets
#: scaffold CV only and no leaderboard comparison.
IN_OFFICIAL_GROUP = set(ENDPOINT_TASKS) - {"herg_karim"}

FP_BITS_MODEL = 2048
FP_RADIUS_MODEL = 2


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def prepare_endpoint(name: str, table: Path, task: str) -> dict:
    """Standardise, deduplicate by InChIKey, featurise.

    Deduplication matters more than it looks. The fetch step found duplicate
    SMILES inside the upstream tables (43 in ld50_zhu, 23 in ames, 4 in
    caco2_wang). A duplicate structure that lands on both sides of a scaffold
    split is a free correct answer, and it inflates every metric downstream.
    Aggregating by InChIKey -- median for regression, majority for
    classification -- is the same curation used in project 3.
    """
    import pandas as pd
    from rdkit import RDLogger

    df = pd.read_csv(table, sep="\t")
    smi_col = next((c for c in ("Drug", "smiles", "SMILES", "X")
                    if c in df.columns), None)
    y_col = next((c for c in ("Y", "label", "y") if c in df.columns), None)
    if smi_col is None or y_col is None:
        C.die(f"{table.name}: expected a SMILES and a label column. "
              f"Columns present: {list(df.columns)}")

    RDLogger.DisableLog("rdApp.*")
    from rdkit import Chem

    records = []
    unparsed = 0
    prog = C.Progress(f"prep:{name}", total=len(df))
    for smi, y in zip(df[smi_col], df[y_col]):
        mol = C.standardize(Chem.MolFromSmiles(str(smi)))
        if mol is None:
            unparsed += 1
            prog.update(1)
            continue
        key = C.inchikey(mol)
        if key is None:
            unparsed += 1
            prog.update(1)
            continue
        records.append((key, Chem.MolToSmiles(mol), float(y), mol))
        prog.update(1)
    prog.done()
    RDLogger.EnableLog("rdApp.*")

    # -- aggregate duplicates --
    by_key: dict[str, list] = {}
    for key, smi, y, mol in records:
        by_key.setdefault(key, []).append((smi, y, mol))

    smiles, ys, mols, n_conflict = [], [], [], 0
    for key, group in by_key.items():
        labels = [g[1] for g in group]
        if len(group) > 1:
            if task == "regression":
                if max(labels) - min(labels) > 1.0:
                    n_conflict += 1
                y = float(np.median(labels))
            else:
                if len(set(labels)) > 1:
                    n_conflict += 1
                y = float(round(np.mean(labels)))
        else:
            y = labels[0]
        smiles.append(group[0][0])
        ys.append(y)
        mols.append(group[0][2])

    dropped = len(records) - len(mols)
    C.log(f"{name}: {len(df):,} rows -> {len(mols):,} unique structures "
          f"({unparsed} unparseable, {dropped} duplicates merged, "
          f"{n_conflict} of those had conflicting labels)")

    # -- features --
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS_MODEL, fpSize=FP_BITS_MODEL)
    X_fp = np.zeros((len(mols), FP_BITS_MODEL), dtype=np.uint8)
    desc = np.zeros((len(mols), len(C.PHYSCHEM_COLS)), dtype=np.float32)
    scaffolds = []
    prog = C.Progress(f"featurise:{name}", total=len(mols))
    for i, m in enumerate(mols):
        X_fp[i] = gen.GetFingerprintAsNumPy(m)
        p = C.physchem(m)
        desc[i] = [p[c] for c in C.PHYSCHEM_COLS]
        scaffolds.append(C.murcko_scaffold(m))
        prog.update(1)
    prog.done()

    fp_packed = C.pack_matrix(mols, n_bits=C.FP_BITS, radius=C.FP_RADIUS)

    return {
        "name": name,
        "task": task,
        "smiles": smiles,
        "y": np.asarray(ys, dtype=np.float64),
        "X_fp": X_fp,
        "X_desc": desc,
        "fp_packed": fp_packed,
        "scaffolds": scaffolds,
        "n_rows_raw": int(len(df)),
        "n_unparseable": unparsed,
        "n_duplicates_merged": dropped,
        "n_label_conflicts": n_conflict,
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def make_model(kind: str, task: str, quick: bool, workers: int, seed: int):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    n_trees = 100 if quick else 400
    kw = dict(n_estimators=n_trees, n_jobs=workers, random_state=seed,
              min_samples_leaf=2, max_features="sqrt")
    if task == "regression":
        return RandomForestRegressor(**kw)
    return RandomForestClassifier(class_weight="balanced_subsample", **kw)


def features_for(kind: str, data: dict, idx):
    if kind == "rf_fp":
        return data["X_fp"][idx]
    if kind == "rf_fp_desc":
        return np.hstack([data["X_fp"][idx], data["X_desc"][idx]])
    if kind == "rf_physchem":
        return data["X_desc"][idx][:, :6]
    raise ValueError(kind)


def fit_predict(kind: str, data: dict, tr, te, quick: bool, workers: int,
                seed: int, want_sigma: bool = False):
    """Fit one model on tr, predict te. Returns (pred, sigma, model)."""
    task = data["task"]
    Xtr, Xte = features_for(kind, data, tr), features_for(kind, data, te)
    ytr = data["y"][tr]
    model = make_model(kind, task, quick, workers, seed)
    if task == "classification":
        model.fit(Xtr, ytr.astype(int))
        proba = model.predict_proba(Xte)
        pred = proba[:, 1] if proba.shape[1] > 1 else np.zeros(len(te))
        sigma = None
        if want_sigma:
            per_tree = np.stack([t.predict_proba(Xte)[:, 1]
                                 for t in model.estimators_])
            sigma = per_tree.std(axis=0)
    else:
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        sigma = None
        if want_sigma:
            per_tree = np.stack([t.predict(Xte) for t in model.estimators_])
            sigma = per_tree.std(axis=0)
    return pred, sigma, model


def predict_1nn(data: dict, tr, te):
    """Nearest-training-neighbour label by Tanimoto similarity.

    This is the method from project 1 used as a predictor, and in project 3 it
    beat every random forest on the external benchmark. It costs one bulk
    similarity pass and no training at all.
    """
    sim, idx = C.tanimoto_max(data["fp_packed"][te], data["fp_packed"][tr])
    return data["y"][tr][idx].astype(float), sim


def predict_constant(data: dict, tr, te):
    y = data["y"][tr]
    if data["task"] == "classification":
        return np.full(len(te), float(y.mean()))
    return np.full(len(te), float(np.mean(y)))


def predict_crippen(data: dict, te):
    """Calculated logP straight from RDKit. Only meaningful for lipophilicity."""
    return data["X_desc"][te][:, C.PHYSCHEM_COLS.index("clogp")].astype(float)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def score(task: str, y_true, y_pred) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import (average_precision_score, mean_absolute_error,
                                 mean_squared_error, r2_score, roc_auc_score)

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if task == "regression":
        rho = spearmanr(y_true, y_pred).statistic if len(y_true) > 2 else float("nan")
        return {
            "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
            "R2": round(float(r2_score(y_true, y_pred)), 4),
            "Spearman": round(float(rho), 4),
        }
    yb = y_true.astype(int)
    if len(set(yb.tolist())) < 2:
        return {"ROC-AUC": float("nan"), "PR-AUC": float("nan"),
                "note": "single class in this fold"}
    return {
        "ROC-AUC": round(float(roc_auc_score(yb, y_pred)), 4),
        "PR-AUC": round(float(average_precision_score(yb, y_pred)), 4),
        "positive_rate": round(float(yb.mean()), 4),
    }


# ---------------------------------------------------------------------------
# Evaluation protocols
# ---------------------------------------------------------------------------


def make_folds(data: dict, mode: str, n_folds: int, seed: int):
    """Yield (train_idx, test_idx) pairs for random or scaffold CV."""
    n = len(data["y"])
    rng = np.random.default_rng(seed)
    if mode == "random":
        order = rng.permutation(n)
        for k in range(n_folds):
            te = order[k::n_folds]
            tr = np.setdiff1d(order, te)
            yield tr, te
        return

    # Scaffold CV: whole scaffold groups are assigned to folds, largest first,
    # always to the currently smallest fold. No scaffold is ever split.
    groups: dict[str, list] = {}
    for i, s in enumerate(data["scaffolds"]):
        groups.setdefault(s, []).append(i)
    order = sorted(groups.values(), key=lambda g: (-len(g), data["scaffolds"][g[0]]))
    buckets: list[list] = [[] for _ in range(n_folds)]
    for grp in order:
        buckets.sort(key=len)
        buckets[0].extend(grp)
    for k in range(n_folds):
        te = np.array(sorted(buckets[k]))
        tr = np.array(sorted(i for j in range(n_folds) if j != k
                             for i in buckets[j]))
        yield tr, te


def run_cv(data: dict, mode: str, n_folds: int, quick: bool, workers: int,
           seed: int) -> dict:
    """Pooled out-of-fold predictions for every model and baseline.

    Pooling out-of-fold predictions and scoring once is deliberate: averaging
    per-fold metrics hides the variance between folds and makes small folds
    count as much as large ones.
    """
    task = data["task"]
    n = len(data["y"])
    kinds = ["rf_fp", "rf_fp_desc", "rf_physchem"]
    oof = {k: np.full(n, np.nan) for k in kinds + ["nn_tanimoto", "constant"]}
    if data["name"] == "lipophilicity_astrazeneca":
        oof["crippen_logp"] = np.full(n, np.nan)

    folds = list(make_folds(data, mode, n_folds, seed))
    prog = C.Progress(f"cv:{mode}:{data['name']}", total=len(folds) * (len(kinds) + 2))
    for tr, te in folds:
        for kind in kinds:
            pred, _, model = fit_predict(kind, data, tr, te, quick, workers, seed)
            oof[kind][te] = pred
            del model
            gc.collect()
            prog.update(1)
        oof["nn_tanimoto"][te] = predict_1nn(data, tr, te)[0]
        prog.update(1)
        oof["constant"][te] = predict_constant(data, tr, te)
        prog.update(1)
        if "crippen_logp" in oof:
            oof["crippen_logp"][te] = predict_crippen(data, te)
    prog.done()

    out = {}
    for kind, pred in oof.items():
        mask = ~np.isnan(pred)
        out[kind] = score(task, data["y"][mask], pred[mask])
        out[kind]["n_scored"] = int(mask.sum())
    return out


def run_official_split(data: dict, split_dir: Path, quick: bool, workers: int,
                       seed: int) -> dict | None:
    """Evaluate on the TDC benchmark split, matched by canonical SMILES.

    The official split is distributed as SMILES lists, not row indices, and
    our table has been deduplicated by InChIKey, so the two no longer line up
    positionally. Matching on canonical SMILES is the only safe join, and any
    molecule that fails to match is reported rather than dropped silently.
    """
    import pandas as pd
    from rdkit import Chem
    from rdkit import RDLogger

    tv_path = split_dir / "train_val.csv"
    te_path = split_dir / "test.csv"
    if not (tv_path.exists() and te_path.exists()):
        return None

    RDLogger.DisableLog("rdApp.*")
    index = {s: i for i, s in enumerate(data["smiles"])}

    def to_idx(df):
        col = next((c for c in ("Drug", "smiles", "SMILES", "X")
                    if c in df.columns), None)
        if col is None:
            C.die(f"{split_dir.name}: no SMILES column in the official split. "
                  f"Columns: {list(df.columns)}")
        hit, miss = [], 0
        for s in df[col]:
            m = C.standardize(Chem.MolFromSmiles(str(s)))
            if m is None:
                miss += 1
                continue
            key = Chem.MolToSmiles(m)
            if key in index:
                hit.append(index[key])
            else:
                miss += 1
        return np.array(sorted(set(hit))), miss

    tr, miss_tr = to_idx(pd.read_csv(tv_path))
    te, miss_te = to_idx(pd.read_csv(te_path))
    RDLogger.EnableLog("rdApp.*")

    if len(tr) < 50 or len(te) < 20:
        C.log(f"{data['name']}: official split matched too few molecules "
              f"({len(tr)} train, {len(te)} test); skipping the leaderboard "
              f"comparison rather than reporting a number built on scraps",
              level="WARN")
        return None

    leak = len(set(tr.tolist()) & set(te.tolist()))
    if leak:
        C.log(f"{data['name']}: {leak} molecules are in BOTH sides of the "
              f"official split after deduplication; removing them from train",
              level="WARN")
        tr = np.array(sorted(set(tr.tolist()) - set(te.tolist())))

    out = {"n_train": int(len(tr)), "n_test": int(len(te)),
           "unmatched_train": miss_tr, "unmatched_test": miss_te,
           "removed_leaked": leak, "models": {}}

    for kind in ("rf_fp", "rf_fp_desc", "rf_physchem"):
        pred, _, model = fit_predict(kind, data, tr, te, quick, workers, seed)
        out["models"][kind] = score(data["task"], data["y"][te], pred)
        del model
        gc.collect()
    out["models"]["nn_tanimoto"] = score(
        data["task"], data["y"][te], predict_1nn(data, tr, te)[0])
    out["models"]["constant"] = score(
        data["task"], data["y"][te], predict_constant(data, tr, te))
    if data["name"] == "lipophilicity_astrazeneca":
        out["models"]["crippen_logp"] = score(
            data["task"], data["y"][te], predict_crippen(data, te))
    return out


# ---------------------------------------------------------------------------
# Final model, conformal calibration, applicability domain
# ---------------------------------------------------------------------------


def fit_final(data: dict, best_kind: str, quick: bool, workers: int,
              seed: int, cal_frac: float = 0.2) -> dict:
    """Fit the deployable model and everything the collection pass needs.

    The calibration slice is held out by SCAFFOLD, not at random. Calibrating
    on molecules that share scaffolds with the training set produces conformal
    intervals that are valid only for molecules like the training set -- which
    is precisely the assumption that fails on a combinatorial screening
    collection.
    """
    tr_idx, cal_idx = C.scaffold_split(data["scaffolds"],
                                       frac_train=1 - cal_frac, seed=seed)
    C.log(f"{data['name']}: final fit on {len(tr_idx):,}, "
          f"conformal calibration on {len(cal_idx):,} (scaffold-disjoint)")

    pred_cal, sigma_cal, model = fit_predict(
        best_kind, data, tr_idx, cal_idx, quick, workers, seed, want_sigma=True)

    if data["task"] == "regression":
        cal = C.icp_calibrate_regression(data["y"][cal_idx], pred_cal, sigma_cal)
        cal_serialisable = {"alpha": cal["alpha"].tolist(), "beta": cal["beta"],
                            "n": cal["n"]}
    else:
        proba = np.column_stack([1 - pred_cal, pred_cal])
        cal = C.icp_calibrate_classification(data["y"][cal_idx], proba)
        cal_serialisable = {"alpha": {int(k): v.tolist()
                                      for k, v in cal["alpha"].items()}}

    # -- applicability domain threshold from the training set itself --
    train_fp = data["fp_packed"][tr_idx]
    loo, _ = C.tanimoto_self_max(train_fp, label=f"ad-loo:{data['name']}")
    thresholds = {f"p{p}": round(float(np.percentile(loo, p)), 4)
                  for p in (1, 5, 10, 25, 50)}
    C.log(f"{data['name']}: training-set self-similarity "
          f"median {thresholds['p50']:.3f}, 5th percentile {thresholds['p5']:.3f} "
          f"-- the latter is the AD cutoff")

    return {
        "model": model,
        "kind": best_kind,
        "train_idx": tr_idx,
        "cal_idx": cal_idx,
        "conformal": cal_serialisable,
        "ad_thresholds": thresholds,
        "ad_threshold": thresholds["p5"],
        "train_fp": train_fp,
        "loo_similarity": loo,
    }


def save_endpoint(outdir: Path, data: dict, final: dict, report: dict) -> None:
    import joblib

    outdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final["model"], outdir / "model.joblib", compress=3)
    np.savez_compressed(
        outdir / "ad_reference.npz",
        train_fp=final["train_fp"],
        train_y=data["y"][final["train_idx"]],
        loo_similarity=final["loo_similarity"],
    )
    C.write_json(outdir / "meta.json", {
        "endpoint": data["name"],
        "task": data["task"],
        "model_kind": final["kind"],
        "fp_bits": FP_BITS_MODEL,
        "fp_radius": FP_RADIUS_MODEL,
        "ad_fp_bits": C.FP_BITS,
        "ad_threshold": final["ad_threshold"],
        "ad_thresholds": final["ad_thresholds"],
        "conformal": final["conformal"],
        "physchem_cols": C.PHYSCHEM_COLS,
        "n_train": int(len(final["train_idx"])),
        "n_calibration": int(len(final["cal_idx"])),
        "report": report,
    })


# ---------------------------------------------------------------------------


def pick_best(cv_scaffold: dict, task: str) -> str:
    """Choose the deployable model by scaffold-CV performance.

    Deliberately not hardcoded to rf_fp. Project 3 found the ranking of
    methods flips between evaluation protocols, so the choice is made from a
    measurement and the losing candidates stay in the report.
    """
    key = "MAE" if task == "regression" else "ROC-AUC"
    candidates = {k: v for k, v in cv_scaffold.items()
                  if key in v and np.isfinite(v[key]) and k != "constant"}
    if not candidates:
        return "rf_fp"
    if task == "regression":
        return min(candidates, key=lambda k: candidates[k][key])
    return max(candidates, key=lambda k: candidates[k][key])


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="NAME",
                    help="train only these endpoints")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true",
                    help="100 trees instead of 400; for smoke tests only")
    ap.add_argument("--skip-random-cv", action="store_true",
                    help="skip the optimistic protocol to halve the runtime")
    ap.add_argument("--force", action="store_true",
                    help="retrain endpoints that already have results")
    ap.add_argument("--time-budget", type=float, default=None, metavar="HOURS",
                    help="stop cleanly between endpoints after this many hours")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    C.ensure_dirs()
    C.open_logfile("03_train_admet")
    C.banner("03_train_admet.py", args)

    workers = args.workers or C.n_workers()
    budget = C.TimeBudget(args.time_budget)
    refdir = C.DATA / "reference"

    names = list(ENDPOINT_TASKS)
    if args.only:
        unknown = [n for n in args.only if n not in ENDPOINT_TASKS]
        if unknown:
            C.die(f"Unknown endpoint(s): {unknown}. Available: {names}")
        names = args.only

    report_path = C.RESULTS / "03_model_report.json"
    report = C.read_json(report_path, default={}) or {}

    for name in names:
        if budget.expired:
            C.log(f"time budget exhausted before {name}; stopping cleanly. "
                  f"Rerun to continue -- finished endpoints are skipped.",
                  level="WARN")
            break

        outdir = C.MODELS / name
        if (outdir / "meta.json").exists() and not args.force:
            C.log(f"{name}: already trained, skipping (use --force to redo)")
            continue

        table = refdir / f"{name}.tab"
        if not table.exists():
            C.log(f"{name}: {table} missing; run 01_fetch_reference.py",
                  level="WARN")
            continue

        task, official_metric = ENDPOINT_TASKS[name]
        t0 = time.time()
        C.log(f"=== {name} ({task}, official metric {official_metric}) ===")
        data = prepare_endpoint(name, table, task)

        entry = {
            "task": task,
            "official_metric": official_metric,
            "leaderboard_url": LEADERBOARD_URL,
            "n_unique": int(len(data["y"])),
            "n_rows_raw": data["n_rows_raw"],
            "n_duplicates_merged": data["n_duplicates_merged"],
            "n_label_conflicts": data["n_label_conflicts"],
            "n_unparseable": data["n_unparseable"],
            "n_scaffolds": len(set(data["scaffolds"])),
        }

        entry["cv_scaffold"] = run_cv(data, "scaffold", args.folds, args.quick,
                                      workers, args.seed)
        if not args.skip_random_cv:
            entry["cv_random"] = run_cv(data, "random", args.folds, args.quick,
                                        workers, args.seed)

        if name in IN_OFFICIAL_GROUP:
            split_dir = refdir / "admet_group" / "admet_group" / name
            if not split_dir.exists():
                split_dir = next(
                    (p for p in (refdir / "admet_group").rglob(name)
                     if p.is_dir()), None)
            if split_dir:
                entry["official_split"] = run_official_split(
                    data, split_dir, args.quick, workers, args.seed)
            else:
                C.log(f"{name}: no official split directory found under "
                      f"{refdir / 'admet_group'}", level="WARN")

        best = pick_best(entry["cv_scaffold"], task)
        entry["selected_model"] = best
        C.log(f"{name}: selected {best} by scaffold CV")

        final = fit_final(data, best, args.quick, workers, args.seed)
        entry["ad_thresholds"] = final["ad_thresholds"]
        entry["n_train_final"] = int(len(final["train_idx"]))
        entry["n_calibration"] = int(len(final["cal_idx"]))
        entry["minutes"] = round((time.time() - t0) / 60, 2)

        save_endpoint(outdir, data, final, entry)
        report[name] = entry
        C.write_json(report_path, report)
        C.log(f"{name}: done in {entry['minutes']:.1f} min -> {outdir}")

        del data, final
        gc.collect()

    # -- report -----------------------------------------------------------
    print("\n" + "=" * 104)
    print("SCAFFOLD CV (pooled out-of-fold) -- the honest internal number")
    print("-" * 104)
    for name in names:
        e = report.get(name)
        if not e or "cv_scaffold" not in e:
            continue
        metric = "MAE" if e["task"] == "regression" else "ROC-AUC"
        print(f"\n{name}  ({e['n_unique']:,} unique, "
              f"{e['n_scaffolds']:,} scaffolds, {metric})")
        rows = sorted(e["cv_scaffold"].items(),
                      key=lambda kv: kv[1].get(metric, 9e9)
                      if e["task"] == "regression"
                      else -kv[1].get(metric, -9e9))
        for kind, s in rows:
            mark = "  <- selected" if kind == e.get("selected_model") else ""
            extra = (f"R2 {s.get('R2', float('nan')):6.3f}"
                     if e["task"] == "regression"
                     else f"PR-AUC {s.get('PR-AUC', float('nan')):6.3f}")
            print(f"    {kind:16s} {metric} {s.get(metric, float('nan')):7.4f}   "
                  f"{extra}{mark}")

    print("\n" + "=" * 104)
    print("PROTOCOL DISAGREEMENT -- how much the optimistic split flatters")
    print("-" * 104)
    for name in names:
        e = report.get(name)
        if not e or "cv_random" not in e:
            continue
        metric = "MAE" if e["task"] == "regression" else "ROC-AUC"
        best = e.get("selected_model", "rf_fp")
        r = e["cv_random"].get(best, {}).get(metric)
        s = e["cv_scaffold"].get(best, {}).get(metric)
        if r is None or s is None:
            continue
        print(f"  {name:28s} {best:14s} random {r:7.4f}  scaffold {s:7.4f}  "
              f"gap {abs(r - s):7.4f}")

    print("\n" + "=" * 104)
    print(f"OFFICIAL TDC SPLIT -- compare these against {LEADERBOARD_URL}")
    print("-" * 104)
    for name in names:
        e = report.get(name)
        if not e or not e.get("official_split"):
            continue
        os_ = e["official_split"]
        metric = e["official_metric"].replace("ROC-AUC", "ROC-AUC")
        print(f"\n{name}  (train {os_['n_train']:,}, test {os_['n_test']:,}, "
              f"unmatched {os_['unmatched_train']}/{os_['unmatched_test']})")
        for kind, s in os_["models"].items():
            v = s.get(metric, s.get("MAE", s.get("ROC-AUC", float("nan"))))
            print(f"    {kind:16s} {metric} {v:7.4f}")

    print("\n" + "=" * 104)
    print("APPLICABILITY DOMAIN CUTOFFS (5th pct of training self-similarity)")
    print("-" * 104)
    for name in names:
        e = report.get(name)
        if not e or "ad_thresholds" not in e:
            continue
        t = e["ad_thresholds"]
        print(f"  {name:28s} cutoff {t['p5']:.3f}   "
              f"(median self-sim {t['p50']:.3f}, 1st pct {t['p1']:.3f})")

    print(f"\nwrote {report_path} and {C.MODELS}")
    C.log("03_train_admet.py finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
