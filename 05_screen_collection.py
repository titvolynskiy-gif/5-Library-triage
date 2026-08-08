#!/usr/bin/env python
"""Stream the whole screening collection through the cheap structural filters.

This is the one long job in the pipeline and the only one that touches the
13 GB SDF end to end. It computes, for every molecule: standardised structure
and InChIKey, twelve physicochemical descriptors, Lipinski and Veber flags,
all 13 RDKit alert catalogs, the Ertl SAscore, and a packed Morgan
fingerprint for the applicability-domain step in 06.

Nothing predictive happens here. That separation is forced by 8 GB of RAM:
six worker processes each holding seven random forests would not fit, so the
structural pass is parallel and the predictive pass in 06 is vectorised and
single-process.

Design notes that matter if this ever needs changing:

* Parsing is done in the workers, not the parent. The parent reads raw text
  between '$$$$' delimiters and ships strings; RDKit molecules are expensive
  to pickle and there is no reason to build them twice.
* Filter catalogs are built once per worker in an initializer. Building 1585
  SMARTS patterns per batch would dominate the runtime.
* Output is sharded. A single output file would have to be held open and
  rewritten on resume; shards are written atomically and a crashed run loses
  at most one shard.
* Progress is by bytes of the SDF consumed, so the ETA is meaningful from the
  first minute rather than after the first shard.

    python -u 05_screen_collection.py
    python -u 05_screen_collection.py --limit 50000        # trial run
    python -u 05_screen_collection.py --time-budget 8      # stop cleanly
    python -u 05_screen_collection.py --resume             # continue after a stop
    python -u 05_screen_collection.py --restart            # discard progress

Writes results/collection/shard_NNNNN.npz + .smi.gz, and a checkpoint.
"""

from __future__ import annotations

# %%
import argparse
import gzip
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OUTDIR_NAME = "collection"

# Per-worker globals, populated by _init_worker.
_CATALOGS = None
_CAT_NAMES = None


def _init_worker():
    """Build the expensive per-process state exactly once."""
    global _CATALOGS, _CAT_NAMES
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    _CATALOGS = C.build_catalogs()
    _CAT_NAMES = list(_CATALOGS)
    # Warm the SAscore fragment table and the fingerprint generator now, so
    # the cost does not land on the first batch and skew the rate readout.
    from rdkit import Chem

    warm = Chem.MolFromSmiles("CCO")
    C.sa_score(warm)
    C.fp_packed(warm)


def _process_batch(payload):
    """Featurise one batch of raw SDF records. Runs in a worker process.

    Returns plain numpy arrays and strings so the result pickles cheaply.
    A record that fails to parse is counted and dropped rather than aborting
    the batch: on 4.7M records some fraction will always be unusable, and
    losing a whole shard to one bad entry is not acceptable.
    """
    from rdkit import Chem

    start_index, blocks = payload
    n = len(blocks)
    n_cat = len(_CAT_NAMES)

    idx = np.empty(n, dtype=np.int64)
    desc = np.empty((n, len(C.PHYSCHEM_COLS)), dtype=np.float32)
    sa = np.empty(n, dtype=np.float32)
    flags = np.zeros((n, n_cat), dtype=np.uint8)
    rules = np.zeros((n, 2), dtype=np.uint8)          # ro5, veber
    fps = np.zeros((n, C.FP_BITS // 64), dtype=np.uint64)
    smiles, keys, names = [], [], []

    kept = 0
    n_unparsed = 0
    n_nostd = 0
    for offset, block in enumerate(blocks):
        mol = Chem.MolFromMolBlock(block, sanitize=True, removeHs=False)
        if mol is None:
            n_unparsed += 1
            continue
        name = ""
        if mol.HasProp("_Name"):
            name = mol.GetProp("_Name")
        mol = C.standardize(mol)
        if mol is None:
            n_nostd += 1
            continue

        p = C.physchem(mol)
        idx[kept] = start_index + offset
        desc[kept] = [p[c] for c in C.PHYSCHEM_COLS]
        rules[kept, 0] = 1 if C.passes_ro5(p) else 0
        rules[kept, 1] = 1 if C.passes_veber(p) else 0
        sa[kept] = C.sa_score(mol)
        for j, cat in enumerate(_CAT_NAMES):
            entry = _CATALOGS[cat].GetFirstMatch(mol)
            flags[kept, j] = 1 if entry is not None else 0
        fps[kept] = C.fp_packed(mol)
        smiles.append(Chem.MolToSmiles(mol))
        keys.append(C.inchikey(mol) or "")
        names.append(name.replace("\t", " "))
        kept += 1

    return {
        "idx": idx[:kept], "desc": desc[:kept], "sa": sa[:kept],
        "flags": flags[:kept], "rules": rules[:kept], "fps": fps[:kept],
        "smiles": smiles, "keys": keys, "names": names,
        "n_in": n, "n_unparsed": n_unparsed, "n_nostd": n_nostd,
    }


def iter_raw_records(path: Path, start_record: int, batch_size: int,
                     limit: int | None):
    """Yield (start_index, [molblock, ...]) without building any molecules.

    The parent process does the minimum possible work: split the stream on
    the '$$$$' terminator and hand text to the pool. Bytes consumed are
    tracked so the caller can drive a byte-based progress bar.
    """
    opener = gzip.open if path.suffix == ".gz" else open
    batch, batch_start = [], start_record
    record = []
    index = 0
    consumed = 0
    emitted = 0

    with opener(path, "rb") as fh:
        for line in fh:
            consumed += len(line)
            if line.rstrip(b"\r\n") == b"$$$$":
                if index >= start_record:
                    if not batch:
                        batch_start = index
                    batch.append(b"".join(record).decode("utf-8", "replace"))
                    if len(batch) >= batch_size:
                        yield batch_start, batch, consumed
                        emitted += len(batch)
                        batch = []
                        if limit is not None and emitted >= limit:
                            return
                record = []
                index += 1
            else:
                record.append(line)
    if batch:
        yield batch_start, batch, consumed


def write_shard(outdir: Path, shard_id: int, chunks: list) -> dict:
    """Concatenate accumulated batches and write one shard atomically."""
    idx = np.concatenate([c["idx"] for c in chunks])
    desc = np.concatenate([c["desc"] for c in chunks])
    sa = np.concatenate([c["sa"] for c in chunks])
    flags = np.concatenate([c["flags"] for c in chunks])
    rules = np.concatenate([c["rules"] for c in chunks])
    fps = np.concatenate([c["fps"] for c in chunks])

    npz = outdir / f"shard_{shard_id:05d}.npz"
    with C.atomic_write(npz, "wb") as f:
        np.savez_compressed(f, idx=idx, desc=desc, sa=sa, flags=flags,
                            rules=rules, fps=fps)

    smi = outdir / f"shard_{shard_id:05d}.smi.gz"
    tmp = smi.with_suffix(smi.suffix + ".partial")
    with gzip.open(tmp, "wt") as f:
        for c in chunks:
            for i, s, k, nm in zip(c["idx"], c["smiles"], c["keys"], c["names"]):
                f.write(f"{i}\t{s}\t{k}\t{nm}\n")
    os.replace(tmp, smi)

    return {"shard": shard_id, "rows": int(len(idx)),
            "first_index": int(idx[0]) if len(idx) else -1,
            "last_index": int(idx[-1]) if len(idx) else -1,
            "bytes": npz.stat().st_size + smi.stat().st_size}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch-size", type=int, default=500,
                    help="records per task sent to a worker")
    ap.add_argument("--shard-size", type=int, default=100000,
                    help="molecules per output shard")
    ap.add_argument("--limit", type=int, default=None,
                    help="stop after this many records; for trial runs")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--time-budget", type=float, default=None, metavar="HOURS",
                    help="stop cleanly and checkpoint after this many hours")
    ap.add_argument("--resume", action="store_true", default=True,
                    help="continue from the checkpoint (default)")
    ap.add_argument("--restart", action="store_true",
                    help="ignore the checkpoint and start from the beginning")
    args = ap.parse_args()

    C.ensure_dirs()
    C.open_logfile("05_screen_collection")
    C.banner("05_screen_collection.py", args)

    path = C.require_collection()
    total_bytes = path.stat().st_size
    workers = args.workers or C.n_workers()
    outdir = C.RESULTS / OUTDIR_NAME
    outdir.mkdir(parents=True, exist_ok=True)

    ck = C.Checkpoint.load(outdir / "checkpoint.json")
    if args.restart:
        C.log("--restart: discarding checkpoint and existing shards")
        for f in outdir.glob("shard_*"):
            f.unlink()
        ck = C.Checkpoint(path=outdir / "checkpoint.json")

    start_record = ck.position
    shard_id = int(ck.payload.get("next_shard", 0))
    stats = ck.payload.get("stats", {
        "records_in": 0, "molecules_out": 0, "unparsed": 0,
        "failed_standardisation": 0, "ro5_pass": 0, "veber_pass": 0,
        "flagged_any": 0,
    })
    cat_names = C.ALERT_CATALOGS
    per_cat = ck.payload.get("per_catalog", {k: 0 for k in cat_names})
    shards = ck.payload.get("shards", [])

    if start_record:
        C.log(f"resuming from record {start_record:,} "
              f"({stats['molecules_out']:,} molecules already written across "
              f"{len(shards)} shards)")

    budget = C.TimeBudget(args.time_budget)
    prog = C.Progress("screen", total=total_bytes, unit="B")
    pending: list = []
    pending_rows = 0
    t0 = time.time()
    stopped_early = False

    def flush(force: bool = False):
        nonlocal pending, pending_rows, shard_id
        if not pending:
            return
        if not force and pending_rows < args.shard_size:
            return
        info = write_shard(outdir, shard_id, pending)
        shards.append(info)
        prog.note(f"shard {shard_id:05d}: {info['rows']:,} molecules, "
                  f"{C.fmt_bytes(info['bytes'])}")
        shard_id += 1
        pending = []
        pending_rows = 0

    def save_checkpoint(record_index: int):
        ck.position = record_index
        ck.payload = {"next_shard": shard_id, "stats": stats,
                      "per_catalog": per_cat, "shards": shards,
                      "catalog_names": cat_names}
        ck.save()

    ctx_workers = max(1, workers)
    with ProcessPoolExecutor(max_workers=ctx_workers,
                             initializer=_init_worker) as pool:
        futures = {}
        stream = iter_raw_records(path, start_record, args.batch_size,
                                  args.limit)
        last_index = start_record

        def submit_next():
            try:
                batch_start, blocks, consumed = next(stream)
            except StopIteration:
                return None
            fut = pool.submit(_process_batch, (batch_start, blocks))
            futures[fut] = (batch_start + len(blocks), consumed)
            return fut

        # Keep roughly two tasks in flight per worker: enough to hide latency,
        # small enough that the parent never holds many batches of text.
        for _ in range(ctx_workers * 2):
            if submit_next() is None:
                break

        while futures:
            done = next(f for f in list(futures) if f.done()) \
                if any(f.done() for f in futures) else None
            if done is None:
                time.sleep(0.02)
                continue
            end_index, consumed = futures.pop(done)
            try:
                res = done.result()
            except Exception as e:
                C.die(f"worker failed on records ending at {end_index}: {e}")

            stats["records_in"] += res["n_in"]
            stats["unparsed"] += res["n_unparsed"]
            stats["failed_standardisation"] += res["n_nostd"]
            n_out = len(res["idx"])
            stats["molecules_out"] += n_out
            if n_out:
                stats["ro5_pass"] += int(res["rules"][:, 0].sum())
                stats["veber_pass"] += int(res["rules"][:, 1].sum())
                stats["flagged_any"] += int((res["flags"].sum(axis=1) > 0).sum())
                col_sums = res["flags"].sum(axis=0)
                for j, cat in enumerate(cat_names):
                    per_cat[cat] += int(col_sums[j])
                pending.append(res)
                pending_rows += n_out

            last_index = max(last_index, end_index)
            prog.set(consumed,
                     extra=f"{stats['molecules_out']:,} kept | "
                           f"{stats['flagged_any'] / max(stats['molecules_out'], 1):.1%} flagged")

            flush()
            if pending_rows == 0:
                save_checkpoint(last_index)

            if budget.expired:
                stopped_early = True
                break
            if submit_next() is None and not futures:
                break

        if stopped_early:
            prog.note("time budget reached; draining in-flight work")
            for fut in list(futures):
                try:
                    res = fut.result()
                except Exception:
                    continue
                if len(res["idx"]):
                    pending.append(res)
                    pending_rows += len(res["idx"])
            futures.clear()

    flush(force=True)
    save_checkpoint(last_index)
    prog.done()

    elapsed = time.time() - t0
    summary = {
        "collection_sdf": str(path),
        "sdf_bytes": total_bytes,
        "workers": ctx_workers,
        "records_processed_this_run": stats["records_in"],
        "stats": stats,
        "per_catalog": per_cat,
        "catalog_names": cat_names,
        "shards": len(shards),
        "shard_rows_total": sum(s["rows"] for s in shards),
        "output_bytes": sum(s["bytes"] for s in shards),
        "seconds_this_run": round(elapsed, 1),
        "molecules_per_second": round(stats["molecules_out"] / max(elapsed, 1e-9), 1),
        "complete": not stopped_early and args.limit is None,
        "last_record_index": last_index,
    }
    C.write_json(C.RESULTS / "05_screen_summary.json", summary)

    # -- report -----------------------------------------------------------
    n = max(stats["molecules_out"], 1)
    print("\n" + "=" * 88)
    print(f"COLLECTION PASS {'(COMPLETE)' if summary['complete'] else '(PARTIAL)'}")
    print("-" * 88)
    print(f"  records read              {stats['records_in']:>12,}")
    print(f"  unparseable               {stats['unparsed']:>12,}")
    print(f"  failed standardisation    {stats['failed_standardisation']:>12,}")
    print(f"  molecules written         {stats['molecules_out']:>12,}")
    print(f"  passing Ro5               {stats['ro5_pass']:>12,}  "
          f"{stats['ro5_pass'] / n:6.2%}")
    print(f"  passing Veber             {stats['veber_pass']:>12,}  "
          f"{stats['veber_pass'] / n:6.2%}")
    print(f"  flagged by any catalog    {stats['flagged_any']:>12,}  "
          f"{stats['flagged_any'] / n:6.2%}")
    print("-" * 88)
    print("  per catalog (a molecule can trip several):")
    for cat in sorted(per_cat, key=lambda c: -per_cat[c]):
        print(f"    {cat:24s} {per_cat[cat]:>12,}  {per_cat[cat] / n:6.2%}")
    print("-" * 88)
    print(f"  shards {len(shards)}, {C.fmt_bytes(summary['output_bytes'])} on disk")
    print(f"  {summary['molecules_per_second']:,.0f} molecules/s on "
          f"{ctx_workers} workers, {C.fmt_hms(elapsed)} this run")
    if not summary["complete"]:
        print(f"\n  stopped at record {last_index:,}. Rerun the same command "
              f"to continue.")
    print("=" * 88)

    C.log("05_screen_collection.py finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
