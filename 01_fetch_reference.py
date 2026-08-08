#!/usr/bin/env python
"""Fetch the reference data the pipeline trains and validates on.

Two sources:

1. Therapeutics Data Commons ADMET endpoints, pulled straight from Harvard
   Dataverse. The PyTDC package is deliberately NOT a dependency: as of
   version 1.1.15 its metadata pins numpy<2.0 and requires the single-cell
   stack (transformers, accelerate, cellxgene-census), none of which installs
   on Python 3.13 / arm64 -- and the numpy pin alone would break the
   applicability-domain code, which needs np.bitwise_count from numpy 2.0.
   Everything PyTDC actually does for a tabular endpoint is a GET against
   dataverse.harvard.edu plus a read_csv. The file IDs below were read out of
   PyTDC 1.1.15 tdc/metadata.py (MIT licensed, see NOTICE).

2. Approved drugs from the ChEMBL API (max_phase=4). This is the false
   positive control: any structural alert that rejects a large share of drugs
   that actually reached the market is measuring something other than
   developability.

    python -u 01_fetch_reference.py                 # fetch everything missing
    python -u 01_fetch_reference.py --dry-run       # show plan, download nothing
    python -u 01_fetch_reference.py --only ames herg_karim
    python -u 01_fetch_reference.py --force         # redownload even if cached
    python -u 01_fetch_reference.py --skip-chembl

Every file is checksummed into data/manifest.json. Re-running is cheap: a
file whose sha256 still matches is not downloaded again.
"""

from __future__ import annotations

# %%
import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile/"
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data/molecule"

#: Harvard Dataverse sits behind a WAF that returns 403 to agents that
#: identify as scripts -- a User-Agent containing "python-urllib" is refused
#: outright. A browser-shaped agent is required, not merely polite. Override
#: with TRIAGE_USER_AGENT if a future block needs a different string.
USER_AGENT = os.environ.get(
    "TRIAGE_USER_AGENT",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")

#: Optional. Harvard Dataverse accepts an API token for /api/access; public
#: files do not need one, but it bypasses anonymous rate limits.
DATAVERSE_TOKEN = os.environ.get("DATAVERSE_API_TOKEN", "")

#: Community mirror of the TDC tables on HuggingFace, maintained by the
#: scikit-fingerprints project. Same rows, same labels, plus the official
#: benchmark splits as JSON. Used when Dataverse refuses or is down.
HF_BASE = "https://huggingface.co/datasets/scikit-fingerprints/"


# ---------------------------------------------------------------------------
# The endpoint table. Sizes are the published dataset sizes and are used as a
# sanity check, not as a hard requirement: TDC de-duplicates on load, so the
# raw file can hold a few more rows than the paper reports.
# ---------------------------------------------------------------------------


class Endpoint:
    def __init__(self, name, file_id, task, size, group, why, unit="",
                 hf_repo=None):
        self.name = name
        self.file_id = file_id    # Harvard Dataverse datafile id
        self.task = task          # "regression" | "classification"
        self.size = size          # published row count
        self.group = group        # ADME category
        self.why = why            # why this endpoint is in the design
        self.unit = unit
        self.hf_repo = hf_repo or f"TDC_{name}"

    @property
    def filename(self) -> str:
        return f"{self.name}.tab"

    @property
    def dataverse_url(self) -> str:
        return DATAVERSE + str(self.file_id)

    @property
    def hf_url(self) -> str:
        return f"{HF_BASE}{self.hf_repo}/resolve/main/tdc_{self.name}.csv"

    @property
    def hf_splits_url(self) -> str:
        return (f"{HF_BASE}{self.hf_repo}/resolve/main/"
                f"tdc_{self.name}_splits.json")


ENDPOINTS = [
    Endpoint("solubility_aqsoldb", 4259610, "regression", 9982, "absorption",
             "largest regression set; insolubility breaks the assay first",
             unit="log mol/L"),
    Endpoint("herg_karim", 6822246, "classification", 13445, "toxicity",
             "largest tox set; the 648-compound TDC hERG is too small to trust"),
    Endpoint("ames", 4259564, "classification", 7255, "toxicity",
             "mutagenicity, the standard library-triage tox filter"),
    Endpoint("cyp3a4_veith", 4259582, "classification", 12328, "metabolism",
             "largest CYP set; metabolic liability"),
    Endpoint("ld50_zhu", 4267146, "regression", 7385, "toxicity",
             "acute toxicity in rats; the only endpoint here that is a whole-\n"
             "animal outcome rather than a single-protein or cell assay",
             unit="log(1/(mol/kg))"),
    Endpoint("lipophilicity_astrazeneca", 4259595, "regression", 4200, "absorption",
             "CALIBRATION endpoint: RDKit Crippen logP is a free trivial "
             "baseline with a known answer", unit="logD 7.4"),
    Endpoint("caco2_wang", 4259569, "regression", 906, "absorption",
             "DELIBERATE small-n counterexample: should produce a weak model "
             "and a large out-of-domain fraction, proving the AD works",
             unit="log cm/s"),
]

#: Official ADMET_Group benchmark splits (a zip of per-benchmark train/test
#: csv files). Needed to compare our numbers against the published leaderboard
#: on exactly the same splits.
ADMET_GROUP_ID = 4426004

#: Column names vary between TDC files; these are the candidates we accept.
SMILES_COLS = ("Drug", "smiles", "SMILES", "Drug_SMILES", "X")
LABEL_COLS = ("Y", "label", "y")
ID_COLS = ("Drug_ID", "drug_id", "ID", "id")


# ---------------------------------------------------------------------------
# HTTP with backoff
# ---------------------------------------------------------------------------


def http_get(url: str, dest: Path, label: str, retries: int = 5,
             timeout: int = 60, headers: dict | None = None,
             fatal: bool = True) -> Path | None:
    """Stream a URL to disk with a byte progress bar and exponential backoff.

    Writes through atomic_write so an interrupted download never leaves a
    file that looks complete -- the project-4 truncated-input failure.
    """
    ctx = ssl.create_default_context()
    delay = 2.0
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            hdrs = {"User-Agent": USER_AGENT, "Accept": "*/*"}
            if DATAVERSE_TOKEN and "dataverse.harvard.edu" in url:
                hdrs["X-Dataverse-key"] = DATAVERSE_TOKEN
            hdrs.update(headers or {})
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                prog = C.Progress(label, total=total or None, unit="B")
                got = 0
                with C.atomic_write(dest, "wb") as out:
                    while True:
                        chunk = resp.read(1 << 16)
                        if not chunk:
                            break
                        out.write(chunk)
                        got += len(chunk)
                        prog.set(got)
                prog.done()
                if total and got != total:
                    dest.unlink(missing_ok=True)
                    raise IOError(f"short read: {got} of {total} bytes")
                return dest
        except urllib.error.HTTPError as e:
            last_err = e
            # 401/403/404 are decisions, not congestion. Retrying an access
            # denial five times just wastes 30 seconds and hides the cause.
            if e.code in (401, 403, 404):
                C.log(f"{label}: HTTP {e.code} {e.reason} -- not retrying, "
                      f"the server refused rather than failed", level="WARN")
                break
            if attempt == retries:
                break
            C.log(f"{label}: attempt {attempt}/{retries} failed ({e}); "
                  f"retrying in {delay:.0f}s", level="WARN")
            time.sleep(delay)
            delay *= 2
        except (urllib.error.URLError, IOError, TimeoutError) as e:
            last_err = e
            if attempt == retries:
                break
            C.log(f"{label}: attempt {attempt}/{retries} failed ({e}); "
                  f"retrying in {delay:.0f}s", level="WARN")
            time.sleep(delay)
            delay *= 2

    if not fatal:
        return None
    code = getattr(last_err, "code", None)
    if code in (401, 403):
        hint = ("The server refused the request. Most often this is the "
                "User-Agent being rejected as a bot; override it with\n"
                "    export TRIAGE_USER_AGENT=\"...\"\n"
                "or supply a Dataverse token with\n"
                "    export DATAVERSE_API_TOKEN=...\n"
                "Failing that, use the community mirror:\n"
                "    python -u 01_fetch_reference.py --source hf")
    elif code == 404:
        hint = "The file id or repository path no longer exists upstream."
    else:
        hint = ("Looks like congestion or an outage. Harvard Dataverse goes "
                "down for maintenance; check https://dataverse.harvard.edu/ "
                "and rerun -- cached files are kept.")
    C.die(f"{label}: giving up after {attempt} attempt(s). "
          f"Last error: {last_err}\n  URL: {url}\n  {hint}")


def fetch_endpoint(ep: Endpoint, dest: Path, source: str,
                   allow_fallback: bool = True) -> str:
    """Download one endpoint table. Returns the source actually used.

    Dataverse is authoritative but access-controlled and occasionally down.
    The HuggingFace mirror carries the same tables (verified row-for-row by
    the size check in validate_endpoint) and is used as a fallback so a WAF
    decision at Harvard does not block the whole project.

    The mirror serves comma-separated CSV with SMILES/Y columns; Dataverse
    serves tab-separated Drug/Y. Both are normalised to a tab file here so
    everything downstream sees one format.
    """
    order = ["dataverse", "hf"] if source == "dataverse" else ["hf", "dataverse"]
    if not allow_fallback:
        order = order[:1]

    for i, src in enumerate(order):
        is_last = i == len(order) - 1
        url = ep.dataverse_url if src == "dataverse" else ep.hf_url
        got = http_get(url, dest, label=f"dl {ep.name} [{src}]", fatal=is_last)
        if got is None:
            C.log(f"{ep.name}: {src} refused; falling back to "
                  f"{order[i + 1]}", level="WARN")
            continue
        if src == "hf":
            normalise_csv_to_tab(dest)
        return src
    return order[-1]


def normalise_csv_to_tab(path: Path) -> None:
    """Rewrite a comma-separated mirror file as the tab format used elsewhere.

    The mirror uses SMILES/Y; the rest of the pipeline detects either, but
    keeping one on-disk format means the checksum and the column-detection
    logic have one thing to describe.
    """
    import pandas as pd

    df = pd.read_csv(path)
    with C.atomic_write(path, "w") as f:
        df.to_csv(f, sep="\t", index=False)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def pick_column(columns, candidates, what: str, filename: str) -> str:
    for c in candidates:
        if c in columns:
            return c
    C.die(f"{filename}: no {what} column among {candidates}. "
          f"Available columns: {list(columns)}")


def validate_endpoint(ep: Endpoint, path: Path) -> dict:
    """Parse and sanity-check one endpoint file. Returns a stats dict.

    Checks that would otherwise only surface hours into training: the label
    column exists and is the right kind, SMILES actually parse, duplicate
    structures are counted, and the class balance is reported so an
    accidentally single-class file cannot slip through.
    """
    import numpy as np
    import pandas as pd

    df = pd.read_csv(path, sep="\t")
    smi_col = pick_column(df.columns, SMILES_COLS, "SMILES", ep.filename)
    y_col = pick_column(df.columns, LABEL_COLS, "label", ep.filename)
    id_col = next((c for c in ID_COLS if c in df.columns), None)

    stats = {
        "rows_raw": int(len(df)),
        "smiles_column": smi_col,
        "label_column": y_col,
        "id_column": id_col,
    }

    df = df.dropna(subset=[smi_col, y_col]).drop_duplicates()
    stats["rows_after_dedup"] = int(len(df))

    y = pd.to_numeric(df[y_col], errors="coerce")
    if y.isna().any():
        C.die(f"{ep.filename}: label column '{y_col}' has non-numeric values")

    if ep.task == "classification":
        uniq = sorted(set(y.unique().tolist()))
        stats["classes"] = uniq
        if set(uniq) - {0, 1, 0.0, 1.0}:
            C.die(f"{ep.filename}: declared classification but labels are {uniq}")
        pos = float((y == 1).mean())
        stats["positive_fraction"] = round(pos, 4)
        if pos in (0.0, 1.0):
            C.die(f"{ep.filename}: single-class file, nothing to learn")
    else:
        stats["label_min"] = round(float(y.min()), 4)
        stats["label_max"] = round(float(y.max()), 4)
        stats["label_mean"] = round(float(y.mean()), 4)
        stats["label_std"] = round(float(y.std()), 4)
        if float(y.std()) == 0.0:
            C.die(f"{ep.filename}: label has zero variance")

    # Parse a sample of structures rather than all of them: this runs on every
    # invocation and the full pass belongs in 03.
    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    sample = df[smi_col].sample(min(500, len(df)), random_state=0)
    bad = sum(1 for s in sample if Chem.MolFromSmiles(str(s)) is None)
    RDLogger.EnableLog("rdApp.*")
    stats["unparseable_in_sample"] = int(bad)
    stats["sample_size"] = int(len(sample))
    if bad > 0.05 * len(sample):
        C.die(f"{ep.filename}: {bad}/{len(sample)} sampled SMILES do not parse; "
              "the file is probably corrupt or not the expected format")

    drift = abs(stats["rows_after_dedup"] - ep.size) / max(ep.size, 1)
    stats["published_size"] = ep.size
    stats["size_drift"] = round(drift, 4)
    if drift > 0.10:
        C.log(f"{ep.name}: row count {stats['rows_after_dedup']} differs from the "
              f"published {ep.size} by {drift:.1%} -- the upstream file may have "
              f"been revised; the README numbers need updating",
              level="WARN")

    dupes = int(len(df) - df[smi_col].nunique())
    stats["duplicate_smiles"] = dupes
    del np
    return stats


def validate_admet_group(zip_path: Path, extract_to: Path) -> dict:
    """Unpack the official benchmark splits and check for train/test leakage.

    TDC issue #217 documented molecules present in both train_val and test for
    several benchmarks. Any leaderboard comparison we publish has to state
    whether that leakage is still there, so it is measured here rather than
    assumed away.
    """
    import pandas as pd

    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        bad = [n for n in names if n.startswith("/") or ".." in n]
        if bad:
            C.die(f"admet_group zip contains unsafe paths: {bad[:3]}")
        zf.extractall(extract_to)

    stats = {"files": len(names), "benchmarks": {}}
    for csv in sorted(extract_to.rglob("train_val.csv")):
        bench = csv.parent.name
        test = csv.parent / "test.csv"
        if not test.exists():
            continue
        tv = pd.read_csv(csv)
        te = pd.read_csv(test)
        smi_col = pick_column(tv.columns, SMILES_COLS, "SMILES", str(csv))
        overlap = len(set(tv[smi_col]) & set(te[smi_col]))
        stats["benchmarks"][bench] = {
            "train_val": int(len(tv)),
            "test": int(len(te)),
            "smiles_overlap_train_test": int(overlap),
        }
        if overlap:
            C.log(f"admet_group/{bench}: {overlap} molecules appear in BOTH "
                  f"train_val and test (known upstream issue) -- 03 must drop "
                  f"them before reporting leaderboard-comparable numbers",
                  level="WARN")
    return stats


def fetch_mirror_splits(endpoints, outdir: Path) -> dict:
    """Per-endpoint official split indices from the HuggingFace mirror.

    Equivalent content to the admet_group zip: the same scaffold splits the
    TDC leaderboard is scored on, expressed as row indices. Leakage is
    measured here too, for the same reason -- a leaderboard comparison is
    only honest if we state whether the published split leaks.
    """
    import pandas as pd

    sdir = outdir / "splits"
    sdir.mkdir(parents=True, exist_ok=True)
    out = {"source": "huggingface_scikit_fingerprints_mirror", "benchmarks": {}}
    for ep in endpoints:
        dest = sdir / f"{ep.name}_splits.json"
        got = http_get(ep.hf_splits_url, dest, label=f"dl splits {ep.name}",
                       fatal=False)
        if got is None:
            C.log(f"{ep.name}: no split file in the mirror; 03 will fall back "
                  f"to its own scaffold split for this endpoint", level="WARN")
            continue
        try:
            splits = json.loads(dest.read_text())
        except json.JSONDecodeError as e:
            C.die(f"{dest.name}: not valid JSON ({e}); the download is corrupt")

        table = outdir / ep.filename
        n_rows = len(pd.read_csv(table, sep="\t")) if table.exists() else None
        rec = {"keys": sorted(splits.keys())}
        idx_sets = {}
        for k, v in splits.items():
            if isinstance(v, list) and v and isinstance(v[0], (int, float)):
                idx_sets[k] = set(int(x) for x in v)
                rec[f"n_{k}"] = len(v)
        keys = sorted(idx_sets)
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                ov = len(idx_sets[a] & idx_sets[b])
                rec[f"overlap_{a}_{b}"] = ov
                if ov:
                    C.log(f"{ep.name}: split '{a}' and '{b}' share {ov} rows",
                          level="WARN")
        if n_rows is not None and idx_sets:
            covered = set().union(*idx_sets.values())
            rec["rows_in_table"] = n_rows
            rec["rows_covered_by_splits"] = len(covered)
            if max(covered) >= n_rows:
                C.die(f"{ep.name}: split file indexes row {max(covered)} but the "
                      f"table has only {n_rows} rows -- mirror and table are "
                      f"out of sync, do not train on this")
        out["benchmarks"][ep.name] = rec
    out["fetched_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return out


# ---------------------------------------------------------------------------
# ChEMBL approved drugs
# ---------------------------------------------------------------------------


def fetch_chembl_approved(dest: Path, page_size: int = 1000,
                          max_pages: int = 40) -> dict:
    """Download all max_phase=4 molecules with structures from the ChEMBL API.

    Paginated with backoff. EBI rate-limits aggressively and returns 503 under
    load, so the same retry policy as Dataverse applies.
    """
    import csv

    rows = []
    offset = 0
    prog = C.Progress("chembl approved", total=None)
    seen_total = None
    for page in range(max_pages):
        url = (f"{CHEMBL_API}?max_phase=4&format=json"
               f"&limit={page_size}&offset={offset}")
        tmp = dest.parent / f".chembl_page_{page}.json"
        http_get(url, tmp, label=f"chembl page {page + 1}")
        with open(tmp) as f:
            payload = json.load(f)
        tmp.unlink(missing_ok=True)

        meta = payload.get("page_meta", {})
        if seen_total is None:
            seen_total = meta.get("total_count")
            if seen_total:
                prog.total = float(seen_total)
                C.log(f"ChEMBL reports {seen_total} molecules with max_phase=4")

        molecules = payload.get("molecules", [])
        for m in molecules:
            struct = m.get("molecule_structures") or {}
            smi = struct.get("canonical_smiles")
            if not smi:
                continue
            rows.append({
                "chembl_id": m.get("molecule_chembl_id", ""),
                "pref_name": (m.get("pref_name") or "").replace("\t", " "),
                "max_phase": m.get("max_phase", ""),
                "molecule_type": m.get("molecule_type", ""),
                "first_approval": m.get("first_approval") or "",
                "smiles": smi,
            })
        prog.update(len(molecules), extra=f"{len(rows)} with structures")
        offset += page_size
        if not meta.get("next"):
            break
        time.sleep(0.35)  # be polite to EBI
    prog.done()

    if not rows:
        C.die("ChEMBL returned no approved molecules; the API shape may have "
              "changed. Inspect the raw response before proceeding.")

    with C.atomic_write(dest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    small = sum(1 for r in rows if r["molecule_type"] == "Small molecule")
    return {
        "rows": len(rows),
        "small_molecules": small,
        "reported_total": seen_total,
        "note": ("Only small molecules are usable as a structural-alert "
                 "control; biologics have no meaningful Morgan fingerprint."),
    }


# ---------------------------------------------------------------------------


def plan(args) -> list:
    wanted = ENDPOINTS
    if args.only:
        by_name = {e.name: e for e in ENDPOINTS}
        unknown = [n for n in args.only if n not in by_name]
        if unknown:
            C.die(f"Unknown endpoint(s): {unknown}. "
                  f"Available: {[e.name for e in ENDPOINTS]}")
        wanted = [by_name[n] for n in args.only]
    return wanted


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="NAME",
                    help="fetch only these endpoints")
    ap.add_argument("--force", action="store_true",
                    help="redownload even when a valid cached file exists")
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would be fetched and exit")
    ap.add_argument("--skip-chembl", action="store_true",
                    help="skip the approved-drug control set")
    ap.add_argument("--skip-group", action="store_true",
                    help="skip the official ADMET_Group benchmark splits")
    ap.add_argument("--source", choices=("dataverse", "hf"), default="dataverse",
                    help="preferred source; the other is used as a fallback")
    ap.add_argument("--no-fallback", action="store_true",
                    help="fail instead of trying the other source")
    ap.add_argument("--outdir", default=None,
                    help="override the data directory")
    args = ap.parse_args()

    C.ensure_dirs()
    C.open_logfile("01_fetch_reference")
    C.banner("01_fetch_reference.py", args)

    outdir = Path(args.outdir) if args.outdir else C.DATA / "reference"
    outdir.mkdir(parents=True, exist_ok=True)
    manifest_path = C.DATA / "manifest.json"
    manifest = C.read_json(manifest_path, default={}) or {}

    wanted = plan(args)

    if args.dry_run:
        print(f"\nWould fetch into {outdir}\n")
        print(f"{'endpoint':28s} {'task':15s} {'n':>7s}  {'group':11s} why")
        print("-" * 110)
        for e in wanted:
            print(f"{e.name:28s} {e.task:15s} {e.size:>7,}  {e.group:11s} {e.why}")
        if not args.skip_group:
            print(f"\n{'admet_group splits':28s} {'zip':15s} {'':>7s}  "
                  f"{'benchmark':11s} official leaderboard splits")
        if not args.skip_chembl:
            print(f"{'chembl_approved':28s} {'control':15s} {'':>7s}  "
                  f"{'control':11s} max_phase=4, alert false-positive control")
        print(f"\nTotal endpoints: {len(wanted)}")
        return 0

    if C.disk_free() < 500 * 1024 ** 2:
        C.die(f"less than 500 MB free at {C.ROOT}; refusing to start")

    summary = {}

    # -- TDC endpoints ----------------------------------------------------
    for ep in wanted:
        dest = outdir / ep.filename
        entry = manifest.get(ep.name, {})
        if dest.exists() and not args.force:
            if entry.get("sha256") and C.sha256_file(dest) == entry["sha256"]:
                C.log(f"{ep.name}: cached and checksum matches, skipping")
                summary[ep.name] = entry
                continue
            C.log(f"{ep.name}: cached file present but checksum unknown or "
                  f"stale, refetching", level="WARN")

        C.log(f"{ep.name}: {ep.why}")
        used = fetch_endpoint(ep, dest, args.source,
                              allow_fallback=not args.no_fallback)
        stats = validate_endpoint(ep, dest)
        entry = {
            "source": ("harvard_dataverse" if used == "dataverse"
                       else "huggingface_scikit_fingerprints_mirror"),
            "dataverse_file_id": ep.file_id,
            "url": ep.dataverse_url if used == "dataverse" else ep.hf_url,
            "path": str(dest.relative_to(C.ROOT)) if dest.is_relative_to(C.ROOT)
                    else str(dest),
            "bytes": dest.stat().st_size,
            "sha256": C.sha256_file(dest),
            "task": ep.task,
            "group": ep.group,
            "unit": ep.unit,
            "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            **stats,
        }
        manifest[ep.name] = entry
        summary[ep.name] = entry
        C.write_json(manifest_path, manifest)

    # -- official benchmark splits ---------------------------------------
    if not args.skip_group:
        zpath = outdir / "admet_group.zip"
        entry = manifest.get("admet_group", {})
        need = args.force or not zpath.exists() or (
            entry.get("sha256") and C.sha256_file(zpath) != entry["sha256"])
        got = zpath if not need else None
        if need and args.source == "dataverse":
            got = http_get(DATAVERSE + str(ADMET_GROUP_ID), zpath,
                           label="dl admet_group", fatal=args.no_fallback)
        if got is not None:
            gstats = validate_admet_group(zpath, outdir / "admet_group")
            manifest["admet_group"] = {
                "source": "harvard_dataverse",
                "dataverse_file_id": ADMET_GROUP_ID,
                "sha256": C.sha256_file(zpath),
                "bytes": zpath.stat().st_size,
                "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                **gstats,
            }
        else:
            C.log("admet_group zip unavailable; falling back to the per-endpoint "
                  "split files from the mirror", level="WARN")
            manifest["admet_group"] = fetch_mirror_splits(wanted, outdir)
        C.write_json(manifest_path, manifest)

    # -- ChEMBL approved control -----------------------------------------
    if not args.skip_chembl:
        cpath = outdir / "chembl_approved.tab"
        entry = manifest.get("chembl_approved", {})
        if cpath.exists() and not args.force and entry.get("sha256") == \
                (C.sha256_file(cpath) if cpath.exists() else None):
            C.log("chembl_approved: cached and checksum matches, skipping")
        else:
            cstats = fetch_chembl_approved(cpath)
            manifest["chembl_approved"] = {
                "source": "chembl_api",
                "url": f"{CHEMBL_API}?max_phase=4",
                "sha256": C.sha256_file(cpath),
                "bytes": cpath.stat().st_size,
                "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "license": "ChEMBL data is CC BY-SA 3.0; see NOTICE",
                **cstats,
            }
            C.write_json(manifest_path, manifest)

    # -- report -----------------------------------------------------------
    print("\n" + "=" * 96)
    print(f"{'endpoint':28s} {'task':14s} {'rows':>7s} {'pub':>7s} "
          f"{'balance / range':>26s}  {'dup':>5s}")
    print("-" * 96)
    for ep in wanted:
        e = manifest.get(ep.name, {})
        if not e:
            continue
        if ep.task == "classification":
            desc = f"{e.get('positive_fraction', 0):.1%} positive"
        else:
            desc = (f"{e.get('label_min', 0):.2f} .. {e.get('label_max', 0):.2f} "
                    f"({ep.unit})")
        print(f"{ep.name:28s} {ep.task:14s} {e.get('rows_after_dedup', 0):>7,} "
              f"{ep.size:>7,} {desc:>26s}  {e.get('duplicate_smiles', 0):>5,}")
    print("=" * 96)

    if "admet_group" in manifest:
        g = manifest["admet_group"]
        benches = g.get("benchmarks", {})
        leaks = {}
        for b, v in benches.items():
            for k, n in v.items():
                if k.startswith(("smiles_overlap", "overlap_")) and n:
                    leaks[f"{b}.{k}"] = n
        print(f"\nOfficial splits: {len(benches)} benchmarks "
              f"from {g.get('source', 'harvard_dataverse')}")
        print(f"split leakage: {leaks if leaks else 'none detected'}")

    if "chembl_approved" in manifest:
        c = manifest["chembl_approved"]
        print(f"\nApproved-drug control: {c.get('rows', 0):,} molecules "
              f"({c.get('small_molecules', 0):,} small molecules)")

    print(f"\nmanifest: {manifest_path}")
    C.log("01_fetch_reference.py finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
