"""Shared helpers for the library-triage pipeline.

Everything that more than one numbered script needs lives here: path
resolution, progress reporting, streaming SDF input, descriptor and alert
calculation, packed-bit fingerprints, applicability-domain distances,
scaffold splitting and crash-safe checkpointing.

No absolute paths. Every location is derived from the repository root and
can be overridden with an environment variable (see PATHS below).
"""

from __future__ import annotations

import contextlib
import gzip
import json
import os
import pickle
import resource
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT = Path(os.environ.get("TRIAGE_ROOT", Path(__file__).resolve().parent)).resolve()
DATA = Path(os.environ.get("TRIAGE_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("TRIAGE_RESULTS", ROOT / "results"))
LOGS = Path(os.environ.get("TRIAGE_LOGS", ROOT / "logs"))
MODELS = Path(os.environ.get("TRIAGE_MODELS", RESULTS / "models"))

# The Enamine Screening Collection SDF from project 1. No default: the file is
# 13 GB and lives wherever the user put it. Scripts that need it fail loudly.
COLLECTION_SDF = os.environ.get("TRIAGE_COLLECTION_SDF", "")


def ensure_dirs() -> None:
    for d in (DATA, RESULTS, LOGS, MODELS):
        d.mkdir(parents=True, exist_ok=True)


def require_collection() -> Path:
    """Return the collection SDF path or fail with an actionable message."""
    if not COLLECTION_SDF:
        die(
            "TRIAGE_COLLECTION_SDF is not set.\n"
            "  Point it at your screening collection SDF, e.g.\n"
            '  export TRIAGE_COLLECTION_SDF="/path/to/screening_collection.sdf"'
        )
    p = Path(COLLECTION_SDF).expanduser()
    if not p.exists():
        die(f"Collection SDF not found: {p}")
    return p


def die(msg: str, code: int = 2) -> "None":
    log(f"FATAL: {msg}", level="ERROR")
    sys.exit(code)


# ---------------------------------------------------------------------------
# Logging and progress
#
# Both go to stderr so that `python -u script.py | tee log.txt` still shows
# progress even when stdout is redirected. Never use bare print() for status.
# ---------------------------------------------------------------------------

_T0 = time.time()
_LOGFILE = None


def open_logfile(name: str) -> Path:
    """Tee log lines into logs/<name>.log as well as stderr."""
    global _LOGFILE
    ensure_dirs()
    path = LOGS / f"{name}.log"
    _LOGFILE = open(path, "a", buffering=1)
    _LOGFILE.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(sys.argv)}\n")
    return path


def log(msg: str, level: str = "INFO") -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {level:5s} {msg}"
    print(line, file=sys.stderr, flush=True)
    if _LOGFILE is not None:
        _LOGFILE.write(line + "\n")


def rss_bytes() -> int:
    """Resident set size of this process, in bytes, on both macOS and Linux."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS reports bytes.
    return ru if sys.platform == "darwin" else ru * 1024


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def fmt_hms(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def fmt_int(n: float) -> str:
    return f"{int(n):,}"


class Progress:
    """Live progress line on stderr, with rate, ETA and peak RSS.

    Two output modes, chosen automatically:

    * interactive terminal -> a single line rewritten with \\r, plus a full
      newline "heartbeat" every `heartbeat` seconds so that scrollback keeps
      a history of how the run went;
    * redirected / piped / nohup -> newline-terminated lines only, every
      `interval_quiet` seconds, so log files stay readable.

    `total` may be a molecule count or a byte count; pass unit="B" for bytes
    and the numbers are formatted accordingly.
    """

    def __init__(
        self,
        label: str,
        total: float | None = None,
        unit: str = "",
        interval: float = 2.0,
        interval_quiet: float = 60.0,
        heartbeat: float = 300.0,
        stream=None,
    ):
        self.label = label
        self.total = float(total) if total else None
        self.unit = unit
        self.stream = stream if stream is not None else sys.stderr
        self.tty = hasattr(self.stream, "isatty") and self.stream.isatty()
        self.interval = interval if self.tty else interval_quiet
        self.heartbeat = heartbeat
        self.n = 0.0
        self.t_start = time.time()
        self._last_draw = 0.0
        self._last_beat = self.t_start
        self._extra = ""
        self._closed = False

    # -- public ------------------------------------------------------------
    def update(self, n: float = 1, extra: str = "") -> None:
        self.n += n
        if extra:
            self._extra = extra
        now = time.time()
        if now - self._last_draw >= self.interval:
            self._draw(now)

    def set(self, n: float, extra: str = "") -> None:
        self.n = float(n)
        if extra:
            self._extra = extra
        now = time.time()
        if now - self._last_draw >= self.interval:
            self._draw(now)

    def note(self, msg: str) -> None:
        """Emit a message without losing the progress line."""
        if self.tty:
            self.stream.write("\r" + " " * self._width + "\r")
            self.stream.flush()
        log(msg)
        self._last_draw = 0.0

    def done(self, msg: str = "") -> None:
        if self._closed:
            return
        self._closed = True
        self._draw(time.time(), force=True, newline=True)
        elapsed = time.time() - self.t_start
        rate = self.n / elapsed if elapsed > 0 else 0.0
        amount = fmt_bytes(self.n) if self.unit == "B" else fmt_int(self.n)
        log(
            f"{self.label}: done {amount} in {fmt_hms(elapsed)} "
            f"({self._fmt_rate(rate)}), peak RSS {fmt_bytes(rss_bytes())}"
            + (f" -- {msg}" if msg else "")
        )

    # -- internals ---------------------------------------------------------
    def _fmt_rate(self, rate: float) -> str:
        if self.unit == "B":
            return f"{fmt_bytes(rate)}/s"
        if rate >= 1:
            return f"{fmt_int(rate)}/s"
        return f"{rate:.2f}/s"

    @property
    def _width(self) -> int:
        try:
            return max(80, min(shutil.get_terminal_size((120, 24)).columns - 1, 200))
        except Exception:
            return 120

    def _line(self, now: float) -> str:
        elapsed = now - self.t_start
        # A rate computed over the first fraction of a second is meaningless
        # and prints as an absurd number; suppress it until the run settles.
        rate = self.n / elapsed if elapsed > 0.5 else 0.0
        amount = fmt_bytes(self.n) if self.unit == "B" else fmt_int(self.n)
        parts = [f"[{self.label}]", amount]
        if self.total:
            pct = 100.0 * self.n / self.total
            total_s = fmt_bytes(self.total) if self.unit == "B" else fmt_int(self.total)
            parts[1] = f"{amount}/{total_s} {pct:5.1f}%"
            if rate > 0:
                parts.append(f"eta {fmt_hms((self.total - self.n) / rate)}")
        if rate > 0:
            parts.append(self._fmt_rate(rate))
        parts.append(f"elapsed {fmt_hms(elapsed)}")
        parts.append(f"rss {fmt_bytes(rss_bytes())}")
        if self._extra:
            parts.append(self._extra)
        return " | ".join(parts)

    def _draw(self, now: float, force: bool = False, newline: bool = False) -> None:
        line = self._line(now)
        self._last_draw = now
        beat = now - self._last_beat >= self.heartbeat
        w = self._width
        if self.tty and not newline and not beat:
            self.stream.write("\r" + line.ljust(w)[:w])
        else:
            if self.tty:
                self.stream.write("\r" + " " * w + "\r")
            self.stream.write(line + "\n")
            self._last_beat = now
        self.stream.flush()


# ---------------------------------------------------------------------------
# Atomic IO and checkpointing
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def atomic_write(path: os.PathLike | str, mode: str = "w", **kwargs):
    """Write to <path>.partial, then rename. A killed run leaves no half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    f = open(tmp, mode, **kwargs)
    try:
        yield f
        f.close()
        os.replace(tmp, path)
    except BaseException:
        f.close()
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise


def write_json(path, obj) -> None:
    with atomic_write(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)


def read_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    with open(p) as f:
        return json.load(f)


def save_pickle(path, obj) -> None:
    with atomic_write(path, "wb") as f:
        pickle.dump(obj, f, protocol=4)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


@dataclass
class Checkpoint:
    """Resume state for long streaming runs.

    `position` is whatever the caller uses to skip forward (record index for
    the SDF passes). `payload` carries running counters so a resumed run does
    not restart its statistics from zero.
    """

    path: Path
    position: int = 0
    payload: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path) -> "Checkpoint":
        path = Path(path)
        state = read_json(path)
        if not state:
            return cls(path=path)
        return cls(path=path, position=int(state.get("position", 0)),
                   payload=state.get("payload", {}))

    def save(self) -> None:
        write_json(self.path, {"position": self.position, "payload": self.payload,
                               "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")})

    def clear(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            Path(self.path).unlink()


class TimeBudget:
    """Stop a run cleanly after N hours so an overnight job never overruns."""

    def __init__(self, hours: float | None):
        self.limit = hours * 3600 if hours else None
        self.t0 = time.time()

    @property
    def expired(self) -> bool:
        return self.limit is not None and (time.time() - self.t0) >= self.limit

    @property
    def remaining(self) -> float:
        return float("inf") if self.limit is None else self.limit - (time.time() - self.t0)


# ---------------------------------------------------------------------------
# Streaming molecule input
# ---------------------------------------------------------------------------


class _CountingReader:
    """File wrapper that tracks bytes consumed, for byte-based progress."""

    def __init__(self, fh):
        self._fh = fh
        self.bytes_read = 0

    def read(self, size=-1):
        b = self._fh.read(size)
        self.bytes_read += len(b)
        return b

    def readline(self, *args):
        b = self._fh.readline(*args)
        self.bytes_read += len(b)
        return b

    def close(self):
        self._fh.close()


def iter_sdf(path, start: int = 0, limit: int | None = None,
             progress_label: str | None = "sdf", sanitize: bool = True):
    """Stream an SDF without loading it into memory.

    Yields (record_index, mol). `mol` is None for records RDKit could not
    parse; the caller decides whether that is fatal. Progress is reported by
    bytes of the file consumed, which is meaningful even when the record
    count is unknown.
    """
    from rdkit import Chem

    path = Path(path)
    total = path.stat().st_size
    opener = gzip.open if path.suffix == ".gz" else open
    raw = opener(path, "rb")
    reader = _CountingReader(raw)
    prog = None
    if progress_label:
        prog = Progress(progress_label, total=total, unit="B")
    supplier = Chem.ForwardSDMolSupplier(reader, sanitize=sanitize, removeHs=False)
    n_out = 0
    try:
        for idx, mol in enumerate(supplier):
            if prog is not None:
                prog.set(reader.bytes_read, extra=f"rec {fmt_int(idx + 1)}")
            if idx < start:
                continue
            yield idx, mol
            n_out += 1
            if limit is not None and n_out >= limit:
                break
    finally:
        if prog is not None:
            prog.done(f"{fmt_int(n_out)} records yielded")
        reader.close()


def iter_smiles_file(path, smiles_col: str = "smiles", id_col: str | None = None,
                     sep: str = ","):
    """Stream a delimited text file of SMILES, one row at a time.

    Fails with the list of available columns rather than a bare KeyError.
    """
    from rdkit import Chem

    path = Path(path)
    with open(path) as f:
        header = f.readline().rstrip("\n").split(sep)
        if smiles_col not in header:
            die(f"{path.name}: no column '{smiles_col}'. Available: {header}")
        si = header.index(smiles_col)
        ii = header.index(id_col) if id_col and id_col in header else None
        for lineno, line in enumerate(f):
            parts = line.rstrip("\n").split(sep)
            if len(parts) <= si:
                continue
            smi = parts[si]
            mol = Chem.MolFromSmiles(smi)
            ident = parts[ii] if ii is not None and len(parts) > ii else f"row{lineno}"
            yield ident, smi, mol


# ---------------------------------------------------------------------------
# Standardisation and descriptors
# ---------------------------------------------------------------------------


def standardize(mol):
    """Largest fragment, neutralised, sanitised. Returns None on failure.

    Matches the curation used in project 3 so that InChIKeys are comparable
    across the whole portfolio.
    """
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if mol is None:
        return None
    try:
        mol = rdMolStandardize.Cleanup(mol)
        mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
        mol = rdMolStandardize.Uncharger().uncharge(mol)
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


def inchikey(mol) -> str | None:
    from rdkit import Chem

    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None


#: Physicochemical block computed for every molecule in the cheap pass.
PHYSCHEM_COLS = [
    "mw", "clogp", "hbd", "hba", "tpsa", "rotb",
    "rings", "aromatic_rings", "heavy_atoms", "fcsp3", "formal_charge", "qed",
]


def physchem(mol) -> dict:
    from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors

    return {
        "mw": Descriptors.MolWt(mol),
        "clogp": Crippen.MolLogP(mol),
        "hbd": rdMolDescriptors.CalcNumHBD(mol),
        "hba": rdMolDescriptors.CalcNumHBA(mol),
        "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "rotb": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "rings": rdMolDescriptors.CalcNumRings(mol),
        "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "fcsp3": rdMolDescriptors.CalcFractionCSP3(mol),
        "formal_charge": sum(a.GetFormalCharge() for a in mol.GetAtoms()),
        "qed": QED.qed(mol),
    }


def passes_ro5(p: dict, max_violations: int = 1) -> bool:
    """Lipinski, allowing `max_violations` broken rules (project 1 convention)."""
    v = (p["mw"] > 500) + (p["clogp"] > 5) + (p["hbd"] > 5) + (p["hba"] > 10)
    return v <= max_violations


def passes_veber(p: dict) -> bool:
    return p["rotb"] <= 10 and p["tpsa"] <= 140


# ---------------------------------------------------------------------------
# Structural alerts
# ---------------------------------------------------------------------------

#: Pairs of RDKit catalogs that are the SAME rule set under two names.
#: Verified empirically, not assumed: NIH and CHEMBL_BMS have identical
#: 180-entry description sets, and BRENK and CHEMBL_Dundee are the same 105
#: Brenk et al. patterns differing only in whether descriptions use spaces or
#: underscores ("2-halo pyridine" vs "2-halo_pyridine"). Running all 13 gives
#: two spurious Jaccard = 1.0 pairs in the overlap matrix and inflates
#: "number of independent filters" from 11 to 13. The duplicates are kept in
#: the pipeline so the claim stays falsifiable, and collapsed at report time.
CATALOG_ALIASES = {
    "CHEMBL_BMS": "NIH",
    "CHEMBL_Dundee": "BRENK",
}

#: The 13 non-aggregate catalogs shipped with RDKit. PAINS/CHEMBL/ALL are
#: deliberately excluded here because they are unions of these and would
#: double-count in the per-catalog breakdown.
ALERT_CATALOGS = [
    "PAINS_A", "PAINS_B", "PAINS_C",
    "BRENK", "NIH", "ZINC",
    "CHEMBL_BMS", "CHEMBL_Dundee", "CHEMBL_Glaxo", "CHEMBL_Inpharmatica",
    "CHEMBL_LINT", "CHEMBL_MLSMR", "CHEMBL_SureChEMBL",
]


def build_catalogs(names=None) -> dict:
    """Instantiate one FilterCatalog per name. Expensive; build once, reuse."""
    from rdkit.Chem import FilterCatalog
    from rdkit.Chem.FilterCatalog import FilterCatalogParams

    known = FilterCatalogParams.FilterCatalogs.names
    out = {}
    for name in names or ALERT_CATALOGS:
        if name not in known:
            die(f"Unknown filter catalog '{name}'. Available: {sorted(known)}")
        params = FilterCatalogParams()
        params.AddCatalog(known[name])
        out[name] = FilterCatalog.FilterCatalog(params)
    return out


#: The catalogs that carry distinct rules. Use this for any count of "how
#: many independent filters" and for the overlap matrix.
ALERT_CATALOGS_DISTINCT = [c for c in ALERT_CATALOGS if c not in CATALOG_ALIASES]


def catalog_sizes(catalogs: dict) -> dict:
    return {name: cat.GetNumEntries() for name, cat in catalogs.items()}


def catalog_descriptions(name: str) -> set:
    """Every alert description in one catalog. Used to prove aliasing."""
    from rdkit.Chem import FilterCatalog
    from rdkit.Chem.FilterCatalog import FilterCatalogParams

    known = FilterCatalogParams.FilterCatalogs.names
    if name not in known:
        die(f"Unknown filter catalog '{name}'. Available: {sorted(known)}")
    params = FilterCatalogParams()
    params.AddCatalog(known[name])
    cat = FilterCatalog.FilterCatalog(params)
    return {cat.GetEntryWithIdx(i).GetDescription()
            for i in range(cat.GetNumEntries())}


def alert_hits(mol, catalogs: dict, first_only: bool = True) -> dict:
    """Map catalog name -> matched entry description (or '' when clean).

    `first_only` uses GetFirstMatch, which short-circuits. That is the fast
    path, but note the asymmetry it creates: a molecule that matches nothing
    must be tested against every pattern in the catalog, so clean molecules
    are the slow ones. Any timing calibration must use a random sample, never
    a pre-filtered one.
    """
    out = {}
    for name, cat in catalogs.items():
        if first_only:
            entry = cat.GetFirstMatch(mol)
            out[name] = entry.GetDescription() if entry is not None else ""
        else:
            entries = cat.GetMatches(mol)
            out[name] = "|".join(e.GetDescription() for e in entries)
    return out


# ---------------------------------------------------------------------------
# Synthetic accessibility
# ---------------------------------------------------------------------------

_SASCORER = None


def sa_score(mol) -> float:
    """Ertl & Schuffenhauer SAscore via the RDKit Contrib module.

    Lower is easier. Loaded lazily because importing it unpacks a ~2 MB
    fragment score table.
    """
    global _SASCORER
    if _SASCORER is None:
        from rdkit.Chem import RDConfig

        sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if not os.path.isdir(sa_dir):
            die(f"RDKit Contrib SA_Score not found at {sa_dir}; "
                "this RDKit build ships without Contrib.")
        if sa_dir not in sys.path:
            sys.path.append(sa_dir)
        import sascorer  # noqa: PLC0415

        _SASCORER = sascorer
    return _SASCORER.calculateScore(mol)


# ---------------------------------------------------------------------------
# Fingerprints, packed into uint64 for cheap bulk Tanimoto
# ---------------------------------------------------------------------------

FP_BITS = 1024
FP_RADIUS = 2
_FPGEN = None


def fp_generator(n_bits: int = FP_BITS, radius: int = FP_RADIUS):
    global _FPGEN
    if _FPGEN is None or _FPGEN[0] != (n_bits, radius):
        from rdkit.Chem import rdFingerprintGenerator

        _FPGEN = ((n_bits, radius),
                  rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits))
    return _FPGEN[1]


def fp_packed(mol, n_bits: int = FP_BITS, radius: int = FP_RADIUS) -> np.ndarray:
    """Morgan fingerprint as a packed uint64 vector of length n_bits/64."""
    from rdkit import DataStructs

    bv = fp_generator(n_bits, radius).GetFingerprint(mol)
    raw = DataStructs.BitVectToBinaryText(bv)
    return np.frombuffer(raw, dtype=np.uint8).view(np.uint64).copy()


def pack_matrix(mols, n_bits: int = FP_BITS, radius: int = FP_RADIUS,
                label: str | None = None) -> np.ndarray:
    """Stack packed fingerprints for a list of mols -> (n, n_bits/64) uint64."""
    words = n_bits // 64
    out = np.zeros((len(mols), words), dtype=np.uint64)
    prog = Progress(label, total=len(mols)) if label else None
    for i, m in enumerate(mols):
        out[i] = fp_packed(m, n_bits, radius)
        if prog:
            prog.update(1)
    if prog:
        prog.done()
    return out


def tanimoto_max(query: np.ndarray, ref: np.ndarray,
                 q_block: int = 512, r_block: int = 4096,
                 label: str | None = None):
    """Max Tanimoto of each query row against all reference rows.

    Returns (max_similarity, argmax_index). Blocked so peak memory stays at
    roughly q_block * r_block * words * 8 bytes regardless of input size;
    with the defaults that is about 250 MB for 1024-bit fingerprints.
    """
    if query.ndim == 1:
        query = query[None, :]
    nq, words = query.shape
    nr = ref.shape[0]
    if ref.shape[1] != words:
        die(f"fingerprint width mismatch: query {words} words, ref {ref.shape[1]}")

    q_pop = np.bitwise_count(query).sum(axis=1).astype(np.int32)
    r_pop = np.bitwise_count(ref).sum(axis=1).astype(np.int32)

    best = np.zeros(nq, dtype=np.float32)
    best_idx = np.full(nq, -1, dtype=np.int64)
    prog = Progress(label, total=nq) if label else None

    for qs in range(0, nq, q_block):
        qe = min(qs + q_block, nq)
        qb = query[qs:qe]
        qp = q_pop[qs:qe][:, None]
        blk_best = np.zeros(qe - qs, dtype=np.float32)
        blk_idx = np.full(qe - qs, -1, dtype=np.int64)
        for rs in range(0, nr, r_block):
            re_ = min(rs + r_block, nr)
            inter = np.bitwise_count(qb[:, None, :] & ref[None, rs:re_, :]).sum(
                axis=2, dtype=np.int32)
            union = qp + r_pop[rs:re_][None, :] - inter
            with np.errstate(divide="ignore", invalid="ignore"):
                sim = np.where(union > 0, inter / union, 0.0).astype(np.float32)
            local = sim.argmax(axis=1)
            local_val = sim[np.arange(sim.shape[0]), local]
            better = local_val > blk_best
            blk_best[better] = local_val[better]
            blk_idx[better] = local[better] + rs
        best[qs:qe] = blk_best
        best_idx[qs:qe] = blk_idx
        if prog:
            prog.update(qe - qs)
    if prog:
        prog.done()
    return best, best_idx


def tanimoto_self_max(ref: np.ndarray, q_block: int = 256, r_block: int = 4096,
                      label: str | None = None):
    """Leave-one-out max similarity of a set to itself.

    Used to derive an applicability-domain threshold from the training data
    itself instead of picking a round number by hand. The diagonal self-match
    is masked out, otherwise every row would trivially score 1.0.
    """
    n = ref.shape[0]
    best = np.zeros(n, dtype=np.float32)
    best_idx = np.full(n, -1, dtype=np.int64)
    r_pop = np.bitwise_count(ref).sum(axis=1).astype(np.int32)
    block = r_block
    prog = Progress(label, total=n) if label else None
    for s in range(0, n, q_block):
        e = min(s + q_block, n)
        qb = ref[s:e]
        qp = r_pop[s:e][:, None]
        row_best = np.zeros(e - s, dtype=np.float32)
        row_idx = np.full(e - s, -1, dtype=np.int64)
        for rs in range(0, n, block):
            re_ = min(rs + block, n)
            inter = np.bitwise_count(qb[:, None, :] & ref[None, rs:re_, :]).sum(
                axis=2, dtype=np.int32)
            union = qp + r_pop[rs:re_][None, :] - inter
            with np.errstate(divide="ignore", invalid="ignore"):
                sim = np.where(union > 0, inter / union, 0.0).astype(np.float32)
            rows = np.arange(s, e)[:, None]
            cols = np.arange(rs, re_)[None, :]
            sim[rows == cols] = -1.0
            local = sim.argmax(axis=1)
            local_val = sim[np.arange(sim.shape[0]), local]
            better = local_val > row_best
            row_best[better] = local_val[better]
            row_idx[better] = local[better] + rs
        best[s:e] = row_best
        best_idx[s:e] = row_idx
        if prog:
            prog.update(e - s)
    if prog:
        prog.done()
    return best, best_idx


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def murcko_scaffold(mol) -> str:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(core)
    except Exception:
        return ""


def sample_sdf(path, n: int, seed: int = 0, max_record_bytes: int = 1 << 20,
               progress_label: str | None = "sample"):
    """Draw a near-uniform random sample of records from a large SDF.

    Streaming the file to reservoir-sample it costs a full parse -- hours on a
    13 GB collection -- which defeats the purpose of sampling for calibration.
    Instead this seeks to random byte offsets and reads the next complete
    record after each. Records are delimited by a line containing only '$$$$'.

    The sample is near-uniform, not exactly uniform. A random offset lands in
    record k with probability proportional to the *length of record k*, and
    the record then yielded is k+1. So the draw probability of a molecule is
    proportional to the size of its neighbour, not its own size. In a
    catalogue whose ordering is unrelated to structure that is effectively
    uniform; it is only biased if the file is sorted so that adjacent records
    are chemically similar. Measured on a synthetic file with a repeating
    5-molecule cycle, the record following the largest one was drawn about
    twice as often as expected -- exactly the predicted artefact.

    For composition statistics on a sorted collection, prefer a full
    streaming pass. For timing calibration this is the right tool.

    Yields (byte_offset, mol). `mol` is None when a record fails to parse.
    """
    import random

    from rdkit import Chem

    path = Path(path)
    size = path.stat().st_size
    if size == 0:
        die(f"{path} is empty")
    rng = random.Random(seed)
    prog = Progress(progress_label, total=n) if progress_label else None
    seen: set[int] = set()
    yielded = 0
    attempts = 0
    max_attempts = n * 20

    with open(path, "rb") as f:
        while yielded < n and attempts < max_attempts:
            attempts += 1
            start = rng.randrange(0, max(1, size - 4))
            f.seek(start)
            f.readline()  # discard the partial line we landed in

            # Scan forward to the end of the record we are inside.
            found = False
            scanned = 0
            while scanned < max_record_bytes:
                line = f.readline()
                if not line:
                    break
                scanned += len(line)
                if line.strip() == b"$$$$":
                    found = True
                    break
            if not found:
                continue

            offset = f.tell()
            if offset in seen:
                continue
            seen.add(offset)

            # Read the following record whole.
            chunks = []
            scanned = 0
            while scanned < max_record_bytes:
                line = f.readline()
                if not line:
                    break
                scanned += len(line)
                if line.strip() == b"$$$$":
                    break
                chunks.append(line)
            if not chunks:
                continue

            block = b"".join(chunks).decode("utf-8", errors="replace")
            mol = Chem.MolFromMolBlock(block, sanitize=True, removeHs=False)
            yield offset, mol
            yielded += 1
            if prog:
                prog.update(1)

    if prog:
        prog.done(f"{attempts} seeks for {yielded} records")
    if yielded < n:
        log(f"sample_sdf: only {yielded} of {n} requested records recovered "
            f"after {attempts} seeks", level="WARN")


#: Column names that plausibly hold a structure, checked case-insensitively.
SMILES_COLUMN_NAMES = (
    "smiles", "parent_smiles", "canonical_smiles", "smi", "structure",
    "drug", "drug_smiles", "molecule", "mol", "x",
)


def sniff_delimiter(line: str) -> str:
    """Pick the delimiter that splits a line into the most fields."""
    counts = {d: line.count(d) for d in ("\t", ",", ";", "|")}
    best = max(counts, key=lambda d: counts[d])
    return best if counts[best] > 0 else " "


def _split(line: str, delim: str) -> list:
    return line.split() if delim == " " else line.split(delim)


def load_smiles_any(path, limit: int | None = None, smiles_col: str | None = None,
                    standardize_mols: bool = True, label: str | None = None,
                    allow_empty: bool = False):
    """Read structures from almost any delimited text file.

    Handles the three shapes that actually turn up in this portfolio:
    headerless .smi/.ism ("SMILES id" per line, as DUD-E ships), a CSV whose
    SMILES live in a named column that is not the first one (project 3's
    egfr_curated.csv puts inchikey first and parent_smiles third), and a
    single column of bare SMILES.

    Detection order: an explicit `smiles_col`, then a header field whose name
    is recognised, then -- if there is no usable header -- whichever column
    actually parses as a structure on the first rows. Failing all three it
    exits listing the columns it saw, rather than silently reading garbage.

    Returns (mols, stats).
    """
    from rdkit import Chem
    from rdkit import RDLogger

    path = Path(path)
    if not path.exists():
        die(f"file not found: {path}")
    lines = path.read_text(errors="replace").splitlines()
    lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        if allow_empty:
            return [], {"path": str(path), "loaded": 0, "failed": 0,
                        "empty": True, "reason": "file has no lines at all"}
        die(f"{path.name} contains no data lines")

    delim = sniff_delimiter(lines[0])
    header = _split(lines[0], delim)
    header_clean = [h.strip().strip('"').lower() for h in header]

    RDLogger.DisableLog("rdApp.*")
    col = None
    has_header = False

    if smiles_col:
        if smiles_col.lower() not in header_clean:
            RDLogger.EnableLog("rdApp.*")
            die(f"{path.name}: requested column '{smiles_col}' not present. "
                f"Columns: {header}")
        col = header_clean.index(smiles_col.lower())
        has_header = True
    else:
        # A header is only a header if its own first field is not a structure.
        first_is_structure = Chem.MolFromSmiles(header[0].strip()) is not None
        named = [i for i, h in enumerate(header_clean) if h in SMILES_COLUMN_NAMES]
        if named and not first_is_structure:
            col = named[0]
            has_header = True
        elif not first_is_structure:
            # Header present but unrecognised: find the column that parses.
            probe = [_split(ln, delim) for ln in lines[1:31]]
            best, best_rate = None, 0.0
            for i in range(len(header)):
                vals = [r[i].strip() for r in probe if len(r) > i]
                if not vals:
                    continue
                rate = sum(Chem.MolFromSmiles(v) is not None for v in vals) / len(vals)
                if rate > best_rate:
                    best, best_rate = i, rate
            if best is None or best_rate < 0.5:
                RDLogger.EnableLog("rdApp.*")
                die(f"{path.name}: could not find a SMILES column. "
                    f"Columns seen: {header}. "
                    f"Pass the column name explicitly.")
            col, has_header = best, True
            log(f"{path.name}: no recognised SMILES header; using column "
                f"'{header[col]}' ({best_rate:.0%} of probed values parse)",
                level="WARN")
        else:
            col, has_header = 0, False

    rows = lines[1:] if has_header else lines
    if has_header and not rows:
        # A header with no data rows is a legitimate result, not a broken
        # file: an exhaustive search that found nothing writes exactly this.
        # Callers that can act on an empty set say so with allow_empty.
        RDLogger.EnableLog("rdApp.*")
        stats = {"path": str(path), "loaded": 0, "failed": 0, "empty": True,
                 "smiles_column": header[col],
                 "reason": "header present, zero data rows"}
        if allow_empty:
            return [], stats
        die(f"{path.name}: header present but no data rows. If an empty "
            f"result is expected here, the caller should pass allow_empty.")
    mols, failed = [], 0
    prog = Progress(label, total=min(len(rows), limit or len(rows))) if label else None
    for ln in rows:
        parts = _split(ln, delim)
        if len(parts) <= col:
            failed += 1
            continue
        smi = parts[col].strip().strip('"')
        m = Chem.MolFromSmiles(smi)
        if m is not None and standardize_mols:
            m = standardize(m)
        if m is None:
            failed += 1
            continue
        mols.append(m)
        if prog:
            prog.update(1)
        if limit and len(mols) >= limit:
            break
    if prog:
        prog.done()
    RDLogger.EnableLog("rdApp.*")

    if not mols:
        msg = (f"{path.name}: {len(rows)} data rows but none parsed from "
               f"column '{header[col] if has_header else col}'. "
               f"Columns: {header}")
        if allow_empty:
            log(msg, level="WARN")
            return [], {"path": str(path), "loaded": 0, "failed": failed,
                        "empty": True, "smiles_column": header[col],
                        "reason": "rows present but unparseable"}
        die(msg)

    stats = {
        "path": str(path),
        "delimiter": {"\t": "tab", ",": "comma", ";": "semicolon",
                      "|": "pipe", " ": "whitespace"}[delim],
        "has_header": has_header,
        "smiles_column": header[col] if has_header else f"column {col}",
        "loaded": len(mols),
        "failed": failed,
    }
    return mols, stats


def scaffold_split(scaffolds, frac_train: float = 0.8, seed: int = 0):
    """Deterministic scaffold split: whole scaffold groups go to one side.

    Groups are ordered largest-first (the standard Bemis-Murcko convention)
    so the training set holds the common frameworks and the test set is
    enriched in rare ones. Returns (train_idx, test_idx) as arrays.
    """
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(scaffolds):
        groups.setdefault(s, []).append(i)
    order = sorted(groups.values(), key=lambda g: (-len(g), scaffolds[g[0]]))
    n_total = len(scaffolds)
    n_train_target = int(round(frac_train * n_total))
    train, test = [], []
    for grp in order:
        if len(train) + len(grp) <= n_train_target:
            train.extend(grp)
        else:
            test.extend(grp)
    if not test:  # degenerate: one giant scaffold group
        test = train[n_train_target:]
        train = train[:n_train_target]
    return np.array(sorted(train)), np.array(sorted(test))


# ---------------------------------------------------------------------------
# Inductive conformal prediction
#
# Deliberately hand-rolled (about 40 lines) rather than pulled in as a
# dependency: the whole method is a rank of nonconformity scores, and having
# it here means the self-test can verify coverage directly.
# ---------------------------------------------------------------------------


def icp_calibrate_regression(y_cal, pred_cal, sigma_cal=None) -> dict:
    """Normalised inductive conformal calibration for a regressor.

    `sigma_cal` is an optional per-molecule difficulty estimate (for a random
    forest, the standard deviation across trees). When given, intervals widen
    for molecules the ensemble disagrees about.
    """
    y_cal = np.asarray(y_cal, dtype=float)
    pred_cal = np.asarray(pred_cal, dtype=float)
    if sigma_cal is None:
        alpha = np.abs(y_cal - pred_cal)
        beta = None
    else:
        sigma_cal = np.asarray(sigma_cal, dtype=float)
        beta = float(np.median(sigma_cal)) or 1.0
        alpha = np.abs(y_cal - pred_cal) / (sigma_cal + beta)
    return {"alpha": np.sort(alpha), "beta": beta, "n": int(len(alpha))}


def icp_interval(cal: dict, pred, sigma=None, significance: float = 0.1):
    """Two-sided prediction interval with nominal coverage 1 - significance."""
    alpha = cal["alpha"]
    n = cal["n"]
    rank = int(np.ceil((n + 1) * (1 - significance))) - 1
    rank = min(max(rank, 0), n - 1)
    q = float(alpha[rank])
    pred = np.asarray(pred, dtype=float)
    if cal["beta"] is None or sigma is None:
        half = np.full_like(pred, q)
    else:
        half = q * (np.asarray(sigma, dtype=float) + cal["beta"])
    return pred - half, pred + half


def icp_calibrate_classification(y_cal, proba_cal) -> dict:
    """Mondrian (per-class) calibration. Keeps validity within each class,
    which matters when the endpoint is imbalanced."""
    y_cal = np.asarray(y_cal).astype(int)
    proba_cal = np.asarray(proba_cal, dtype=float)
    out = {}
    for cls in (0, 1):
        mask = y_cal == cls
        if mask.sum() == 0:
            out[cls] = np.array([0.0])
            continue
        out[cls] = np.sort(1.0 - proba_cal[mask, cls])
    return {"alpha": out}


def icp_pvalues(cal: dict, proba) -> np.ndarray:
    """Conformal p-value per class -> (n, 2)."""
    proba = np.asarray(proba, dtype=float)
    p = np.zeros_like(proba)
    for cls in (0, 1):
        a = cal["alpha"][cls]
        score = 1.0 - proba[:, cls]
        # p = (#{alpha_cal >= score} + 1) / (n_cal + 1)
        n_ge = len(a) - np.searchsorted(a, score, side="left")
        p[:, cls] = (n_ge + 1) / (len(a) + 1)
    return p


def icp_prediction_set(pvals: np.ndarray, significance: float = 0.1) -> np.ndarray:
    """Boolean (n, 2): which labels survive at the given significance.

    An empty row means the molecule is unlike anything in calibration -- that
    is the conformal statement of "outside the applicability domain".
    """
    return pvals > significance


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


def n_workers(reserve: int = 2) -> int:
    """Leave headroom so the fanless M2 does not thermally throttle itself."""
    env = os.environ.get("TRIAGE_WORKERS")
    if env:
        return max(1, int(env))
    return max(1, (os.cpu_count() or 2) - reserve)


def sha256_file(path, chunk: int = 1 << 20) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def disk_free(path=None) -> int:
    return shutil.disk_usage(str(path or ROOT)).free


def banner(script: str, args=None) -> None:
    """Standard run header so a log file identifies itself."""
    log(f"=== {script} ===")
    log(f"root={ROOT}")
    log(f"python={sys.version.split()[0]} numpy={np.__version__}")
    try:
        import rdkit

        log(f"rdkit={rdkit.__version__}")
    except Exception:
        pass
    if args is not None:
        log(f"args={vars(args) if hasattr(args, '__dict__') else args}")
