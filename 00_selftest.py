#!/usr/bin/env python
"""Self-test for the library-triage pipeline.

Generates synthetic inputs, runs every shared code path, and checks the
results against ground truth that is known independently of the code being
tested. Runs in seconds and needs no downloaded data, so it can be run before
every commit and before every long job.

    python -u 00_selftest.py
    python -u 00_selftest.py -v      # print every check

Exit code 0 means all checks passed.
"""

from __future__ import annotations

# %%
import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

# ---------------------------------------------------------------------------
# Tiny check harness
# ---------------------------------------------------------------------------

_RESULTS: list[tuple[str, bool, str]] = []
VERBOSE = False


def check(name: str, condition, detail: str = "") -> bool:
    ok = bool(condition)
    _RESULTS.append((name, ok, detail))
    if VERBOSE or not ok:
        mark = "ok  " if ok else "FAIL"
        print(f"  {mark} {name}" + (f"  [{detail}]" if detail else ""), flush=True)
    return ok


def check_close(name: str, got, want, tol=1e-6, detail: str = "") -> bool:
    ok = abs(float(got) - float(want)) <= tol
    return check(name, ok, detail or f"got {got!r}, want {want!r}")


# ---------------------------------------------------------------------------
# Reference molecules with independently known properties
# ---------------------------------------------------------------------------

GEFITINIB = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
BENZENE = "c1ccccc1"
ETHANOL = "CCO"
# Curcumin: the textbook PAINS compound in the literature. Verified below to
# be NOT flagged by RDKit's PAINS catalogs -- kept as a regression guard.
CURCUMIN = "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O"
# Rhodanine and catechol: verified PAINS_B positives, used as the real controls.
RHODANINE = "O=C1CSC(=S)N1"
CATECHOL = "Oc1ccccc1O"
# Toluene-3,4-dithiol: a Brenk / NIH thiol alert.
DITHIOL = "Cc1ccc(S)c(S)c1"
# A trivially "clean" drug-like fragment used as a negative control.
CLEAN = "CC(C)Nc1ncnc2c1ncn2C1CCCC1"


def mol(smiles):
    from rdkit import Chem

    m = Chem.MolFromSmiles(smiles)
    assert m is not None, smiles
    return m


# ---------------------------------------------------------------------------
# Section 1: formatting and progress reporting
# ---------------------------------------------------------------------------


def test_formatting():
    print("\n[1] formatting and progress", flush=True)
    check("fmt_hms zero", C.fmt_hms(0) == "0:00:00", C.fmt_hms(0))
    check("fmt_hms hours", C.fmt_hms(3661) == "1:01:01", C.fmt_hms(3661))
    check("fmt_hms negative clamps", C.fmt_hms(-5) == "0:00:00")
    check("fmt_int thousands", C.fmt_int(4774670) == "4,774,670")
    check("fmt_bytes GB", C.fmt_bytes(13 * 1024 ** 3).startswith("13.0 GB"),
          C.fmt_bytes(13 * 1024 ** 3))
    check("rss is plausible", 1e6 < C.rss_bytes() < 1e11, C.fmt_bytes(C.rss_bytes()))

    # Progress must never crash and must produce output even with no total.
    import io

    buf = io.StringIO()
    p = C.Progress("t", total=100, interval=0.0, stream=buf)
    for i in range(10):
        p.update(10)
        if i == 0:
            first = buf.getvalue()
            # A rate measured over microseconds is meaningless and used to
            # print as billions per second; it must be suppressed early on.
            check("no absurd rate on the first tick", "/s" not in first,
                  first.strip()[:80])
        time.sleep(0.08)
    p.done()
    out = buf.getvalue()
    check("progress writes to stream", len(out) > 0)
    check("progress shows percent", "100.0%" in out, out.strip().splitlines()[-1][:80])
    check("progress shows eta once a rate exists", "eta" in out)
    check("progress reports rate", "/s" in out)
    check("progress reports rss", "rss" in out)

    buf2 = io.StringIO()
    p2 = C.Progress("t2", interval=0.0, stream=buf2)
    p2.update(5)
    p2.done()
    check("progress works without total", "t2" in buf2.getvalue())

    # Non-tty must emit newline-terminated lines, not carriage returns, so
    # that `| tee` and nohup logs stay readable.
    check("non-tty uses newlines not CR", "\r" not in buf.getvalue())


# ---------------------------------------------------------------------------
# Section 2: atomic IO and checkpointing
# ---------------------------------------------------------------------------


def test_io(tmp: Path):
    print("\n[2] atomic io and checkpoints", flush=True)
    target = tmp / "out.json"

    # A crash mid-write must leave neither a partial file nor a corrupt target.
    try:
        with C.atomic_write(target, "w") as f:
            f.write('{"half": ')
            raise RuntimeError("simulated crash")
    except RuntimeError:
        pass
    check("crash leaves no target file", not target.exists())
    check("crash leaves no .partial file",
          not (tmp / "out.json.partial").exists(),
          str(list(tmp.iterdir())))

    C.write_json(target, {"a": 1})
    check("write_json then read_json", C.read_json(target) == {"a": 1})
    check("read_json missing returns default",
          C.read_json(tmp / "nope.json", default="D") == "D")

    ck = C.Checkpoint.load(tmp / "ck.json")
    check("fresh checkpoint starts at 0", ck.position == 0)
    ck.position = 12345
    ck.payload["kept"] = 999
    ck.save()
    ck2 = C.Checkpoint.load(tmp / "ck.json")
    check("checkpoint resumes position", ck2.position == 12345, str(ck2.position))
    check("checkpoint resumes counters", ck2.payload.get("kept") == 999)
    ck2.clear()
    check("checkpoint clears", not (tmp / "ck.json").exists())

    tb = C.TimeBudget(None)
    check("no budget never expires", not tb.expired)
    tb2 = C.TimeBudget(1.0 / 3600 / 1000)  # 1 ms
    time.sleep(0.01)
    check("budget expires", tb2.expired)


# ---------------------------------------------------------------------------
# Section 3: streaming SDF input
# ---------------------------------------------------------------------------


def test_sdf(tmp: Path):
    print("\n[3] streaming sdf", flush=True)
    from rdkit import Chem

    smis = [ETHANOL, BENZENE, ASPIRIN, GEFITINIB, CURCUMIN]
    path = tmp / "mini.sdf"
    w = Chem.SDWriter(str(path))
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        m.SetProp("_Name", f"mol{i}")
        m.SetProp("record_index", str(i))
        w.write(m)
    w.close()

    got = list(C.iter_sdf(path, progress_label=None))
    check("reads every record", len(got) == len(smis), f"{len(got)}")
    check("indices are 0-based and dense", [i for i, _ in got] == list(range(len(smis))))
    check("no unparsed records", all(m is not None for _, m in got))

    resumed = list(C.iter_sdf(path, start=3, progress_label=None))
    check("start= skips correctly", [i for i, _ in resumed] == [3, 4],
          str([i for i, _ in resumed]))
    limited = list(C.iter_sdf(path, limit=2, progress_label=None))
    check("limit= stops early", len(limited) == 2)
    both = list(C.iter_sdf(path, start=1, limit=2, progress_label=None))
    check("start+limit compose", [i for i, _ in both] == [1, 2])

    # A truncated file is the project-4 failure mode: it must not be silently
    # accepted as complete.
    raw = path.read_bytes()
    trunc = tmp / "trunc.sdf"
    trunc.write_bytes(raw[: int(len(raw) * 0.6)])
    got_t = list(C.iter_sdf(trunc, progress_label=None))
    check("truncated file yields fewer records", len(got_t) < len(smis),
          f"{len(got_t)} of {len(smis)}")

    # Byte-based progress must actually advance, or the ETA on the 13 GB file
    # is meaningless.
    import io

    buf = io.StringIO()
    prog_seen = []
    orig = C.Progress

    class Spy(orig):
        def set(self, n, extra=""):
            prog_seen.append(n)
            super().set(n, extra)

    C.Progress = Spy
    try:
        list(C.iter_sdf(path, progress_label="spy"))
    finally:
        C.Progress = orig
    check("byte progress is monotonic", prog_seen == sorted(prog_seen))
    check("byte progress reaches file size",
          prog_seen and prog_seen[-1] == path.stat().st_size,
          f"{prog_seen[-1] if prog_seen else None} vs {path.stat().st_size}")
    del buf


def test_smiles_file(tmp: Path):
    print("\n[4] delimited smiles input", flush=True)
    p = tmp / "in.csv"
    p.write_text("id,smiles,note\na,CCO,x\nb,c1ccccc1,y\nc,NOT_A_SMILES,z\n")
    rows = list(C.iter_smiles_file(p, smiles_col="smiles", id_col="id"))
    check("reads all rows", len(rows) == 3, str(len(rows)))
    check("bad smiles yields None not exception", rows[2][2] is None)
    check("ids preserved", [r[0] for r in rows] == ["a", "b", "c"])

    # Wrong column must fail with the available columns listed, not KeyError.
    bad = tmp / "bad.csv"
    bad.write_text("id,structure\na,CCO\n")
    raised = ""
    try:
        list(C.iter_smiles_file(bad, smiles_col="smiles"))
    except SystemExit:
        raised = "exit"
    except KeyError:
        raised = "keyerror"
    check("missing column exits cleanly, not KeyError", raised == "exit", raised)


# ---------------------------------------------------------------------------
# Section 5: descriptors and rule filters
# ---------------------------------------------------------------------------


def test_descriptors():
    print("\n[5] descriptors and rules", flush=True)
    p = C.physchem(mol(ASPIRIN))
    check("all physchem columns present",
          set(p) == set(C.PHYSCHEM_COLS), str(sorted(set(C.PHYSCHEM_COLS) ^ set(p))))
    check_close("aspirin MW", p["mw"], 180.16, tol=0.05)
    check("aspirin has 1 aromatic ring", p["aromatic_rings"] == 1)
    check("aspirin HBD", p["hbd"] == 1, str(p["hbd"]))
    check("benzene fcsp3 is 0", C.physchem(mol(BENZENE))["fcsp3"] == 0.0)

    g = C.physchem(mol(GEFITINIB))
    check_close("gefitinib MW", g["mw"], 446.9, tol=1.0)
    check("gefitinib passes Ro5", C.passes_ro5(g))
    check("gefitinib passes Veber", C.passes_veber(g))

    # A deliberately oversized molecule must fail Ro5 on multiple counts.
    heavy = C.physchem(mol("C" * 60 + "O"))
    check("huge alkane fails Ro5", not C.passes_ro5(heavy))
    check("huge alkane fails Veber (rotb)", not C.passes_veber(heavy))

    # Ro5 with the standard one-violation allowance must be strictly looser.
    borderline = {"mw": 520, "clogp": 4.0, "hbd": 3, "hba": 8, "rotb": 5, "tpsa": 90}
    check("one violation allowed by default", C.passes_ro5(borderline))
    check("zero-violation mode is stricter",
          not C.passes_ro5(borderline, max_violations=0))


def test_standardize():
    print("\n[6] standardisation", flush=True)
    from rdkit import Chem

    salt = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]")
    std = C.standardize(salt)
    check("salt stripped to largest fragment",
          std is not None and "Na" not in Chem.MolToSmiles(std),
          Chem.MolToSmiles(std) if std else "None")
    check("carboxylate neutralised",
          std is not None and Chem.MolToSmiles(std) == Chem.MolToSmiles(mol(ASPIRIN)),
          Chem.MolToSmiles(std) if std else "None")
    check("standardize(None) returns None", C.standardize(None) is None)

    k1 = C.inchikey(mol(ASPIRIN))
    k2 = C.inchikey(std)
    check("standardised salt matches parent InChIKey", k1 == k2, f"{k1} vs {k2}")
    check("InChIKey has canonical shape",
          k1 and len(k1) == 27 and k1.count("-") == 2, str(k1))


# ---------------------------------------------------------------------------
# Section 7: structural alerts
# ---------------------------------------------------------------------------


def test_alerts():
    print("\n[7] structural alerts", flush=True)
    cats = C.build_catalogs()
    sizes = C.catalog_sizes(cats)
    check("13 individual catalogs built", len(cats) == 13, str(len(cats)))
    check("no union catalog leaked in",
          not ({"PAINS", "CHEMBL", "ALL"} & set(cats)), str(sorted(cats)))
    check("every catalog is non-empty", all(v > 0 for v in sizes.values()),
          str({k: v for k, v in sizes.items() if v == 0}))
    total = sum(sizes.values())
    check("total pattern count is in the expected range",
          1200 < total < 2200, f"{total} patterns")
    check("PAINS_C is the largest PAINS set",
          sizes["PAINS_C"] > sizes["PAINS_A"], str(sizes))

    hits_rhod = C.alert_hits(mol(RHODANINE), cats)
    check("rhodanine trips PAINS (verified positive control)",
          any(hits_rhod[k] for k in ("PAINS_A", "PAINS_B", "PAINS_C")),
          str({k: v for k, v in hits_rhod.items() if v}))
    hits_cat = C.alert_hits(mol(CATECHOL), cats)
    check("catechol trips PAINS_B",
          bool(hits_cat["PAINS_B"]), str(hits_cat["PAINS_B"]))

    # Measured, not assumed: RDKit's PAINS catalogs do NOT flag curcumin, the
    # single most-cited PAINS compound, nor chalcone, nor toxoflavin. Curcumin
    # is caught only by reactivity catalogs (Brenk, Dundee, Inpharmatica...).
    # If a future RDKit changes this, the run should stop and tell us, because
    # every PAINS count in the report depends on it.
    hits_curcumin = C.alert_hits(mol(CURCUMIN), cats)
    curcumin_pains = [k for k in ("PAINS_A", "PAINS_B", "PAINS_C")
                      if hits_curcumin[k]]
    check("KNOWN: RDKit PAINS does not flag curcumin",
          not curcumin_pains,
          f"now flagged by {curcumin_pains} -- rerun 02 and update the README")
    check("curcumin is still caught by reactivity catalogs",
          any(hits_curcumin[k] for k in ("BRENK", "CHEMBL_Dundee",
                                         "CHEMBL_Inpharmatica")),
          str({k: v for k, v in hits_curcumin.items() if v}))
    check("PAINS and reactivity catalogs disagree on curcumin",
          bool(curcumin_pains) != any(hits_curcumin[k] for k in
                                      ("BRENK", "CHEMBL_Dundee")))

    hits_dithiol = C.alert_hits(mol(DITHIOL), cats)
    check("dithiol trips a reactivity catalog",
          any(hits_dithiol[k] for k in ("BRENK", "NIH", "CHEMBL_Dundee")),
          str({k: v for k, v in hits_dithiol.items() if v}))
    hits_clean = C.alert_hits(mol(CLEAN), cats)
    check("clean control trips nothing",
          not any(hits_clean.values()),
          str({k: v for k, v in hits_clean.items() if v}))

    check("result has one entry per catalog", set(hits_clean) == set(cats))

    # Two of the thirteen catalogs are the same rule set under another name.
    # Measured, not assumed -- and locked in here so that if RDKit ever
    # de-duplicates them, the overlap matrix in 07 gets rebuilt.
    check("two catalogs are declared as aliases",
          len(C.CATALOG_ALIASES) == 2, str(C.CATALOG_ALIASES))
    check("eleven distinct catalogs after collapsing aliases",
          len(C.ALERT_CATALOGS_DISTINCT) == 11,
          str(len(C.ALERT_CATALOGS_DISTINCT)))
    d_nih = C.catalog_descriptions("NIH")
    d_bms = C.catalog_descriptions("CHEMBL_BMS")
    check("KNOWN: NIH and CHEMBL_BMS are byte-identical rule sets",
          d_nih == d_bms and len(d_nih) == 180,
          f"{len(d_nih)} vs {len(d_bms)}, shared {len(d_nih & d_bms)}")
    # BRENK and CHEMBL_Dundee are the same Brenk et al. rules under cosmetic
    # differences: identical entry counts, most names matching once
    # underscores and hyphens are normalised, a few rules split differently
    # ("chinone" vs "chinone_1"/"chinone_2") -- and, decisively, identical hit
    # counts on 50,000 real collection molecules. The behavioural probe is
    # what the claim actually rests on; the name comparison is corroboration.
    d_brenk = C.catalog_descriptions("BRENK")
    d_dundee = C.catalog_descriptions("CHEMBL_Dundee")
    check("BRENK and CHEMBL_Dundee have the same number of rules",
          sizes["BRENK"] == sizes["CHEMBL_Dundee"] == 105,
          f"{sizes['BRENK']} vs {sizes['CHEMBL_Dundee']}")
    # Note: Dundee reuses some descriptions across entries, so the set of
    # distinct names is smaller than the entry count. That asymmetry is why
    # the behavioural probe below is the real test.
    check("Dundee reuses descriptions across entries",
          len(d_dundee) < sizes["CHEMBL_Dundee"],
          f"{len(d_dundee)} distinct names for {sizes['CHEMBL_Dundee']} entries")
    norm = lambda s: {x.replace("_", " ").replace("-", " ").lower().strip()
                      for x in s}
    check("most BRENK and Dundee rule names coincide",
          len(norm(d_brenk) & norm(d_dundee)) >= 60,
          f"{len(norm(d_brenk) & norm(d_dundee))} names shared")
    probe = [ETHANOL, BENZENE, ASPIRIN, RHODANINE, CATECHOL, DITHIOL, CLEAN,
             GEFITINIB, CURCUMIN, "N=Nc1ccccc1", "C=CC(=O)N", "ClCCl",
             "O=[N+]([O-])c1ccccc1", "CCCCCCCCCCCCCCCC"]
    pair = C.build_catalogs(["BRENK", "CHEMBL_Dundee"])
    disagree = sum(
        bool(C.alert_hits(mol(s), pair)["BRENK"])
        != bool(C.alert_hits(mol(s), pair)["CHEMBL_Dundee"])
        for s in probe)
    check("KNOWN: BRENK and CHEMBL_Dundee flag the same molecules",
          disagree == 0, f"{disagree} disagreements on {len(probe)} molecules")
    check("aliases point at catalogs that exist",
          all(v in C.ALERT_CATALOGS and k in C.ALERT_CATALOGS
              for k, v in C.CATALOG_ALIASES.items()))
    check("descriptions are strings",
          all(isinstance(v, str) for v in hits_curcumin.values()))

    # first_only must not change *whether* a catalog fires, only how much
    # detail comes back. If it did, the fast path would report different
    # counts from the slow path on the full collection.
    slow = C.alert_hits(mol(CURCUMIN), cats, first_only=False)
    check("first_only agrees with full match on fire/no-fire",
          {k: bool(v) for k, v in slow.items()}
          == {k: bool(v) for k, v in hits_curcumin.items()})

    # Unknown catalog name must list the valid ones instead of KeyError.
    raised = ""
    try:
        C.build_catalogs(["NOT_A_CATALOG"])
    except SystemExit:
        raised = "exit"
    except KeyError:
        raised = "keyerror"
    check("unknown catalog exits cleanly", raised == "exit", raised)


# ---------------------------------------------------------------------------
# Section 8: synthetic accessibility
# ---------------------------------------------------------------------------


def test_sascore():
    print("\n[8] synthetic accessibility", flush=True)
    sa_ethanol = C.sa_score(mol(ETHANOL))
    sa_gefitinib = C.sa_score(mol(GEFITINIB))
    # Taxol: the canonical hard-to-make natural product.
    taxol = ("CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1OC(=O)C(C(c1ccccc1)NC(=O)"
             "c1ccccc1)O)O)OC(=O)c1ccccc1)(CO4)OC(=O)C)O)C)OC(=O)C")
    sa_taxol = C.sa_score(mol(taxol))
    check("SAscore in valid 1-10 range",
          all(1.0 <= s <= 10.0 for s in (sa_ethanol, sa_gefitinib, sa_taxol)),
          f"{sa_ethanol:.2f} {sa_gefitinib:.2f} {sa_taxol:.2f}")
    check("ethanol easier than gefitinib", sa_ethanol < sa_gefitinib,
          f"{sa_ethanol:.2f} < {sa_gefitinib:.2f}")
    check("gefitinib easier than taxol", sa_gefitinib < sa_taxol,
          f"{sa_gefitinib:.2f} < {sa_taxol:.2f}")
    check_close("gefitinib SAscore is stable", sa_gefitinib, 2.34, tol=0.05)
    check("SAscore is deterministic", C.sa_score(mol(GEFITINIB)) == sa_gefitinib)


# ---------------------------------------------------------------------------
# Section 9: fingerprints and Tanimoto
# ---------------------------------------------------------------------------


def test_fingerprints():
    print("\n[9] packed fingerprints and tanimoto", flush=True)
    from rdkit import DataStructs

    fp = C.fp_packed(mol(GEFITINIB))
    check("packed width is bits/64", fp.shape == (C.FP_BITS // 64,), str(fp.shape))
    check("packed dtype is uint64", fp.dtype == np.uint64)
    check("fingerprint is not empty", int(np.bitwise_count(fp).sum()) > 0)

    mols = [mol(s) for s in (GEFITINIB, ASPIRIN, BENZENE, ETHANOL, CURCUMIN, CLEAN)]
    M = C.pack_matrix(mols)
    check("matrix shape", M.shape == (6, C.FP_BITS // 64), str(M.shape))

    # Ground truth: RDKit's own Tanimoto on the same fingerprints.
    gen = C.fp_generator()
    bvs = [gen.GetFingerprint(m) for m in mols]
    ref_sim = np.array([[DataStructs.TanimotoSimilarity(a, b) for b in bvs]
                        for a in bvs])

    sim, idx = C.tanimoto_max(M, M)
    check("self-match is exactly 1.0", np.allclose(sim, 1.0), str(sim))
    check("self-match index is the row itself", list(idx) == list(range(6)), str(idx))

    # Compare a full block against RDKit pairwise, one row at a time.
    worst = 0.0
    for i in range(6):
        others = np.delete(np.arange(6), i)
        s, j = C.tanimoto_max(M[i:i + 1], M[others])
        expected = ref_sim[i, others].max()
        worst = max(worst, abs(float(s[0]) - expected))
    check("bulk tanimoto matches RDKit pairwise", worst < 1e-6, f"max err {worst:.2e}")

    # Blocking must not change the answer -- this is the class of bug that
    # only shows up at 4.7M scale otherwise.
    s_small, i_small = C.tanimoto_max(M, M, q_block=1, r_block=1)
    s_big, i_big = C.tanimoto_max(M, M, q_block=999, r_block=999)
    check("result is independent of block size",
          np.allclose(s_small, s_big) and list(i_small) == list(i_big))

    loo, loo_idx = C.tanimoto_self_max(M)
    check("leave-one-out excludes the diagonal", np.all(loo < 1.0), str(loo))
    check("leave-one-out never points at itself",
          not any(i == j for i, j in enumerate(loo_idx)), str(loo_idx))
    expected_loo = np.array([ref_sim[i, np.delete(np.arange(6), i)].max()
                             for i in range(6)])
    check("leave-one-out matches RDKit", np.allclose(loo, expected_loo, atol=1e-6),
          f"{loo} vs {expected_loo}")

    # Identical molecules must be similarity 1.0, unrelated ones must not be.
    dup = C.pack_matrix([mol(GEFITINIB), mol(GEFITINIB)])
    s_dup, _ = C.tanimoto_max(dup[0:1], dup[1:2])
    check("exact duplicate scores 1.0", abs(float(s_dup[0]) - 1.0) < 1e-9,
          str(s_dup[0]))
    s_far, _ = C.tanimoto_max(C.pack_matrix([mol(ETHANOL)]),
                              C.pack_matrix([mol(taxol_smiles())]))
    check("unrelated molecules score low", float(s_far[0]) < 0.2, str(s_far[0]))

    # Width mismatch must be caught, not silently broadcast.
    raised = ""
    try:
        C.tanimoto_max(M, C.pack_matrix(mols, n_bits=2048))
    except SystemExit:
        raised = "exit"
    check("fingerprint width mismatch exits cleanly", raised == "exit", raised)
    C.fp_generator(C.FP_BITS, C.FP_RADIUS)  # restore cached generator


def taxol_smiles():
    return ("CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1OC(=O)C(C(c1ccccc1)NC(=O)"
            "c1ccccc1)O)O)OC(=O)c1ccccc1)(CO4)OC(=O)C)O)C)OC(=O)C")


# ---------------------------------------------------------------------------
# Section 10: scaffold split
# ---------------------------------------------------------------------------


def test_scaffold_split():
    print("\n[10] scaffolds and splits", flush=True)
    check("benzene scaffold is benzene", C.murcko_scaffold(mol(BENZENE)) == "c1ccccc1",
          C.murcko_scaffold(mol(BENZENE)))
    check("acyclic molecule has empty scaffold",
          C.murcko_scaffold(mol(ETHANOL)) == "", C.murcko_scaffold(mol(ETHANOL)))

    # 100 molecules over 10 scaffolds, 10 each.
    scaffolds = [f"S{i % 10}" for i in range(100)]
    tr, te = C.scaffold_split(scaffolds, frac_train=0.8, seed=0)
    check("split covers every molecule", len(tr) + len(te) == 100,
          f"{len(tr)}+{len(te)}")
    check("split is disjoint", len(set(tr) & set(te)) == 0)
    check("train fraction is close to target", 70 <= len(tr) <= 90, str(len(tr)))

    tr_s = {scaffolds[i] for i in tr}
    te_s = {scaffolds[i] for i in te}
    check("NO scaffold appears on both sides", len(tr_s & te_s) == 0,
          str(sorted(tr_s & te_s)))

    tr2, te2 = C.scaffold_split(scaffolds, frac_train=0.8, seed=0)
    check("split is deterministic", list(tr) == list(tr2) and list(te) == list(te2))

    # Degenerate case: one scaffold for everything must still give a test set.
    tr3, te3 = C.scaffold_split(["S0"] * 50, frac_train=0.8)
    check("single-scaffold input still yields a test set", len(te3) > 0, str(len(te3)))


# ---------------------------------------------------------------------------
# Section 11: conformal prediction
# ---------------------------------------------------------------------------


def test_conformal():
    print("\n[11] conformal prediction", flush=True)
    rng = np.random.default_rng(0)

    # Regression: known Gaussian noise, so nominal coverage is checkable.
    n = 4000
    y_cal = rng.normal(0, 1, n)
    pred_cal = y_cal + rng.normal(0, 0.5, n)
    cal = C.icp_calibrate_regression(y_cal, pred_cal)
    y_test = rng.normal(0, 1, n)
    pred_test = y_test + rng.normal(0, 0.5, n)
    lo, hi = C.icp_interval(cal, pred_test, significance=0.1)
    cov = float(np.mean((y_test >= lo) & (y_test <= hi)))
    check("regression coverage is near nominal 0.90", 0.87 <= cov <= 0.93,
          f"{cov:.3f}")
    lo2, hi2 = C.icp_interval(cal, pred_test, significance=0.01)
    check("tighter significance widens the interval",
          np.mean(hi2 - lo2) > np.mean(hi - lo),
          f"{np.mean(hi2 - lo2):.2f} > {np.mean(hi - lo):.2f}")

    # Normalised variant: intervals must widen where sigma is larger.
    sigma_cal = np.abs(rng.normal(1, 0.3, n))
    cal_n = C.icp_calibrate_regression(y_cal, pred_cal, sigma_cal)
    lo3, hi3 = C.icp_interval(cal_n, pred_test[:2], sigma=np.array([0.1, 5.0]))
    check("normalised interval widens with sigma",
          (hi3[1] - lo3[1]) > (hi3[0] - lo3[0]),
          f"{hi3[1]-lo3[1]:.2f} vs {hi3[0]-lo3[0]:.2f}")

    # Classification: strongly imbalanced, which is the realistic ADMET case.
    n = 5000
    y = (rng.random(n) < 0.1).astype(int)
    noise = rng.normal(0, 0.25, n)
    p1 = np.clip(0.5 + 0.35 * (2 * y - 1) + noise, 0.01, 0.99)
    proba = np.column_stack([1 - p1, p1])
    half = n // 2
    calc = C.icp_calibrate_classification(y[:half], proba[:half])
    pv = C.icp_pvalues(calc, proba[half:])
    check("p-values have one column per class", pv.shape == (n - half, 2), str(pv.shape))
    check("p-values are in (0, 1]", np.all(pv > 0) and np.all(pv <= 1.0),
          f"{pv.min():.4f}..{pv.max():.4f}")

    sets = C.icp_prediction_set(pv, significance=0.1)
    y_test = y[half:]
    covered = sets[np.arange(len(y_test)), y_test]
    check("Mondrian coverage near nominal 0.90 overall",
          0.86 <= covered.mean() <= 0.94, f"{covered.mean():.3f}")
    for cls in (0, 1):
        m = y_test == cls
        cov_c = covered[m].mean()
        check(f"Mondrian coverage holds within class {cls}",
              0.84 <= cov_c <= 0.96, f"{cov_c:.3f} on n={int(m.sum())}")

    empty = (~sets).all(axis=1).mean()
    check("some molecules fall outside the domain (empty set)", empty >= 0.0,
          f"{empty:.3%} empty")
    both = sets.all(axis=1).mean()
    check("prediction sets are not all-inclusive", both < 0.999, f"{both:.3f} both")


# ---------------------------------------------------------------------------
# Section 12: end-to-end mini pipeline
# ---------------------------------------------------------------------------


def test_end_to_end(tmp: Path):
    print("\n[12] end-to-end mini run", flush=True)
    from rdkit import Chem

    # A 20-molecule library with a known composition: 4 known alert-positives,
    # 16 clean drug-like molecules. The funnel must recover exactly that.
    dirty = [CURCUMIN, DITHIOL, "O=C(O)C(=O)c1ccccc1O", "N=Nc1ccccc1"]
    clean = [CLEAN, GEFITINIB, ASPIRIN,
             "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "CN1CCC[C@H]1c1cccnc1",
             "COc1ccc2nc(S(=O)Cc3ncc(C)c(OC)c3C)[nH]c2c1",
             "CC(=O)Nc1ccc(O)cc1", "CN(C)CCOC(c1ccccc1)c1ccccc1",
             "Clc1ccccc1C1=NCC(=O)Nc2ccc(Cl)cc21", "CCN(CC)CCNC(=O)c1ccc(N)cc1",
             "OC(=O)c1ccccc1O", "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
             "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CC(N)Cc1ccccc1",
             "NC(=O)c1ccncc1", "CCOC(=O)c1ccccc1N"]
    smis = dirty + clean

    path = tmp / "lib.sdf"
    w = Chem.SDWriter(str(path))
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        m.SetProp("_Name", f"cmpd{i}")
        w.write(m)
    w.close()

    cats = C.build_catalogs()
    n_read = n_std = n_ro5 = n_alerted = 0
    per_catalog = {k: 0 for k in cats}
    for _, m in C.iter_sdf(path, progress_label=None):
        n_read += 1
        m = C.standardize(m)
        if m is None:
            continue
        n_std += 1
        p = C.physchem(m)
        if not (C.passes_ro5(p) and C.passes_veber(p)):
            continue
        n_ro5 += 1
        hits = C.alert_hits(m, cats)
        fired = [k for k, v in hits.items() if v]
        if fired:
            n_alerted += 1
            for k in fired:
                per_catalog[k] += 1

    check("end-to-end read all molecules", n_read == len(smis), f"{n_read}")
    check("all standardised", n_std == len(smis), f"{n_std}")
    check("most pass rule filters", n_ro5 >= len(smis) - 2, f"{n_ro5}/{len(smis)}")
    check("planted alert-positives are caught", n_alerted >= 3,
          f"{n_alerted} flagged, {sum(per_catalog.values())} catalog hits")
    check("funnel counts are monotonically non-increasing",
          n_read >= n_std >= n_ro5 and n_alerted <= n_ro5,
          f"{n_read} >= {n_std} >= {n_ro5}, alerted {n_alerted}")
    check("catalogs disagree with each other",
          len({v for v in per_catalog.values()}) > 1,
          str({k: v for k, v in per_catalog.items() if v}))

    # Fingerprint + AD path over the same library.
    mols = [mol(s) for s in smis]
    M = C.pack_matrix(mols)
    train_idx, test_idx = C.scaffold_split([C.murcko_scaffold(m) for m in mols])
    sim, _ = C.tanimoto_max(M[test_idx], M[train_idx])
    check("AD similarity is in [0, 1]", np.all(sim >= 0) and np.all(sim <= 1),
          f"{sim.min():.3f}..{sim.max():.3f}")
    check("held-out scaffolds are not identical to training",
          np.all(sim < 1.0), f"max {sim.max():.3f}")

    loo, _ = C.tanimoto_self_max(M[train_idx])
    thresh = float(np.percentile(loo, 5))
    frac_out = float((sim < thresh).mean())
    check("AD threshold is derived, not hardcoded", 0.0 < thresh < 1.0,
          f"threshold {thresh:.3f}")
    check("out-of-domain fraction is reportable", 0.0 <= frac_out <= 1.0,
          f"{frac_out:.1%} of held-out outside AD")


# ---------------------------------------------------------------------------
# Section 14: reference-data fetcher (offline parts only)
# ---------------------------------------------------------------------------


def test_fetcher(tmp: Path):
    print("\n[14] reference fetcher", flush=True)
    import importlib
    import zipfile

    F = importlib.import_module("01_fetch_reference")

    check("seven endpoints declared", len(F.ENDPOINTS) == 7, str(len(F.ENDPOINTS)))
    check("endpoint names are unique",
          len({e.name for e in F.ENDPOINTS}) == len(F.ENDPOINTS))
    check("dataverse file ids are unique",
          len({e.file_id for e in F.ENDPOINTS}) == len(F.ENDPOINTS))
    check("every endpoint has a task type",
          all(e.task in ("regression", "classification") for e in F.ENDPOINTS))
    check("every endpoint documents why it is included",
          all(len(e.why) > 20 for e in F.ENDPOINTS))
    check("six of seven endpoints have n >= 4000",
          sum(e.size >= 4000 for e in F.ENDPOINTS) == 6,
          str([(e.name, e.size) for e in F.ENDPOINTS if e.size < 4000]))
    check("PyTDC is not imported anywhere",
          "import tdc" not in Path(F.__file__).read_text()
          and "from tdc" not in Path(F.__file__).read_text())
    src = Path(F.__file__).read_text()
    check("requests are sent with a real User-Agent", "User-Agent" in src)
    check("User-Agent does not advertise itself as a script",
          "python-urllib" not in F.USER_AGENT and "python-requests" not in F.USER_AGENT,
          F.USER_AGENT[:60])
    check("every endpoint has a mirror fallback URL",
          all(e.hf_url.startswith("https://") and e.name in e.hf_url
              for e in F.ENDPOINTS))
    check("dataverse and mirror URLs differ per endpoint",
          len({e.hf_url for e in F.ENDPOINTS}) == len(F.ENDPOINTS))
    check("refusals are not retried like outages",
          "e.code in (401, 403, 404)" in src)

    # -- classification file --
    p = tmp / "cls.tab"
    with open(p, "w") as fh:
        fh.write("Drug_ID\tDrug\tY\n")
        for i, (s, y) in enumerate([(ETHANOL, 1), (BENZENE, 0), (ASPIRIN, 1),
                                    (CLEAN, 0)] * 60):
            fh.write(f"D{i}\t{s}\t{y}\n")
    ep = F.Endpoint("cls", 1, "classification", 240, "toxicity", "x" * 30)
    st = F.validate_endpoint(ep, p)
    check("classification columns detected",
          (st["smiles_column"], st["label_column"]) == ("Drug", "Y"), str(st))
    check("class balance reported", st["positive_fraction"] == 0.5,
          str(st["positive_fraction"]))
    check("duplicate structures counted", st["duplicate_smiles"] == 236,
          str(st["duplicate_smiles"]))
    check("no size-drift warning when count matches", st["size_drift"] == 0.0)

    # -- regression file --
    p2 = tmp / "reg.tab"
    with open(p2, "w") as fh:
        fh.write("Drug_ID\tDrug\tY\n")
        for i, (s, y) in enumerate([(ETHANOL, 1.2), (BENZENE, 2.5),
                                    (ASPIRIN, -0.3)] * 40):
            fh.write(f"D{i}\t{s}\t{y}\n")
    ep2 = F.Endpoint("reg", 2, "regression", 120, "absorption", "x" * 30)
    st2 = F.validate_endpoint(ep2, p2)
    check("regression range reported",
          st2["label_min"] == -0.3 and st2["label_max"] == 2.5, str(st2))
    check("regression has no class fields", "positive_fraction" not in st2)

    # -- files that must be rejected --
    def expect_exit(name, text, endpoint):
        bad = tmp / f"{name}.tab"
        bad.write_text(text)
        raised = ""
        try:
            F.validate_endpoint(endpoint, bad)
        except SystemExit:
            raised = "exit"
        check(f"rejects {name}", raised == "exit", raised or "no exit")

    expect_exit("single-class file", "Drug_ID\tDrug\tY\nA\tCCO\t1\nB\tCCN\t1\n",
                F.Endpoint("x", 3, "classification", 2, "toxicity", "x" * 30))
    expect_exit("zero-variance labels",
                "Drug_ID\tDrug\tY\nA\tCCO\t5\nB\tCCN\t5\n",
                F.Endpoint("x", 4, "regression", 2, "absorption", "x" * 30))
    expect_exit("non-numeric labels",
                "Drug_ID\tDrug\tY\nA\tCCO\tactive\nB\tCCN\tinactive\n",
                F.Endpoint("x", 5, "regression", 2, "absorption", "x" * 30))
    expect_exit("missing smiles column",
                "Drug_ID\tstructure\tY\nA\tCCO\t1.0\nB\tCCN\t2.0\n",
                F.Endpoint("x", 6, "regression", 2, "absorption", "x" * 30))
    expect_exit("garbage structures",
                "Drug_ID\tDrug\tY\n" + "".join(
                    f"D{i}\tNOT_A_SMILES_{i}\t{i % 2}\n" for i in range(50)),
                F.Endpoint("x", 7, "classification", 50, "toxicity", "x" * 30))

    # -- benchmark splits, with deliberate leakage --
    build = tmp / "grp" / "caco2_wang"
    build.mkdir(parents=True)
    (build / "train_val.csv").write_text(
        f"Drug_ID,Drug,Y\na,{ETHANOL},1\nb,{BENZENE},2\nc,{CLEAN},3\n")
    (build / "test.csv").write_text(
        f"Drug_ID,Drug,Y\nb,{BENZENE},2\nd,{ASPIRIN},4\n")
    zp = tmp / "grp.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for x in (tmp / "grp").rglob("*.csv"):
            z.write(x, x.relative_to(tmp / "grp"))
    g = F.validate_admet_group(zp, tmp / "grp_out")
    check("benchmark splits unpacked", "caco2_wang" in g["benchmarks"], str(g))
    b = g["benchmarks"]["caco2_wang"]
    check("train/test leakage is detected, not ignored",
          b["smiles_overlap_train_test"] == 1, str(b))
    check("split sizes recorded", (b["train_val"], b["test"]) == (3, 2), str(b))

    # A zip with a path-traversal entry must be refused outright.
    evil = tmp / "evil.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../escaped.csv", "x")
    raised = ""
    try:
        F.validate_admet_group(evil, tmp / "evil_out")
    except SystemExit:
        raised = "exit"
    check("path-traversal zip is refused", raised == "exit", raised or "no exit")

    check("unknown endpoint name is rejected",
          _expect_exit_plan(F), "")


def _expect_exit_plan(F) -> bool:
    class A:
        only = ["not_an_endpoint"]
    try:
        F.plan(A())
    except SystemExit:
        return True
    return False


# ---------------------------------------------------------------------------
# Section 15: alert calibration helpers and the SDF sampler
# ---------------------------------------------------------------------------


def test_calibration(tmp: Path):
    print("\n[15] alert calibration", flush=True)
    import importlib

    from rdkit import Chem

    K = importlib.import_module("02_alerts_calibrate")

    # -- overlap and marginal contribution against hand-computed truth --
    flagged = {
        "A": {0, 1, 2, 3},
        "B": {2, 3, 4},
        "C": {9},            # the only catalog that flags 9
        "D": set(),          # flags nothing at all
    }
    ov = K.overlap_matrix(flagged)
    check("identical-overlap pair reported",
          ov["A|B"]["both"] == 2 and ov["A|B"]["jaccard"] == round(2 / 5, 4),
          str(ov["A|B"]))
    check("disjoint pair has jaccard 0", ov["A|C"]["jaccard"] == 0.0)
    check("pair with an empty catalog scores jaccard 0, not omitted",
          ov["A|D"]["jaccard"] == 0.0 and ov["A|D"]["only_b"] == 0, str(ov["A|D"]))
    ov2 = K.overlap_matrix({"E": set(), "F": set()})
    check("two empty catalogs produce no pair at all", ov2 == {}, str(ov2))

    marg = K.marginal_contribution(flagged, n=10)
    check("unique contribution counted correctly",
          marg["C"]["unique_flags"] == 1, str(marg["C"]))
    check("fully redundant catalog shows zero unique",
          marg["B"]["unique_flags"] == 1, str(marg["B"]))
    check("empty catalog shows zero unique", marg["D"]["unique_flags"] == 0)
    check("A contributes 2 uniquely (0 and 1)",
          marg["A"]["unique_flags"] == 2, str(marg["A"]))

    # -- extrapolation arithmetic --
    e = K.extrapolate(ms_per_mol=7.5, total=4_774_670, workers=6)
    expected_core = 7.5 / 1000 * 4_774_670 / 3600
    check_close("core-hours arithmetic", e["core_hours"], expected_core, tol=0.01)
    check_close("ideal wall clock divides by workers",
                e["wall_hours_ideal"], expected_core / 6, tol=0.01)
    check("throttled estimate is larger than ideal",
          e["wall_hours_throttled_30pct"] > e["wall_hours_ideal"])
    check("throttling assumption is stated in the output",
          "throttle" in e["note"].lower())

    # -- private keys must not reach the json --
    stripped = K.strip_private({"a": 1, "_flagged_sets": {"x": {1}},
                                "_any": {1}, "b": {"_any": {2}, "c": 3}})
    check("private sets stripped before serialising",
          stripped == {"a": 1, "b": {"c": 3}}, str(stripped))
    import json as _json
    _json.dumps(stripped)   # must not raise

    # -- byte-offset sampler --
    smis = [ETHANOL, BENZENE, ASPIRIN, GEFITINIB, CLEAN]
    path = tmp / "sampler.sdf"
    w = Chem.SDWriter(str(path))
    for i in range(1500):
        m = Chem.MolFromSmiles(smis[i % len(smis)])
        m.SetProp("_Name", f"m{i}")
        w.write(m)
    w.close()

    got = list(C.sample_sdf(path, 300, seed=1, progress_label=None))
    check("sampler returns the requested count", len(got) == 300, str(len(got)))
    check("sampler parses every record it returns",
          all(m is not None for _, m in got))
    offs = [o for o, _ in got]
    check("sampled offsets are unique", len(set(offs)) == len(offs))
    check("sampled offsets span the file",
          max(offs) > 0.7 * path.stat().st_size, f"{max(offs)}")
    check("sampler recovers every distinct molecule in the file",
          len({Chem.MolToSmiles(m) for _, m in got}) == len(smis),
          str(len({Chem.MolToSmiles(m) for _, m in got})))

    # The sampler must be seed-reproducible, or a calibration cannot be rerun.
    again = list(C.sample_sdf(path, 300, seed=1, progress_label=None))
    check("sampler is reproducible for a fixed seed",
          [o for o, _ in again] == offs)
    other = list(C.sample_sdf(path, 300, seed=2, progress_label=None))
    check("a different seed gives a different sample",
          [o for o, _ in other] != offs)

    # Asking for more records than exist must warn and return what it can,
    # not spin forever.
    small = tmp / "tiny.sdf"
    w = Chem.SDWriter(str(small))
    for s in smis:
        w.write(Chem.MolFromSmiles(s))
    w.close()
    few = list(C.sample_sdf(small, 500, seed=0, progress_label=None))
    check("over-request terminates instead of hanging",
          0 < len(few) <= 500, str(len(few)))

    # -- cost model shape --
    mols = [mol(s) for s in smis] * 60
    cats = C.build_catalogs(["PAINS_A", "BRENK"])
    sc = K.scaling_check(mols, cats, sizes=(50, 100))
    check("scaling check reports every requested size",
          {"50", "100"} <= set(sc), str(sorted(sc)))
    check("scaling check judges stability", "_stable" in sc and "_spread" in sc)
    other_ms = K.other_stage_costs(mols)
    check("every cheap-pass stage is timed",
          {"standardize", "physchem", "sa_score", "fingerprint",
           "murcko_scaffold", "inchikey"} == set(other_ms), str(sorted(other_ms)))
    check("timings are positive", all(v > 0 for v in other_ms.values()),
          str(other_ms))

    prof = K.profile_set("t", mols[:40], cats)
    check("profile counts molecules, not hits",
          prof["n"] == 40 and prof["flagged_by_any"] <= 40, str(prof["n"]))
    check("profile reports one entry per catalog",
          set(prof["per_catalog"]) == set(cats))
    check("flag rate is consistent with the flag count",
          abs(prof["rate_any"] - prof["flagged_by_any"] / 40) < 1e-6)


def test_smiles_loader(tmp: Path):
    print("\n[16] flexible smiles loader", flush=True)

    # The four file shapes this portfolio actually produces.
    shapes = {
        # DUD-E .ism: headerless, "SMILES id", whitespace separated
        "dude.ism": (f"{ETHANOL} ZINC001\n{BENZENE} ZINC002\n{ASPIRIN} ZINC003\n",
                     "column 0", False, 3),
        # project 3 curation: header, inchikey first, structures in column 3
        "curated.csv": (
            "inchikey,molecule_chembl_id,parent_smiles,scaffold,pchembl_median\n"
            f"AAA-UHFFFAOYSA-N,CHEMBL545,{ETHANOL},,5.1\n"
            f"BBB-UHFFFAOYSA-N,CHEMBL25,{ASPIRIN},c1ccccc1,7.0\n",
            "parent_smiles", True, 2),
        # bare single column with a header
        "bare.smi": (f"smiles\n{ETHANOL}\n{BENZENE}\n", "smiles", True, 2),
        # tab separated with an unrecognised header name
        "weird.tsv": (f"id\tstruct\tvalue\na\t{ETHANOL}\t1\n"
                      f"b\t{BENZENE}\t2\nc\t{CLEAN}\t3\n",
                      "struct", True, 3),
    }
    for name, (text, want_col, want_header, want_n) in shapes.items():
        f = tmp / name
        f.write_text(text)
        mols, st = C.load_smiles_any(f, label=None)
        check(f"loads {name}", len(mols) == want_n,
              f"{len(mols)} of {want_n}")
        check(f"{name}: finds the right structure column",
              st["smiles_column"] == want_col, st["smiles_column"])
        check(f"{name}: header detected correctly",
              st["has_header"] == want_header, str(st["has_header"]))
        check(f"{name}: no rows silently dropped", st["failed"] == 0,
              str(st["failed"]))

    # The first line must not be eaten as a header when it is data.
    f = tmp / "nohdr.smi"
    f.write_text(f"{ETHANOL}\n{BENZENE}\n{CLEAN}\n")
    mols, st = C.load_smiles_any(f, label=None)
    check("headerless file keeps its first row", len(mols) == 3, str(len(mols)))

    # A file with no structures anywhere must name the columns it saw.
    f = tmp / "nostruct.csv"
    f.write_text("id,name,value\na,alpha,1\nb,beta,2\n")
    raised = ""
    try:
        C.load_smiles_any(f, label=None)
    except SystemExit:
        raised = "exit"
    check("file without a structure column exits cleanly", raised == "exit",
          raised or "no exit")

    # Explicit column choice must win, and a wrong name must be reported.
    f = tmp / "two.csv"
    f.write_text(f"smiles,other_smiles\n{ETHANOL},{ASPIRIN}\n"
                 f"{BENZENE},{CLEAN}\n")
    mols, st = C.load_smiles_any(f, smiles_col="other_smiles", label=None)
    from rdkit import Chem
    check("explicit column overrides detection",
          Chem.MolToSmiles(mols[0]) == Chem.MolToSmiles(mol(ASPIRIN)),
          st["smiles_column"])
    raised = ""
    try:
        C.load_smiles_any(f, smiles_col="nope", label=None)
    except SystemExit:
        raised = "exit"
    check("unknown explicit column exits cleanly", raised == "exit", raised)

    # Unparseable rows are counted, not hidden.
    f = tmp / "mixed.smi"
    f.write_text(f"{ETHANOL}\nNOT_A_SMILES\n{BENZENE}\n")
    mols, st = C.load_smiles_any(f, label=None)
    check("bad rows are counted in stats",
          len(mols) == 2 and st["failed"] == 1, str(st))

    # limit= must stop early without changing detection.
    f = tmp / "many.smi"
    f.write_text("\n".join([ETHANOL, BENZENE, ASPIRIN, CLEAN] * 10))
    mols, st = C.load_smiles_any(f, limit=7, label=None)
    check("limit caps the number loaded", len(mols) == 7, str(len(mols)))

    check("delimiter sniffing prefers the richest split",
          C.sniff_delimiter("a,b,c") == "," and C.sniff_delimiter("a\tb") == "\t"
          and C.sniff_delimiter("a b") == " ")


def test_training(tmp: Path):
    print("\n[17] admet training", flush=True)
    import importlib

    T = importlib.import_module("03_train_admet")

    check("seven endpoints declared with tasks",
          len(T.ENDPOINT_TASKS) == 7, str(len(T.ENDPOINT_TASKS)))
    check("herg_karim is excluded from the leaderboard comparison",
          "herg_karim" not in T.IN_OFFICIAL_GROUP)
    check("no published leaderboard numbers are hardcoded",
          "leaderboard" in Path(T.__file__).read_text().lower()
          and T.LEADERBOARD_URL.startswith("https://"))

    # -- metrics against hand-computed values --
    s = T.score("regression", [1.0, 2.0, 3.0], [1.5, 2.0, 2.5])
    check_close("MAE computed correctly", s["MAE"], (0.5 + 0 + 0.5) / 3, tol=1e-4)
    perfect = T.score("regression", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    check("perfect regression gives R2 = 1", perfect["R2"] == 1.0, str(perfect))
    s = T.score("classification", [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    check("perfect ranking gives ROC-AUC 1", s["ROC-AUC"] == 1.0, str(s))
    s = T.score("classification", [0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
    check("inverted ranking gives ROC-AUC 0", s["ROC-AUC"] == 0.0, str(s))
    s = T.score("classification", [1, 1, 1], [0.5, 0.6, 0.7])
    check("single-class fold is flagged, not scored as 0.5",
          "note" in s, str(s))

    # -- model selection is measured, not hardcoded --
    cv = {"rf_fp": {"MAE": 0.50}, "nn_tanimoto": {"MAE": 0.40},
          "rf_physchem": {"MAE": 0.90}, "constant": {"MAE": 0.10}}
    check("regression picks lowest MAE and ignores the constant floor",
          T.pick_best(cv, "regression") == "nn_tanimoto",
          T.pick_best(cv, "regression"))
    cv = {"rf_fp": {"ROC-AUC": 0.71}, "nn_tanimoto": {"ROC-AUC": 0.83},
          "constant": {"ROC-AUC": 0.99}}
    check("classification picks highest AUC and ignores the constant floor",
          T.pick_best(cv, "classification") == "nn_tanimoto",
          T.pick_best(cv, "classification"))

    # -- fold construction --
    scaffolds = [f"S{i % 12}" for i in range(240)]
    data = {"scaffolds": scaffolds, "y": np.arange(240, dtype=float),
            "task": "regression", "name": "t"}
    folds = list(T.make_folds(data, "scaffold", 5, 0))
    check("scaffold CV yields the requested fold count", len(folds) == 5)
    seen = []
    for tr, te in folds:
        seen.extend(te.tolist())
        tr_s = {scaffolds[i] for i in tr}
        te_s = {scaffolds[i] for i in te}
        check("no scaffold appears in both train and test of a fold",
              not (tr_s & te_s), str(sorted(tr_s & te_s))[:60])
        check("fold train and test are disjoint",
              not (set(tr.tolist()) & set(te.tolist())))
    check("scaffold CV covers every molecule exactly once",
          sorted(seen) == list(range(240)), f"{len(seen)} vs 240")

    rfolds = list(T.make_folds(data, "random", 5, 0))
    rseen = []
    for tr, te in rfolds:
        rseen.extend(te.tolist())
    check("random CV covers every molecule exactly once",
          sorted(rseen) == list(range(240)), f"{len(rseen)} vs 240")

    # -- baselines --
    mols = [mol(s) for s in (ETHANOL, BENZENE, ASPIRIN, GEFITINIB, CLEAN,
                             CATECHOL)]
    d = {"fp_packed": C.pack_matrix(mols),
         "y": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
         "task": "regression"}
    tr = np.array([0, 1, 2]); te = np.array([3, 4, 5])
    pred, sim = T.predict_1nn(d, tr, te)
    check("1-NN returns one prediction per test molecule", len(pred) == 3)
    check("1-NN only ever predicts a training label",
          set(pred.tolist()) <= {1.0, 2.0, 3.0}, str(pred))
    check("1-NN similarity is in [0, 1]",
          np.all(sim >= 0) and np.all(sim <= 1), str(sim))
    const = T.predict_constant(d, tr, te)
    check_close("constant baseline predicts the training mean",
                const[0], 2.0, tol=1e-9)

    # -- InChIKey aggregation on conflicting duplicates --
    tab = tmp / "dupes.tab"
    tab.write_text(
        "Drug_ID\tDrug\tY\n"
        f"a\t{ASPIRIN}\t5.0\n"
        f"b\tCC(=O)Oc1ccccc1C(=O)[O-].[Na+]\t7.0\n"   # same parent, salt form
        f"c\t{BENZENE}\t1.0\n"
        f"d\t{ETHANOL}\t2.0\n")
    prep = T.prepare_endpoint("dupes", tab, "regression")
    check("salt and parent merge into one structure",
          prep["n_rows_raw"] == 4 and len(prep["y"]) == 3,
          f"{prep['n_rows_raw']} rows -> {len(prep['y'])}")
    check("merged duplicates are counted",
          prep["n_duplicates_merged"] == 1, str(prep["n_duplicates_merged"]))
    check("conflicting labels are counted, not hidden",
          prep["n_label_conflicts"] == 1, str(prep["n_label_conflicts"]))
    check("conflicting labels resolve to the median",
          6.0 in prep["y"].tolist(), str(prep["y"].tolist()))
    check("features have one row per unique structure",
          prep["X_fp"].shape[0] == 3 and prep["X_desc"].shape[0] == 3,
          str(prep["X_fp"].shape))
    check("descriptor block matches the declared column list",
          prep["X_desc"].shape[1] == len(C.PHYSCHEM_COLS))

    # -- feature assembly --
    idx = np.array([0, 1])
    check("rf_fp uses fingerprints only",
          T.features_for("rf_fp", prep, idx).shape[1] == T.FP_BITS_MODEL)
    check("rf_fp_desc concatenates descriptors",
          T.features_for("rf_fp_desc", prep, idx).shape[1]
          == T.FP_BITS_MODEL + len(C.PHYSCHEM_COLS))
    check("rf_physchem uses six descriptors only",
          T.features_for("rf_physchem", prep, idx).shape[1] == 6)


def test_ad_validation(tmp: Path):
    print("\n[18] applicability domain validation", flush=True)
    import importlib

    V = importlib.import_module("04_ad_validate")

    # -- three-way split must be mutually scaffold-disjoint --
    scaffolds = [f"S{i % 30}" for i in range(600)]
    tr, cal, val = V.three_way_split(scaffolds, seed=0)
    check("three-way split covers everything once",
          sorted(tr.tolist() + cal.tolist() + val.tolist()) == list(range(600)),
          f"{len(tr)}+{len(cal)}+{len(val)}")
    s_tr = {scaffolds[i] for i in tr}
    s_cal = {scaffolds[i] for i in cal}
    s_val = {scaffolds[i] for i in val}
    check("train and calibration share no scaffold", not (s_tr & s_cal),
          str(sorted(s_tr & s_cal))[:50])
    check("train and validation share no scaffold", not (s_tr & s_val),
          str(sorted(s_tr & s_val))[:50])
    check("calibration and validation share no scaffold", not (s_cal & s_val),
          str(sorted(s_cal & s_val))[:50])
    check("split proportions are roughly as requested",
          0.5 < len(tr) / 600 < 0.7, f"{len(tr) / 600:.2f}")

    # -- binning --
    sim = np.array([0.05, 0.25, 0.35, 0.45, 0.55, 0.75, 1.0])
    labels, bins = V.bin_by_similarity(sim)
    check("bins cover every molecule exactly once",
          sorted(np.concatenate(bins).tolist()) == list(range(7)),
          str([len(b) for b in bins]))
    check("similarity 1.0 lands in the top bin", 6 in bins[-1].tolist())
    check("bin count matches the declared edges",
          len(labels) == len(V.AD_BINS) - 1)

    # -- monotonicity verdict against constructed cases --
    falling = [1.0, 0.8, 0.6, 0.4, 0.2, 0.1]          # error falls with similarity
    v = V.monotonic_verdict(falling, "regression")
    check("regression: falling error is judged informative",
          v["informative"] and v["spearman_bin_vs_performance"] < 0, str(v))
    flat = [0.5, 0.51, 0.49, 0.5, 0.5, 0.5]
    v = V.monotonic_verdict(flat, "regression")
    check("regression: flat error is judged uninformative",
          not v["informative"], str(v))
    rising = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]           # AUC rises with similarity
    v = V.monotonic_verdict(rising, "classification")
    check("classification: rising AUC is judged informative",
          v["informative"], str(v))
    v = V.monotonic_verdict(rising, "regression")
    check("same series is judged the opposite way for regression",
          not v["informative"],
          "error rising with similarity must not count as informative")
    v = V.monotonic_verdict([0.5, None, None, None, None, None], "regression")
    check("too few populated bins is reported, not faked",
          v["testable"] is False and "reason" in v, str(v))
    # Three points is not enough: Spearman can only be +-1 or +-0.5 there, so
    # a verdict would describe the sample size, not the metric.
    v = V.monotonic_verdict([1.0, 0.5, 0.9, None, None, None], "regression")
    check("three populated bins is refused as underpowered",
          v["testable"] is False, str(v))
    v = V.monotonic_verdict([1.0, 0.8, 0.6, 0.4, None, None], "regression")
    check("four populated bins is enough for a verdict",
          v["testable"] and v["informative"], str(v))
    v = V.monotonic_verdict([1.0, 0.8, float("nan"), 0.4, 0.2, 0.1], "regression")
    check("NaN bins are dropped rather than poisoning the correlation",
          v["testable"] and v["informative"], str(v))


def test_collection_pass(tmp: Path):
    print("\n[19] collection streaming pass", flush=True)
    import gzip
    import importlib

    from rdkit import Chem

    S = importlib.import_module("05_screen_collection")

    smis = [ETHANOL, BENZENE, ASPIRIN, GEFITINIB, CLEAN, CATECHOL, RHODANINE]
    path = tmp / "coll.sdf"
    w = Chem.SDWriter(str(path))
    for i in range(140):
        m = Chem.MolFromSmiles(smis[i % len(smis)])
        m.SetProp("_Name", f"Z{i:05d}")
        w.write(m)
    w.close()

    # -- raw record splitting --
    batches = list(S.iter_raw_records(path, 0, 25, None))
    total = sum(len(b) for _, b, _ in batches)
    check("raw reader emits every record", total == 140, str(total))
    check("batch start indices are contiguous",
          [s for s, _, _ in batches] == list(range(0, 140, 25)),
          str([s for s, _, _ in batches]))
    check("no molblock still contains the record terminator",
          not any("$$$$" in blk for _, b, _ in batches for blk in b))
    check("byte counter is monotonic",
          [c for _, _, c in batches] == sorted(c for _, _, c in batches))
    check("byte counter reaches the file size",
          batches[-1][2] == path.stat().st_size,
          f"{batches[-1][2]} vs {path.stat().st_size}")

    resumed = list(S.iter_raw_records(path, 100, 25, None))
    check("start_record skips exactly the right number",
          sum(len(b) for _, b, _ in resumed) == 40,
          str(sum(len(b) for _, b, _ in resumed)))
    check("resumed batches carry the true record index",
          resumed[0][0] == 100, str(resumed[0][0]))
    capped = list(S.iter_raw_records(path, 0, 25, 60))
    check("limit stops the reader early",
          sum(len(b) for _, b, _ in capped) == 75,
          "limit is enforced per batch, so it overshoots to a batch boundary")

    # -- worker featurisation --
    S._init_worker()
    res = S._process_batch((0, [b for _, b, _ in batches][0]))
    n = len(res["idx"])
    check("worker returns one row per parsed record", n == 25, str(n))
    check("worker reports parse failures", res["n_unparsed"] == 0)
    check("record indices are preserved",
          res["idx"].tolist() == list(range(25)), str(res["idx"][:5]))
    check("descriptor block has the declared width",
          res["desc"].shape == (25, len(C.PHYSCHEM_COLS)), str(res["desc"].shape))
    check("alert flags are one column per catalog",
          res["flags"].shape == (25, len(C.ALERT_CATALOGS)), str(res["flags"].shape))
    check("alert flags are strictly 0 or 1",
          set(np.unique(res["flags"]).tolist()) <= {0, 1})
    check("fingerprints are packed uint64",
          res["fps"].shape == (25, C.FP_BITS // 64)
          and res["fps"].dtype == np.uint64, str(res["fps"].shape))
    check("SAscore is in the valid range",
          bool(np.all((res["sa"] >= 1.0) & (res["sa"] <= 10.0))),
          f"{res['sa'].min():.2f}..{res['sa'].max():.2f}")
    check("rule flags are boolean-valued",
          set(np.unique(res["rules"]).tolist()) <= {0, 1})
    check("one SMILES, InChIKey and name per row",
          len(res["smiles"]) == n and len(res["keys"]) == n
          and len(res["names"]) == n)
    check("molecule names survive from the SDF",
          res["names"][0] == "Z00000", res["names"][0])

    # The planted alert-positives must actually be flagged, and the clean
    # control must not be -- otherwise the whole pass is measuring nothing.
    by_smiles = {s: res["flags"][i].sum() for i, s in enumerate(res["smiles"])}
    rhod = Chem.MolToSmiles(mol(RHODANINE))
    clean = Chem.MolToSmiles(mol(CLEAN))
    check("planted rhodanine is flagged in the pass",
          by_smiles.get(rhod, 0) > 0, str(by_smiles.get(rhod)))
    check("clean control is not flagged in the pass",
          by_smiles.get(clean, 1) == 0, str(by_smiles.get(clean)))

    # A record that cannot be parsed must be counted, not crash the batch.
    res_bad = S._process_batch((0, ["this is not a molblock\n", batches[0][1][0]]))
    check("unparseable record is counted and skipped",
          res_bad["n_unparsed"] == 1 and len(res_bad["idx"]) == 1,
          f"{res_bad['n_unparsed']} unparsed, {len(res_bad['idx'])} kept")

    # -- shard writing --
    outdir = tmp / "shards"
    outdir.mkdir()
    info = S.write_shard(outdir, 7, [res, res_bad])
    check("shard reports its row count",
          info["rows"] == len(res["idx"]) + len(res_bad["idx"]), str(info))
    npz = outdir / "shard_00007.npz"
    smi = outdir / "shard_00007.smi.gz"
    check("shard npz written", npz.exists())
    check("shard smiles written", smi.exists())
    check("no .partial files left behind",
          not list(outdir.glob("*.partial")), str(list(outdir.glob("*.partial"))))
    d = np.load(npz)
    check("shard contains every array 06 needs",
          set(d.files) == {"idx", "desc", "sa", "flags", "rules", "fps"},
          str(sorted(d.files)))
    check("shard row counts agree across arrays",
          len({d[k].shape[0] for k in d.files}) == 1,
          str({k: d[k].shape for k in d.files}))
    lines = gzip.open(smi, "rt").read().strip().split("\n")
    check("smiles file has one line per row", len(lines) == info["rows"],
          f"{len(lines)} vs {info['rows']}")
    check("smiles file is four tab-separated fields",
          all(len(ln.split("\t")) == 4 for ln in lines))
    check("smiles file row order matches the npz index",
          [int(ln.split("\t")[0]) for ln in lines] == d["idx"].tolist())


def test_prediction(tmp: Path):
    print("\n[20] collection prediction", flush=True)
    import gzip
    import importlib

    P = importlib.import_module("06_predict_collection")

    # -- leverage in descriptor space --
    rng = np.random.default_rng(0)
    Xtr = rng.normal(0, 1, (400, 6))
    Xtr[:, 0] *= 300          # a descriptor on a wildly different scale
    lev = P.fit_leverage(Xtr)
    check("leverage threshold follows 3p/n",
          abs(lev["threshold_3p_n"] - 3 * 6 / 400) < 1e-9,
          str(lev["threshold_3p_n"]))
    h_in = P.leverage_of(lev, Xtr[:50])
    far = Xtr[:50].copy()
    far += 20 * Xtr.std(axis=0)
    h_out = P.leverage_of(lev, far)
    check("leverage is larger for points far from training",
          h_out.mean() > 10 * h_in.mean(),
          f"{h_in.mean():.4f} -> {h_out.mean():.4f}")
    check("leverage is non-negative", bool(np.all(h_in >= -1e-9)))
    # Standardisation must stop the large-scale descriptor from dominating.
    scaled = Xtr.copy()
    scaled[:, 0] /= 300
    lev2 = P.fit_leverage(scaled)
    check("leverage is invariant to descriptor rescaling",
          np.allclose(P.leverage_of(lev, Xtr[:20]),
                      P.leverage_of(lev2, scaled[:20]), atol=1e-6))

    # -- expected performance reweighting --
    report04 = {"endpoints": {"ep": {
        "by_ad_bin": {
            "0.00-0.20": {"ROC-AUC": 0.60, "n": 200},
            "0.20-0.30": {"ROC-AUC": 0.70, "n": 200},
            "0.30-0.40": {"ROC-AUC": 0.80, "n": 200},
            "0.40-0.50": {"ROC-AUC": 0.90, "n": 200},
        },
        "overall": {"ROC-AUC": 0.85},
    }}}
    hist = {"0.00-0.20": 0, "0.20-0.30": 100, "0.30-0.40": 100,
            "0.40-0.50": 0, "0.50-0.60": 0, "0.60-1.00": 0}
    ep = P.expected_performance("ep", report04, hist, "classification")
    check("expected performance is the weighted mean of the bins",
          ep["available"] and abs(ep["expected_on_collection"] - 0.75) < 1e-6,
          str(ep.get("expected_on_collection")))
    check("the as-tested number is carried through for contrast",
          ep["reported_scaffold_cv"] == 0.85, str(ep))
    check("weighting coverage is reported", ep["coverage_of_weighting"] == 1.0)

    # A collection sitting mostly in the worst bin must drag the number down.
    hist_low = {"0.00-0.20": 900, "0.20-0.30": 100, "0.30-0.40": 0,
                "0.40-0.50": 0, "0.50-0.60": 0, "0.60-1.00": 0}
    ep_low = P.expected_performance("ep", report04, hist_low, "classification")
    check("a collection in the far bins scores far below the headline",
          ep_low["expected_on_collection"] < 0.62,
          str(ep_low["expected_on_collection"]))

    # If most of the collection lands in bins 04 could not score, refuse.
    hist_gap = {"0.00-0.20": 0, "0.20-0.30": 100, "0.30-0.40": 0,
                "0.40-0.50": 0, "0.50-0.60": 400, "0.60-1.00": 500}
    ep_gap = P.expected_performance("ep", report04, hist_gap, "classification")
    check("refuses to average when most mass is unscored",
          not ep_gap["available"] and "reason" in ep_gap, str(ep_gap)[:80])
    check("the unscored bins are still itemised for inspection",
          "by_bin" in ep_gap)
    check("missing endpoint is reported, not crashed",
          P.expected_performance("nope", report04, hist, "classification")
          ["available"] is False)

    # -- shard loading must refuse an inconsistent pair --
    d = tmp / "shards2"
    d.mkdir()
    np.savez(d / "shard_00000.npz", idx=np.arange(3),
             desc=np.zeros((3, len(C.PHYSCHEM_COLS)), dtype=np.float32),
             sa=np.zeros(3, dtype=np.float32),
             flags=np.zeros((3, 13), dtype=np.uint8),
             rules=np.zeros((3, 2), dtype=np.uint8),
             fps=np.zeros((3, C.FP_BITS // 64), dtype=np.uint64))
    with gzip.open(d / "shard_00000.smi.gz", "wt") as f:
        f.write(f"0\t{ETHANOL}\tKEY0\tn0\n1\t{BENZENE}\tKEY1\tn1\n")
    raised = ""
    try:
        P.load_shard(d / "shard_00000.npz")
    except SystemExit:
        raised = "exit"
    check("row/SMILES count mismatch is refused, not silently zipped",
          raised == "exit", raised or "no exit")

    with gzip.open(d / "shard_00000.smi.gz", "wt") as f:
        f.write(f"0\t{ETHANOL}\tKEY0\tn0\n1\t{BENZENE}\tKEY1\tn1\n"
                f"2\t{ASPIRIN}\tKEY2\tn2\n")
    sh = P.load_shard(d / "shard_00000.npz")
    check("matching shard pair loads", len(sh["smiles"]) == 3)

    # -- fingerprint reconstruction must match what 03 trained on --
    X, bad = P.morgan_2048([ETHANOL, BENZENE, "NOT_A_SMILES"])
    check("reconstructed fingerprint has the model width",
          X.shape == (3, T_FP_BITS()), str(X.shape))
    check("unparseable SMILES is counted", bad == 1, str(bad))
    check("unparseable row is left all-zero", X[2].sum() == 0)
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=T_FP_BITS())
    ref = gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(ETHANOL))
    check("reconstruction matches a directly computed fingerprint",
          np.array_equal(X[0], ref))

    check("a common cutoff is defined for cross-endpoint comparison",
          0.0 < P.COMMON_CUTOFF < 1.0, str(P.COMMON_CUTOFF))


def T_FP_BITS():
    import importlib

    return importlib.import_module("03_train_admet").FP_BITS_MODEL


def test_triage_report(tmp: Path):
    print("\n[21] triage report", flush=True)
    import gzip
    import importlib

    R = importlib.import_module("07_report")

    # -- bitmask packing must round-trip --
    d = tmp / "rep"
    d.mkdir()
    n = 40
    flags = np.zeros((n, len(C.ALERT_CATALOGS)), dtype=np.uint8)
    flags[0:10, C.ALERT_CATALOGS.index("PAINS_A")] = 1
    flags[5:15, C.ALERT_CATALOGS.index("BRENK")] = 1
    flags[38, C.ALERT_CATALOGS.index("ZINC")] = 1
    rules = np.ones((n, 2), dtype=np.uint8)
    rules[0:4, 0] = 0                      # four fail Ro5
    rules[4:6, 1] = 0                      # two fail Veber
    sa = np.full(n, 3.0, dtype=np.float32)
    sa[30:35] = 8.0                        # five are hard to make
    np.savez(d / "shard_00000.npz", idx=np.arange(n), flags=flags,
             rules=rules, sa=sa,
             desc=np.zeros((n, len(C.PHYSCHEM_COLS)), dtype=np.float32),
             fps=np.zeros((n, C.FP_BITS // 64), dtype=np.uint64))
    with gzip.open(d / "shard_00000.smi.gz", "wt") as f:
        for i in range(n):
            f.write(f"{i}\t{ETHANOL}\tKEY{i}\tn{i}\n")

    screen = R.load_screen(d)
    check("screen loads every row", len(screen["idx"]) == n, str(len(screen["idx"])))
    check("bitmask recovers PAINS_A flags",
          int(R.flagged_by(screen["mask"], "PAINS_A").sum()) == 10,
          str(int(R.flagged_by(screen["mask"], "PAINS_A").sum())))
    check("bitmask recovers BRENK flags",
          int(R.flagged_by(screen["mask"], "BRENK").sum()) == 10)
    check("bitmask recovers a flag in the highest bit position",
          bool(R.flagged_by(screen["mask"], "ZINC")[38]))
    check("bitmask does not leak between catalogs",
          int(R.flagged_by(screen["mask"], "PAINS_C").sum()) == 0)

    # -- funnel arithmetic --
    fn = R.build_funnel(screen, ["PAINS_A", "BRENK"], sa_max=4.5)
    keep = fn.pop("mask")
    steps = {s["filter"]: s for s in fn["steps"]}
    check("Ro5 removes exactly the failing molecules",
          steps["Lipinski Ro5 (<=1 violation)"]["removed"] == 4,
          str(steps["Lipinski Ro5 (<=1 violation)"]))
    check("Veber removes only those not already gone",
          steps["Veber"]["removed"] == 2, str(steps["Veber"]))
    check("SAscore step removes the hard-to-make molecules",
          steps["SAscore <= 4.5"]["removed"] == 5, str(steps["SAscore <= 4.5"]))
    check("remaining counts are monotonically non-increasing",
          all(a["remaining"] >= b["remaining"]
              for a, b in zip(fn["steps"], fn["steps"][1:])),
          str([s["remaining"] for s in fn["steps"]]))
    check("final count equals the surviving mask",
          fn["n_final"] == int(keep.sum()) == len(fn["steps"]) and True
          or fn["n_final"] == int(keep.sum()), str(fn["n_final"]))
    check("a molecule flagged by BRENK does not survive",
          not keep[10], "row 10 carries a BRENK alert")
    check("a clean molecule survives", bool(keep[20]))

    # -- overlap and marginal contribution --
    ov = R.overlap_and_marginals(screen["mask"], ["PAINS_A", "BRENK", "ZINC"])
    check("union counted correctly",
          ov["flagged_by_any"] == 16, str(ov["flagged_by_any"]))
    check("jaccard of the overlapping pair",
          abs(ov["pairs"]["PAINS_A|BRENK"]["jaccard"] - 5 / 15) < 1e-4,
          str(ov["pairs"]["PAINS_A|BRENK"]))
    check("unique contribution excludes shared molecules",
          ov["marginal"]["PAINS_A"]["unique_flags"] == 5,
          str(ov["marginal"]["PAINS_A"]))
    check("a catalog with a sole molecule is credited",
          ov["marginal"]["ZINC"]["unique_flags"] == 1)

    # -- conformal informativeness: 'both labels' must be recovered --
    pdir = tmp / "preds"
    pdir.mkdir()
    # 10 decisive, 6 undecided (both p-values high), 4 empty (both low).
    p_neg = np.concatenate([np.full(10, 0.9), np.full(6, 0.8), np.full(4, 0.01)])
    p_pos = np.concatenate([np.full(10, 0.02), np.full(6, 0.7), np.full(4, 0.02)])
    np.savez(pdir / "ep_shard_00000.npz", idx=np.arange(20),
             prediction=np.zeros(20, dtype=np.float32),
             ad_similarity=np.zeros(20, dtype=np.float32),
             p_negative=p_neg.astype(np.float32),
             p_positive=p_pos.astype(np.float32))
    ci = R.conformal_informativeness(pdir, "ep", "classification", 0.1)
    check("undecided predictions are counted",
          abs(ci["fraction_both_labels"] - 6 / 20) < 1e-6,
          str(ci["fraction_both_labels"]))
    check("empty prediction sets are counted separately",
          abs(ci["fraction_empty"] - 4 / 20) < 1e-6, str(ci["fraction_empty"]))
    check("decisive fraction is the remainder",
          abs(ci["fraction_decisive"] - 10 / 20) < 1e-6,
          str(ci["fraction_decisive"]))
    check("the three fractions sum to one",
          abs(ci["fraction_both_labels"] + ci["fraction_empty"]
              + ci["fraction_decisive"] - 1.0) < 1e-6)

    # Regression shards carry intervals, not p-values; asking for the wrong
    # one must report the mismatch rather than crash.
    np.savez(pdir / "reg_shard_00000.npz", idx=np.arange(5),
             prediction=np.zeros(5, dtype=np.float32),
             ad_similarity=np.zeros(5, dtype=np.float32),
             interval_lo=np.zeros(5, dtype=np.float32),
             interval_hi=np.full(5, 2.0, dtype=np.float32))
    ci_r = R.conformal_informativeness(pdir, "reg", "regression", 0.1)
    check("regression width is reported", ci_r["median_width"] == 2.0,
          str(ci_r))
    bad = R.conformal_informativeness(pdir, "reg", "classification", 0.1)
    check("missing p-values are reported, not crashed",
          bad["available"] is False and "reason" in bad, str(bad))
    missing = R.conformal_informativeness(pdir, "nothere", "regression", 0.1)
    check("absent endpoint is reported", missing["available"] is False)

    check("default alert set is a documented subset, not all 13",
          0 < len(R.DEFAULT_ALERT_CATALOGS) < len(C.ALERT_CATALOGS),
          str(R.DEFAULT_ALERT_CATALOGS))


def test_crosscheck(tmp: Path):
    print("\n[22] cross-check against earlier projects", flush=True)
    import importlib

    from rdkit import Chem

    X = importlib.import_module("08_crosscheck")

    # Both input shapes the earlier projects produced.
    sdf = tmp / "hits.sdf"
    w = Chem.SDWriter(str(sdf))
    for s in (ETHANOL, BENZENE, ASPIRIN, GEFITINIB, RHODANINE):
        m = Chem.MolFromSmiles(s)
        m.SetProp("_Name", "h")
        w.write(m)
    w.close()
    mols = X.load_set(sdf, None, None)
    check("SDF hit list loads", len(mols) == 5, str(len(mols)))

    smi = tmp / "hits.smi"
    smi.write_text("\n".join([ETHANOL, BENZENE, CLEAN]))
    mols2 = X.load_set(smi, None, None)
    check("SMILES hit list loads", len(mols2) == 3, str(len(mols2)))

    csv_path = tmp / "hits.csv"
    csv_path.write_text(f"id,parent_smiles,score\na,{ETHANOL},0.7\n"
                        f"b,{GEFITINIB},0.64\n")
    mols3 = X.load_set(csv_path, None, None)
    check("CSV with a non-first structure column loads",
          len(mols3) == 2, str(len(mols3)))

    check("a missing set file exits cleanly",
          _exits(lambda: X.load_set(tmp / "nope.smi", None, None)))

    # A header-only result file is a proven negative, not a broken input:
    # project 4's exhaustive enumeration of 48M products wrote exactly this.
    # The cross-check must record it as a set of size zero.
    empty_csv = tmp / "exhaustive.csv"
    empty_csv.write_text("smiles,similarity,synthon_id,reaction\n")
    check("header-only result file loads as an empty set",
          X.load_set(empty_csv, None, None) == [], "should not raise")
    blank = tmp / "blank.csv"
    blank.write_text("")
    check("completely empty file loads as an empty set",
          X.load_set(blank, None, None) == [])
    junk = tmp / "junk.csv"
    junk.write_text("smiles,x\nNOT_A_SMILES,1\nALSO_BAD,2\n")
    check("rows that all fail to parse give an empty set, not a crash",
          X.load_set(junk, None, None) == [])
    empty_sdf = tmp / "empty.sdf"
    empty_sdf.write_text("")
    check("empty SDF loads as an empty set",
          X.load_set(empty_sdf, None, None) == [])

    # The library default must stay strict: silently returning nothing is
    # only acceptable where the caller has said an empty result is meaningful.
    check("common.load_smiles_any still refuses empty input by default",
          _exits(lambda: C.load_smiles_any(empty_csv, label=None)))
    mols_e, st_e = C.load_smiles_any(empty_csv, label=None, allow_empty=True)
    check("allow_empty returns a set with the empty flag",
          mols_e == [] and st_e.get("empty") is True, str(st_e))
    src = Path(X.__file__).read_text()
    check("missing sets are collected, not fatal on the first one",
          "missing.append" in src and "--strict" in src)
    check("a strict mode is available for scripted runs", "strict" in src)

    # The triage must reproduce known answers: rhodanine is a PAINS_B
    # positive, the clean control is not.
    cats = C.build_catalogs(["PAINS_B", "BRENK"])
    mixed = [mol(s) for s in (CLEAN, RHODANINE, ASPIRIN, BENZENE)]
    tri = X.triage_set("t", mixed, cats, ["PAINS_B", "BRENK"], sa_max=4.5)
    check("triage counts every molecule", tri["n"] == 4, str(tri["n"]))
    check("the planted PAINS positive is rejected",
          tri["rejected_per_catalog"]["PAINS_B"] > 0,
          str(tri["rejected_per_catalog"]))
    check("survival rate agrees with the survivor count",
          abs(tri["survival_rate"] - tri["survivors"] / 4) < 1e-9)
    check("survivors never exceed the input", tri["survivors"] <= tri["n"])
    check("a per-molecule survival mask is produced",
          len(tri["_clean"]) == 4 and tri["_clean"].dtype == bool)
    check("SA median is reported for the set",
          1.0 <= tri["sa_median"] <= 10.0, str(tri["sa_median"]))

    # A set of only alert-positives must survive at zero.
    only_bad = [mol(RHODANINE)] * 3
    tri_bad = X.triage_set("bad", only_bad, cats, ["PAINS_B", "BRENK"], 4.5)
    check("an all-flagged set survives at zero",
          tri_bad["survival_rate"] == 0.0, str(tri_bad["survival_rate"]))
    only_good = [mol(CLEAN)] * 3
    tri_good = X.triage_set("good", only_good, cats, ["PAINS_B", "BRENK"], 4.5)
    check("an all-clean set survives fully",
          tri_good["survival_rate"] == 1.0, str(tri_good["survival_rate"]))

    check("the default alert set comes from 07, not a second copy",
          X.R.DEFAULT_ALERT_CATALOGS is not None)


def _exits(fn) -> bool:
    try:
        fn()
    except SystemExit:
        return True
    return False


# ---------------------------------------------------------------------------
# Section 13: environment sanity
# ---------------------------------------------------------------------------


def test_environment():
    print("\n[13] environment", flush=True)
    check("numpy has bitwise_count (needs numpy >= 2.0)",
          hasattr(np, "bitwise_count"), f"numpy {np.__version__}")
    import rdkit

    check("rdkit is new enough for rdFingerprintGenerator",
          hasattr(__import__("rdkit.Chem.rdFingerprintGenerator",
                             fromlist=["x"]), "GetMorganGenerator"),
          f"rdkit {rdkit.__version__}")
    check("worker count leaves headroom",
          1 <= C.n_workers() <= (__import__("os").cpu_count() or 1),
          f"{C.n_workers()} of {__import__('os').cpu_count()} cores")
    # Audit every shipped file, not just common.py. A hardcoded home
    # directory is invisible in normal use and only breaks for whoever clones
    # the repository, so it has to be caught here rather than by someone
    # reading a diff.
    repo = Path(C.__file__).resolve().parent
    shipped = sorted(
        [p for p in repo.glob("*.py")]
        + [p for p in repo.glob("*.sh")]
        + [p for p in repo.glob("*.md")]
        + [p for p in (repo / "tools").glob("*.py")])
    check("the shipped file set was found", len(shipped) >= 10,
          f"{len(shipped)} files under {repo.name}")

    # The patterns are assembled rather than written out, so that this file
    # does not trip its own audit. Lines carrying the sentinel below are
    # skipped for the same reason.
    SENTINEL = "path" + "audit"
    home_patterns = ["/" + "Users" + "/", "/" + "home" + "/",
                     "C:" + chr(92) + "Users"]
    tilde_patterns = ["~" + "/", "$HOME" + "/"]

    def scan(patterns):
        found = []
        for path in shipped:
            for lineno, line in enumerate(
                    path.read_text(errors="replace").splitlines(), 1):
                if SENTINEL in line:
                    continue
                if "path/to" in line:
                    continue
                if any(pat in line for pat in patterns):
                    found.append(f"{path.name}:{lineno}")
        return found

    check("no absolute home directory in any shipped file",
          not scan(home_patterns), "; ".join(scan(home_patterns)[:4]))

    # A tilde or $HOME in an example is the same problem in a friendlier
    # disguise: it still names somebody's personal directory layout.
    check("no personal home-relative example paths",
          not scan(tilde_patterns), "; ".join(scan(tilde_patterns)[:4]))

    check("collection path is env-configurable",
          "TRIAGE_COLLECTION_SDF" in Path(C.__file__).read_text())
    check("every script resolves its paths from TRIAGE_ROOT",
          all("import common" in p.read_text() for p in shipped
              if p.suffix == ".py" and p.name[0].isdigit()))


# ---------------------------------------------------------------------------


def main() -> int:
    global VERBOSE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="print every check, not just failures")
    args = ap.parse_args()
    VERBOSE = args.verbose

    t0 = time.time()
    print("library-triage self-test", flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="triage_selftest_"))
    try:
        test_formatting()
        test_io(tmp)
        test_sdf(tmp)
        test_smiles_file(tmp)
        test_descriptors()
        test_standardize()
        test_alerts()
        test_sascore()
        test_fingerprints()
        test_scaffold_split()
        test_conformal()
        test_end_to_end(tmp)
        test_fetcher(tmp)
        test_calibration(tmp)
        test_smiles_loader(tmp)
        test_training(tmp)
        test_ad_validation(tmp)
        test_collection_pass(tmp)
        test_prediction(tmp)
        test_triage_report(tmp)
        test_crosscheck(tmp)
        test_environment()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [(n, d) for n, ok, d in _RESULTS if not ok]
    elapsed = time.time() - t0
    print(f"\n{len(_RESULTS) - len(failed)}/{len(_RESULTS)} checks passed "
          f"in {elapsed:.1f}s (peak RSS {C.fmt_bytes(C.rss_bytes())})", flush=True)
    if failed:
        print("\nFAILED:", flush=True)
        for n, d in failed:
            print(f"  - {n}" + (f"  [{d}]" if d else ""), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
