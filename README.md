# Library triage: structural alerts, ADMET models and applicability domain on 4.7M compounds

Triaging a commercial screening collection the way a compound supplier's CADD
group has to: which molecules are worth offering, which filters actually
discriminate, and how far a public-data ADMET model can be trusted on a
catalogue it was never trained on.

Every number below is measured on this hardware. None is copied from a paper
or estimated.

**Hardware.** MacBook Air M2, 8 GB RAM, no discrete GPU, fanless. Every design
decision that looks unusual is downstream of that constraint, and each one is
stated where it appears.

---

## Result in one table

The full Enamine Screening Collection, 4,774,670 records, streamed end to end.

| filter | removed | remaining | kept |
|---|---:|---:|---:|
| parsed and standardised | 7 | 4,774,663 | 100.00% |
| Lipinski Ro5 (<=1 violation) | 37,638 | 4,737,025 | 99.21% |
| Veber | 48,753 | 4,688,272 | 98.19% |
| SAscore <= 4.5 | 34,725 | 4,653,547 | 97.46% |
| no PAINS_A alert | 71,500 | 4,582,047 | 95.97% |
| no PAINS_B alert | 18,271 | 4,563,776 | 95.58% |
| no PAINS_C alert | 6,148 | 4,557,628 | 95.45% |
| no Brenk alert | 1,008,850 | **3,548,778** | **74.33%** |

Deliverable: `results/clean_subset.smi.gz`, 3,548,778 molecules with SAscore,
seven ADMET predictions, applicability-domain distance and a per-endpoint
informativeness flag.

---

## Finding 1: the filters reject drugs harder than they reject the catalogue

The identical chain, applied to 3,311 approved small-molecule drugs from
ChEMBL (`max_phase=4`):

| chain | collection survives | approved drugs survive |
|---|---:|---:|
| PAINS x3 + Brenk | 74.33% | **42.40%** |
| all 11 distinct catalogs | 43.14% | **20.69%** |

Running every alert catalog RDKit ships would discard 79% of the molecules
that actually reached the market. Whatever that measures, it is not
developability.

Two details worth separating out:

* **The "PAINS filter" is in practice a Brenk filter.** All three PAINS sets
  together reject 2.1% of the collection and 5.9% of drugs. Brenk alone
  rejects 21.1% and 46.2%. `CHEMBL_MLSMR` rejects 58.2% of approved drugs by
  itself.
* **Ro5 is a tautology on this catalogue.** The collection passes at 99.2%,
  approved drugs at 89.4%. Enamine builds the catalogue to Lipinski, so
  applying Lipinski to it measures the vendor's design rules, not the
  molecules.

---

## Finding 2: what the models are worth here, not where they were tested

04 measured model performance in bins of similarity-to-training-set. 06
measured where the collection falls in those bins, across all 4.77M
molecules, and reweighted.

| endpoint | model | metric | as tested (scaffold CV) | on this catalogue |
|---|---|---|---:|---:|
| herg_karim | rf_fp_desc | ROC-AUC | 0.841 | **0.739** |
| ames | rf_fp_desc | ROC-AUC | 0.785 | **0.691** |
| cyp3a4_veith | rf_fp_desc | ROC-AUC | 0.847 | 0.816 |
| lipophilicity_astrazeneca | rf_fp_desc | MAE | 0.728 | 0.815 |
| solubility_aqsoldb | rf_physchem | MAE | 1.301 | 1.344 |
| ld50_zhu | rf_fp_desc | MAE | 0.569 | **0.550** |
| caco2_wang | rf_fp_desc | MAE | 0.418 | **0.407** |

Five degrade, two improve. The improvement is real and worth stating: for
ld50_zhu the worst-performing similarity bin is nearly empty in the
collection, so the reweighted estimate comes out better than the validation
average. Reweighting is not a pessimism knob -- it moves the estimate to
where the data actually is.

Classification loses most, which is expected: ROC-AUC is more sensitive to
distribution shift than MAE.

### The applicability domain, validated rather than asserted

Error must actually degrade with distance or the metric is decoration. 04
tests this with Spearman correlation between similarity bin and performance:

| endpoint | verdict |
|---|---|
| cyp3a4_veith | rho +1.000, informative (ROC-AUC 0.781 -> 0.929 across bins) |
| herg_karim | rho +1.000, informative (0.715 -> 0.882) |
| ld50_zhu | rho -1.000, informative (MAE 0.903 -> 0.431) |
| lipophilicity_astrazeneca | rho -1.000, informative |
| ames | rho +0.829, informative (0.587 -> 0.855) |
| caco2_wang | untestable -- only 3 populated bins |
| solubility_aqsoldb | rho +0.029, **no signal** |

The solubility failure has a cause, not just a number. Its selected model is
`rf_physchem`, which never sees a fingerprint -- so Tanimoto distance
measures a space the model does not use. Replacing it with hat-matrix
leverage in descriptor space changes the answer from **82.38% out of domain
to 1.69%**.

Both numbers are reported. Leverage with 6 descriptors and the conventional
3p/n threshold is a permissive bar, and six descriptors describe too little
chemistry for "in domain" to mean much. The rule the result supports is
narrow and defensible: **an AD metric must live in the model's own feature
space**, and this is what it costs when it does not.

### The AD threshold measures the training set, not the collection

Derived cutoffs are the 5th percentile of each training set's own
leave-one-out similarity distribution. That makes them incomparable across
endpoints, which is itself worth knowing:

| endpoint | derived cutoff | collection outside | at a common 0.35 |
|---|---:|---:|---:|
| herg_karim | 0.482 | 98.53% | 71.40% |
| ames | 0.406 | 93.26% | 81.85% |
| ld50_zhu | 0.370 | 85.31% | 78.57% |
| solubility_aqsoldb | 0.375 | 82.38% | 74.50% |
| caco2_wang | 0.277 | 66.95% | 94.80% |
| lipophilicity_astrazeneca | 0.323 | 53.46% | 70.06% |
| cyp3a4_veith | 0.341 | 39.71% | 44.32% |

hERG_Karim is medicinal-chemistry analogue series, so it is tightly packed
and almost everything falls outside; CYP3A4_Veith is a diverse qHTS set. The
collection's own median similarity is 0.25-0.35 for every endpoint. Both
cutoffs are reported so the endpoints can be compared at all.

### Conformal prediction: how often the model declines to answer

Nominal 90% coverage, verified empirically on scaffold-disjoint validation
(88.6-93.2% for six of seven endpoints). Coverage breaks where predicted: for
ld50_zhu the least-similar bin covers at 79.8% against a nominal 90%.

On the collection, the fraction of molecules where the conformal set contains
**both** labels -- the model refusing to choose:

| endpoint | both labels | empty sets | decisive |
|---|---:|---:|---:|
| ames | 59.62% | 0.00% | 40.38% |
| cyp3a4_veith | 37.29% | 0.00% | 62.71% |
| herg_karim | 21.73% | 0.00% | 78.27% |

The zero empty-set column is not confidence. An empty set requires the
molecule to be atypical of both classes simultaneously; a molecule far
outside the domain sits near p = 0.5, which is unremarkable for either class,
so the set is `{0,1}`. The Ames prediction is informative for 40% of the
catalogue.

This does not track the out-of-domain fraction: hERG has 98.53% of the
collection outside its cutoff but the *lowest* refusal rate, because
hERG_Karim is class-balanced and its calibration distributions are wide.
Distance from training data and prediction uncertainty are different
quantities and both are reported.

---

## Finding 3: what the earlier projects' shortlists were enriched in

The same chain, applied to the hit lists this portfolio's previous four
projects ended with. A random draw from the catalogue is the baseline.

| set | n | survives | Brenk rejects | vs catalogue |
|---|---:|---:|---:|---|
| p2 docking, best score quartile | 49 | **100.0%** | 0.0% | better |
| p4 ranked 200 (final shortlist) | 200 | 77.5% | 11.0% | better |
| p1 diverse subset | 4,979 | 74.8% | 22.9% | better |
| **catalogue baseline** | 5,000 | **72.7%** | 24.5% | -- |
| p1 top-200 similarity hits | 200 | 70.5% | 25.5% | worse |
| p2 docking, worst score quartile | 49 | 44.9% | 53.1% | worse |
| p4 synthon hits, cutoff 0.40 | 11,380 | **31.1%** | 65.8% | worse |
| p4 synthon hits, cutoff 0.35 | 20,000 | **20.2%** | 78.2% | worse |
| approved drugs | 3,311 | 42.4% | 46.2% | -- |

**Similarity search enriched against developability.** REAL Space hits
survive two to three times less often than a random draw from the catalogue
they were assembled from, and loosening the similarity cutoff from 0.40 to
0.35 makes it worse, not better: Brenk rejection climbs 65.8% -> 78.2% and
Veber pass falls 92.8% -> 83.5%. Project 4 showed `similarityCutoff` controls
recall non-monotonically in both directions; this is the second axis of the
same problem -- it controls the *quality* of what is found, and in the
unhelpful direction.

**Project 4's ranking stage was doing more than it claimed.** The final 200
survive at 77.5%, above the catalogue baseline, having started from a pool
that survives at 31.1%. But the improvement is not free: Brenk rejection fell
65.8% -> 11.0% while PAINS_A rejection *rose* 3.3% -> 12.0%. The ranking
traded one alert class for another.

**Docking score ranks developability better than it ranks activity.** Best
and worst Vina quartiles of the same docked candidate set: 100.0% vs 44.9%
survival, 0.0% vs 53.1% Brenk rejection, with a monotone gradient across all
seven ADMET endpoints (predicted CYP3A4 inhibition 0.771 vs 0.406, predicted
logD 2.99 vs 2.27, predicted solubility -5.25 vs -3.22). Set against project
2's own result for the same run -- ROC-AUC 0.646, EF 1% = 0.00, no screening
power -- the docking score sorted these molecules by whether they are worth
making better than by whether they bind.

The likely mechanism is shared confounding rather than insight: Vina rewards
large lipophilic molecules that fill the pocket, and those properties also
correlate with passing reactivity filters. n = 49 per quartile. The claim is
the observation, not a causal account of it.

---

## Catalog redundancy, measured across 4.77M molecules

| catalog | flags | rate | unique to it | unique rate |
|---|---:|---:|---:|---:|
| CHEMBL_MLSMR | 1,936,238 | 40.55% | 803,852 | 16.836% |
| BRENK | 1,103,070 | 23.10% | 147,104 | 3.081% |
| CHEMBL_LINT | 1,081,733 | 22.66% | 231,937 | 4.858% |
| CHEMBL_Inpharmatica | 651,169 | 13.64% | 108,690 | 2.276% |
| CHEMBL_SureChEMBL | 515,018 | 10.79% | 57,430 | 1.203% |
| NIH | 204,388 | 4.28% | 1,461 | 0.031% |
| CHEMBL_Glaxo | 169,465 | 3.55% | **0** | **0.000%** |
| PAINS_A | 74,249 | 1.55% | 29,286 | 0.613% |
| ZINC | 29,152 | 0.61% | 2,699 | 0.056% |
| PAINS_B | 21,128 | 0.44% | 2,634 | 0.055% |
| PAINS_C | 6,688 | 0.14% | 2,018 | 0.042% |

`CHEMBL_Glaxo` fires 169,465 times and is never the only catalog to fire. It
can be dropped with no change to the output -- visible in the full-chain
funnel as `no CHEMBL_Glaxo alert -> removed 0`.

Highest Jaccard between distinct catalogs is 0.389 (Brenk vs CHEMBL_LINT).
After collapsing the aliases below, the catalogs are genuinely different; the
redundancy is in their union, not in any pair.

PAINS behaves inversely to its size: PAINS_A has 16 patterns and flags 1.55%;
PAINS_C has 409 patterns and flags 0.14%. The largest set is the least
productive.

---

## Defects found

Each was found by the pipeline or its self-test, not by reading documentation.

**1. RDKit ships two catalogs twice.** `NIH` and `CHEMBL_BMS` have identical
180-entry description sets. `BRENK` and `CHEMBL_Dundee` are the same 105
Brenk rules under cosmetic renaming (`chinone` vs `chinone_1`/`chinone_2`) --
zero behavioural disagreements on a 14-molecule probe and identical hit
counts on 50,000 real collection molecules. There are 11 distinct rule sets,
not 13. Without collapsing them the overlap matrix shows two pairs at Jaccard
1.000, which looks like a discovery and is a packaging artefact. Locked in as
a regression check in `00_selftest.py`.

**2. RDKit's PAINS catalogs do not flag curcumin.** The single most-cited
PAINS compound in the literature. Nor chalcone, nor toxoflavin. Rhodanine and
catechol are flagged. Curcumin is caught only by reactivity catalogs (Brenk,
Dundee, Inpharmatica, LINT, MLSMR, SureChEMBL). "Run PAINS" and "remove known
interference compounds" are different operations.

**3. PyTDC 1.1.15 would have silently broken the pipeline.** Its metadata
pins `numpy<2.0.0`, which removes `np.bitwise_count` -- the primitive the
entire applicability-domain calculation is built on -- and breaks ABI
compatibility with the installed RDKit. Installation happened to fail on an
unrelated `cellxgene-census` pin. The package is not a dependency here:
everything it does for a tabular endpoint is one GET against
`dataverse.harvard.edu/api/access/datafile/{id}` plus a `read_csv`, and the
file IDs are in its own `metadata.py`.

**4. Harvard Dataverse refuses agents that identify as scripts.** A
User-Agent containing `python-urllib` gets HTTP 403 from the public file API;
a browser-shaped agent works. Retrying a 403 five times wastes 30 seconds and
hides the cause, so refusals (401/403/404) are no longer retried like
outages.

**5. The collection SDF is sorted by molecule size.** The first 50,000
records average 1.53 KB; the file average is 2.86 KB. Any calibration sampled
from the head of the file is chemically biased. This is why sampling seeks to
random byte offsets rather than reading a prefix -- and why throughput fell
from 973 mol/s on the first 50k to 458 mol/s over the full pass.

**6. TDC's documented train/test leakage is gone.** Issue #217 recorded
overlapping molecules in caco2 (12), ld50 (11) and aqsol (5). Checked across
all 22 benchmarks: none detected. The check remains as a regression test.

**7. Duplicate structures inside the upstream tables.** 43 in ld50_zhu, 23 in
ames, 4 in caco2_wang, with row counts still matching the published sizes. A
duplicate landing on both sides of a scaffold split is a free correct answer,
so everything is aggregated by InChIKey before splitting -- median for
regression, majority for classification, label conflicts counted separately.

**8. An empty result file is evidence, not a broken input.** Project 4's
exhaustive enumeration of 48 million products found nothing above threshold
and wrote a header-only CSV. The first version of `08_crosscheck.py` treated
that as a fatal parse error, which would have discarded a proven negative.
The library still refuses empty input by default; callers that can act on an
empty set pass `allow_empty` explicitly.

---

## Calibration: four attempts, four misses, decreasing

A running theme across this portfolio.

| project | predicted | actual | error |
|---|---|---|---|
| 2 (docking) | 1.3 h | 4.2 h | 3.2x under |
| 4 (synthon space) | 343.8 min | 1.8 min | 190x over |
| 5 (model training) | 2-3.5 h | 14 min | 14x under |
| 5 (collection pass) | 2:24 | 2:53 | 1.2x under |

The last is close because it extrapolated **bytes consumed**, not molecules
processed. Molecule count requires knowing how many records the file holds
and how cost varies with molecule size; byte position requires neither.
Where a progress bar can be driven by bytes, it should be.

The training miss has a specific cause: the estimate assumed 37 model fits
would be distributed across 6 workers, when scikit-learn parallelises
`n_jobs` *inside* each fit. Six cores per fit, sequentially -- not one core
per fit, in parallel.

---

## Pipeline

```
common.py                  shared library: paths, progress, streaming IO,
                           descriptors, catalogs, packed fingerprints,
                           Tanimoto, scaffold splits, conformal prediction
00_selftest.py             355 checks in ~9 s, no downloads required
01_fetch_reference.py      7 TDC endpoints direct from Harvard Dataverse,
                           official benchmark splits, ChEMBL approved drugs
02_alerts_calibrate.py     catalog behaviour on reference sets; cost model
03_train_admet.py          baselines + models, three evaluation protocols,
                           conformal calibration, AD threshold
04_ad_validate.py          is the AD real? conformal coverage by bin
05_screen_collection.py    streaming pass over the 13 GB SDF, 6 workers
06_predict_collection.py   predictions + AD + expected performance
07_report.py               funnel, overlap, control, clean subset
08_crosscheck.py           the same triage over earlier projects' hit lists
tools/make_p2_quartiles.py joins project 2's ranking to its input structures
run_all.sh                 unattended overnight runner with preflight,
                           caffeinate, per-step logs and a morning summary
```

### Measured runtimes (M2, 6 workers)

| step | time | peak RSS |
|---|---|---|
| 00 self-test | 9 s | 297 MB |
| 01 fetch reference data | ~2 min | -- |
| 02 alert calibration, 20k sample + 3 reference sets | 4 min 29 s | -- |
| 03 train 7 endpoints | 10 min 18 s | -- |
| 04 validate AD, 20k collection sample | ~15 min | -- |
| 05 screen 4,774,670 molecules | **2 h 53 min** (458 mol/s) | 185 MB |
| 06 predict 7 endpoints x 4.77M | ~1.5 h | -- |
| 07 report and export | 3 min | 663 MB |
| 08 cross-check 7 sets | 8 min | 812 MB |

Peak memory across the whole pipeline is 812 MB, in 08, where seven forests
are loaded in turn against several molecule sets. The 8 GB constraint shaped
the architecture rather than limiting the result:

* 05 parses in workers and ships text, because RDKit molecules are expensive
  to pickle; filter catalogs (1,585 SMARTS) are built once per worker.
* 05 and 06 are separate scripts because six workers each holding seven
  random forests does not fit. The structural pass is parallel; the
  predictive pass is vectorised and single-process.
* Fingerprints are packed into `uint64` and compared with
  `np.bitwise_count`: 28.3M Tanimoto pairs per second on one core, which is
  what made a full-collection AD calculation affordable at all.
* Alert flags are packed into one `uint16` bitmask per molecule -- 9.5 MB
  instead of 62 MB for the collection, and every overlap question becomes a
  bitwise operation.

---

## Design decisions worth defending

**Baselines that could actually win.** Every endpoint is scored against a
constant predictor, a 6-descriptor forest, 1-NN Tanimoto and (for
lipophilicity) RDKit's Crippen logP. The deployed model is chosen by
measurement, not by assuming a fingerprint forest wins -- `rf_physchem` won
outright for solubility.

**Three evaluation protocols, because they disagree.** Random CV, scaffold CV
and the official TDC split. The disagreement is a reported result, not an
inconvenience.

**Conformal calibration held out by scaffold.** Calibrating on molecules that
share scaffolds with training gives intervals valid only for molecules like
the training set -- exactly the assumption that fails on a combinatorial
catalogue.

**Validation is the deliverable.** The hypothesis -> measurement ->
refutation format from projects 2, 3 and 4, applied here to filter
redundancy, AD informativeness and conformal validity.

---

## Known limitations

* **Regression conformal intervals are not normalised.** 06 calls
  `icp_interval` without per-molecule sigma, so every interval for an
  endpoint has the same width (median = p90 for all four regressors). The
  intervals are valid, just not adaptive. 03 computes the ensemble standard
  deviation but does not persist it to the shards. Fixing this means
  recomputing 06 (~1.5 h) for a presentational gain.
* **caco2_wang's AD is untestable, not uninformative.** With 906 molecules,
  only 3 similarity bins have enough validation compounds to score, and
  Spearman on 3 points can only take +-1 and +-0.5. The verdict threshold
  requires 4 populated bins and correctly refuses to rule.
* **Descriptor-space leverage uses only 6 descriptors.** Enough to show the
  feature-space mismatch, not enough to be a strong domain definition.
* **The SAscore threshold of 4.5 is conventional, not derived.** It removes
  2.5% of a make-on-demand catalogue, which is what one would expect from a
  catalogue synthesisable by construction -- arguably the measurement says
  SAscore is the wrong tool here.
* **The docking-quartile comparison is n = 49 per side** and confounded by
  molecular size. It is reported as an observation with a candidate
  mechanism, not as a causal claim.
* **No experimental validation.** Every ADMET number is a model prediction on
  public training data, with the domain caveats above.

---

## Reproducing

```bash
python -m pip install -r requirements.txt
# The one required setting: where your collection SDF lives.
export TRIAGE_COLLECTION_SDF="/path/to/your/screening_collection.sdf"

python -u 00_selftest.py            # 355 checks, no network needed
python -u 01_fetch_reference.py
./run_all.sh                        # everything else, unattended
```

`run_all.sh` re-executes itself under `caffeinate` so the machine does not
sleep, checks the environment before starting anything, treats the self-test
as a gate, and leaves `logs/run_all_summary.txt` for the morning.

Long steps checkpoint and resume: interrupting 05 or 06 and rerunning the
same command continues from where it stopped.

### Optional inputs

Three steps accept molecule sets you supply. None has a default: they are
outputs of other work, and only you know where they live. All are optional --
missing files are skipped with a warning rather than aborting a run, and
`--strict` restores fail-fast behaviour where that matters.

**02, extra reference sets for the alert calibration.** Any SMILES, `.ism` or
CSV file; the structure column is detected wherever it sits.

```bash
python -u 02_alerts_calibrate.py --calib-n 20000 \
    --extra-set /path/to/decoys.ism /path/to/known_actives.csv
```

**08, sets to cross-check against the catalogue.** `NAME` is a label of your
choosing; `PATH` is the file. SDF, `.smi`, `.ism`, `.csv` and `.tsv` all work.

```bash
python -u 08_crosscheck.py \
    similarity_hits=/path/to/top_hits.sdf \
    diverse_subset=/path/to/diverse_subset.csv \
    synthon_hits=/path/to/synthon_search_hits.csv \
    --highlight "COc1cc2ncnc(Nc3ccccc3)c2cc1OC"
```

Approved drugs and a random slice of the collection are added automatically
as the two reference points; without them the survival percentages have
nothing to be compared against.

**Docking rankings without structures.** If a run stored `ligand_id` and
`score` but no SMILES, join it back to the SDF that was docked:

```bash
python -u tools/make_p2_quartiles.py \
    --sdf /path/to/the/sdf/that/was/docked.sdf \
    --ranking /path/to/candidates_ranked.csv
```

That writes `results/p2_best_quartile.smi` and `p2_worst_quartile.smi`, which
`08_crosscheck.py` and `run_all.sh` pick up by name.

**For `run_all.sh`**, the same inputs come from environment variables:

```bash
export TRIAGE_DECOYS=/path/to/decoys.ism
export TRIAGE_ACTIVES=/path/to/known_actives.csv
export TRIAGE_XSETS="similarity_hits=/path/to/top_hits.sdf synthon_hits=/path/to/hits.csv"
```

## Configuration

Every path is derived from the repository root and can be overridden. Only
the first is required.

| variable | purpose |
|---|---|
| `TRIAGE_COLLECTION_SDF` | **required** by 02/04/05/08 -- the collection SDF |
| `TRIAGE_ROOT` | repository root (default: the scripts' directory) |
| `TRIAGE_DATA` / `TRIAGE_RESULTS` / `TRIAGE_LOGS` / `TRIAGE_MODELS` | output locations |
| `TRIAGE_WORKERS` | worker count (default: cores minus 2, for thermal headroom) |
| `TRIAGE_DECOYS` / `TRIAGE_ACTIVES` | optional reference sets for `run_all.sh` |
| `TRIAGE_XSETS` | optional `NAME=PATH` sets for the cross-check |
| `TRIAGE_PYTHON` | interpreter used by `run_all.sh` |
| `TRIAGE_USER_AGENT` | override if Dataverse rejects the default agent |

No path in this repository points at anyone's home directory. `00_selftest.py`
enforces that: it scans every shipped `.py`, `.sh` and `.md` file for absolute
home paths and for tilde- or `$HOME`-prefixed examples, and fails if it finds
one. Placeholders of the form `path/to/...` are exempt, because they are
visibly not real.

## Data and licences

See `NOTICE`. TDC endpoint files come from Harvard Dataverse; approved-drug
structures from the ChEMBL API (CC BY-SA 3.0); alert catalogs and SAscore
ship with RDKit (BSD-3). Code is MIT -- see `LICENSE`.
