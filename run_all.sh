#!/usr/bin/env bash
#
# Run the pipeline unattended overnight.
#
#   ./run_all.sh                  everything
#   ./run_all.sh --dry-run        show the plan and the preflight checks only
#   ./run_all.sh --skip 02        skip a step
#   ./run_all.sh --fast           --skip-random-cv on training, roughly half the time
#
# On macOS the script re-executes itself under `caffeinate` so that the
# machine does not sleep mid-run. Closing the lid still sleeps the machine on
# battery; leave it plugged in and open, or run with the lid closed only when
# an external display is attached.
#
# Every step writes its own timestamped log under logs/. A step failing does
# not abort the rest unless it is the self-test, which is a gate: if the
# library is broken there is no point burning three hours proving it.
#
# In the morning:  cat logs/run_all_summary.txt

set -u
set -o pipefail

cd "$(dirname "$0")" || exit 1
ROOT="$(pwd)"
PY="${TRIAGE_PYTHON:-python}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOGDIR="$ROOT/logs"
SUMMARY="$LOGDIR/run_all_summary.txt"
mkdir -p "$LOGDIR"

DRY_RUN=0
FAST=0
SKIP=""

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --fast)    FAST=1; shift ;;
    --skip)    SKIP="$SKIP $2"; shift 2 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
done

# ---------------------------------------------------------------------------
# Keep the machine awake. Re-exec under caffeinate once, guarded by a marker
# variable so the second invocation does not recurse.
# ---------------------------------------------------------------------------
if [ "$(uname)" = "Darwin" ] && [ -z "${TRIAGE_CAFFEINATED:-}" ] \
   && command -v caffeinate >/dev/null 2>&1 && [ "$DRY_RUN" -eq 0 ]; then
  export TRIAGE_CAFFEINATED=1
  echo "re-executing under caffeinate so the Mac stays awake"
  exec caffeinate -i -m -s "$0" "$@"
fi

say() { printf '%s %s\n' "[$(date +%H:%M:%S)]" "$*"; }

# ---------------------------------------------------------------------------
# Preflight. Everything that could fail three hours in should fail now.
# ---------------------------------------------------------------------------
say "preflight checks"
FAIL=0

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "  FAIL: '$PY' not on PATH. Activate the conda env, or set TRIAGE_PYTHON."
  FAIL=1
else
  echo "  python: $("$PY" -c 'import sys; print(sys.executable, sys.version.split()[0])')"
fi

"$PY" - <<'PYCHECK'
import sys
bad = []
try:
    import numpy
    if int(numpy.__version__.split(".")[0]) < 2:
        bad.append(f"numpy {numpy.__version__} is < 2.0; np.bitwise_count is missing")
    print(f"  numpy: {numpy.__version__}")
except Exception as e:
    bad.append(f"numpy import failed: {e}")
for mod in ("rdkit", "sklearn", "scipy", "pandas", "joblib"):
    try:
        m = __import__(mod)
        print(f"  {mod}: {getattr(m, '__version__', 'ok')}")
    except Exception as e:
        bad.append(f"{mod} import failed: {e}")
if bad:
    for b in bad:
        print(f"  FAIL: {b}")
    sys.exit(1)
PYCHECK
[ $? -ne 0 ] && FAIL=1

SKIP_COLLECTION=""
if [ -z "${TRIAGE_COLLECTION_SDF:-}" ]; then
  echo "  WARN: TRIAGE_COLLECTION_SDF is not set."
  echo "        02 will run on the reference sets only (--skip-collection),"
  echo "        so the night still produces the approved-drug numbers."
  SKIP_COLLECTION="--skip-collection"
elif [ ! -f "$TRIAGE_COLLECTION_SDF" ]; then
  echo "  FAIL: TRIAGE_COLLECTION_SDF points at a missing file:"
  echo "        $TRIAGE_COLLECTION_SDF"
  FAIL=1
else
  SDF_SIZE=$(du -h "$TRIAGE_COLLECTION_SDF" | cut -f1)
  echo "  collection: $TRIAGE_COLLECTION_SDF ($SDF_SIZE)"
fi

if [ ! -f "$ROOT/data/reference/ames.tab" ]; then
  echo "  FAIL: reference data missing. Run 01_fetch_reference.py first."
  FAIL=1
else
  N_REF=$(ls -1 "$ROOT"/data/reference/*.tab 2>/dev/null | wc -l | tr -d ' ')
  echo "  reference tables: $N_REF"
fi

FREE_KB=$(df -k "$ROOT" | awk 'NR==2 {print $4}')
FREE_GB=$((FREE_KB / 1024 / 1024))
echo "  free disk: ${FREE_GB} GB"
if [ "$FREE_GB" -lt 5 ]; then
  echo "  FAIL: less than 5 GB free; models and results will not fit."
  FAIL=1
fi

if [ "$(uname)" = "Darwin" ]; then
  PLUGGED=$(pmset -g batt 2>/dev/null | head -1 | grep -c "AC Power")
  if [ "$PLUGGED" -eq 0 ]; then
    echo "  WARN: running on battery. Plug in, or the run will not finish."
  else
    echo "  power: AC connected"
  fi
fi

if [ "$FAIL" -ne 0 ]; then
  echo
  echo "preflight failed; nothing was run. Fix the items marked FAIL above."
  exit 1
fi

# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
TRAIN_ARGS="--time-budget 9"
if [ "$FAST" -eq 1 ]; then
  TRAIN_ARGS="$TRAIN_ARGS --skip-random-cv"
fi

# --extra-set takes several values, so collect the ones that exist and pass
# them as a single flag. Missing files are skipped silently: the reference
# sets from earlier projects are optional context, not a dependency.
EXTRAS=""
for extra in "${TRIAGE_DECOYS:-}" "${TRIAGE_ACTIVES:-}"; do
  [ -n "$extra" ] && [ -f "$extra" ] && EXTRAS="$EXTRAS $extra"
done
# Optional reference sets for the alert calibration. Point these at any
# SMILES or CSV file; the structure column is detected. Unset or missing
# files are skipped silently -- they are extra context, not a dependency.
#   export TRIAGE_DECOYS=/path/to/dude_decoys.ism
#   export TRIAGE_ACTIVES=/path/to/curated_actives.csv
CALIB_ARGS="--calib-n 20000 $SKIP_COLLECTION"
AD_ARGS="--collection-n 20000 $SKIP_COLLECTION"

# Molecule sets for the cross-check in 08. These are outputs of whatever
# earlier work you want to compare against the catalogue, so there is no
# sensible default: name them yourself, as NAME=PATH, in TRIAGE_XSETS.
#
#   export TRIAGE_XSETS="hits=/path/to/top_hits.sdf shortlist=/path/to/final.csv"
#
# The two quartile files below are produced by tools/make_p2_quartiles.py and
# are picked up automatically once that has been run. Anything missing is
# skipped rather than failing the night.
XSETS=""
for spec in ${TRIAGE_XSETS:-} \
            "docking_best=$ROOT/results/p2_best_quartile.smi" \
            "docking_worst=$ROOT/results/p2_worst_quartile.smi"; do
  f="${spec#*=}"
  [ -n "$f" ] && [ -f "$f" ] && XSETS="$XSETS $spec"
done
[ -n "$EXTRAS" ] && CALIB_ARGS="$CALIB_ARGS --extra-set$EXTRAS"

echo
say "plan"
echo "  00  self-test                    ~10 s     (gate: failure aborts the run)"
echo "  02  alert calibration            ~15 min   $CALIB_ARGS"
echo "  03  train ADMET models           ~10-30 min $TRAIN_ARGS"
echo "  04  validate AD + conformal      ~10-25 min $AD_ARGS"
if [ -n "${TRIAGE_COLLECTION_SDF:-}" ]; then
echo "  05  screen the full collection   ~3 h      (checkpointed; safe to interrupt)"
echo "  06  predict across the shards    ~1-2 h    (per-shard resume)"
echo "  07  triage report + clean subset ~10 min"
if [ -n "$XSETS" ]; then
echo "  08  cross-check earlier projects ~5 min   $XSETS"
fi
fi
echo
echo "  logs:    $LOGDIR/<step>_$STAMP.log"
echo "  summary: $SUMMARY"

if [ "$DRY_RUN" -eq 1 ]; then
  echo
  echo "dry run: nothing executed."
  exit 0
fi

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
: > "$SUMMARY"
{
  echo "run_all started $(date)"
  echo "root: $ROOT"
  echo "host: $(hostname)"
  echo
} >> "$SUMMARY"

RUN_T0=$(date +%s)

skipped() {
  case " $SKIP " in *" $1 "*) return 0 ;; *) return 1 ;; esac
}

run_step() {
  local id="$1"; shift
  local desc="$1"; shift
  local log="$LOGDIR/${id}_$STAMP.log"

  if skipped "$id"; then
    say "SKIP $id ($desc)"
    echo "$id  SKIPPED" >> "$SUMMARY"
    return 0
  fi

  say "START $id -- $desc"
  local t0 t1 rc
  t0=$(date +%s)
  "$@" > "$log" 2>&1
  rc=$?
  t1=$(date +%s)
  local mins=$(( (t1 - t0) / 60 ))
  local secs=$(( (t1 - t0) % 60 ))

  if [ $rc -eq 0 ]; then
    say "OK    $id in ${mins}m ${secs}s"
    printf '%-4s OK       %3dm %02ds   %s\n' "$id" "$mins" "$secs" "$log" >> "$SUMMARY"
  else
    say "FAIL  $id (exit $rc) after ${mins}m ${secs}s -- see $log"
    printf '%-4s FAIL(%d) %3dm %02ds   %s\n' "$id" "$rc" "$mins" "$secs" "$log" >> "$SUMMARY"
    {
      echo "     last 15 lines:"
      tail -15 "$log" | sed 's/^/       /'
    } >> "$SUMMARY"
  fi
  return $rc
}

# The self-test is a gate. Everything downstream imports the same library.
if ! run_step 00 "self-test" "$PY" -u 00_selftest.py; then
  {
    echo
    echo "ABORTED: the self-test failed, so nothing else was run."
    echo "Fix the failing checks before starting an overnight job."
  } >> "$SUMMARY"
  say "aborting: self-test is a gate"
  cat "$SUMMARY"
  exit 1
fi

# 02 and 03 are independent. One failing should not cost the other a night.
# shellcheck disable=SC2086
run_step 02 "alert calibration" "$PY" -u 02_alerts_calibrate.py $CALIB_ARGS
# shellcheck disable=SC2086
run_step 03 "train ADMET models" "$PY" -u 03_train_admet.py $TRAIN_ARGS
# 04 needs the report 03 writes, so it only runs if 03 succeeded.
if [ -f "$ROOT/results/03_model_report.json" ]; then
  # shellcheck disable=SC2086
  run_step 04 "validate applicability domain" "$PY" -u 04_ad_validate.py $AD_ARGS
else
  say "SKIP 04 -- no model report from 03"
  echo "04   SKIPPED (03 produced no report)" >> "$SUMMARY"
fi

if [ -n "${TRIAGE_COLLECTION_SDF:-}" ]; then
  run_step 05 "screen the full collection" "$PY" -u 05_screen_collection.py \
    --time-budget 8
else
  say "SKIP 05 -- TRIAGE_COLLECTION_SDF not set"
  echo "05   SKIPPED (no collection path)" >> "$SUMMARY"
fi

if [ -d "$ROOT/results/collection" ] && [ -f "$ROOT/results/03_model_report.json" ]; then
  run_step 06 "predict across the collection" "$PY" -u 06_predict_collection.py \
    --time-budget 6
else
  say "SKIP 06 -- needs shards from 05 and models from 03"
  echo "06   SKIPPED (missing shards or models)" >> "$SUMMARY"
fi

if [ -f "$ROOT/results/06_prediction_report.json" ]; then
  run_step 07 "triage report and clean subset" "$PY" -u 07_report.py
else
  say "SKIP 07 -- no predictions from 06"
  echo "07   SKIPPED (no predictions)" >> "$SUMMARY"
fi

if [ -n "$XSETS" ] && [ -f "$ROOT/results/03_model_report.json" ]; then
  # shellcheck disable=SC2086
  run_step 08 "cross-check earlier projects" "$PY" -u 08_crosscheck.py $XSETS
else
  say "SKIP 08 -- no earlier-project hit lists found"
  echo "08   SKIPPED (no hit lists; pass them to 08_crosscheck.py by hand)" >> "$SUMMARY"
fi

# ---------------------------------------------------------------------------
# Morning summary
# ---------------------------------------------------------------------------
RUN_T1=$(date +%s)
TOTAL=$(( RUN_T1 - RUN_T0 ))

{
  echo
  echo "finished $(date)  total $(( TOTAL / 3600 ))h $(( (TOTAL % 3600) / 60 ))m"
  echo
  echo "--- headline numbers ---"
} >> "$SUMMARY"

"$PY" - >> "$SUMMARY" 2>&1 <<'PYSUM'
import json
from pathlib import Path

def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None

cal = load("results/02_alerts_calibration.json")
if cal:
    print(f"\nalert calibration ({cal.get('total_patterns')} SMARTS in "
          f"{len(cal.get('catalog_sizes', {}))} catalogs)")
    for name, s in cal.get("sets", {}).items():
        print(f"  {name:22s} {s['rate_any']:6.2%} flagged by at least one catalog "
              f"(n={s['n']:,})")
    ex = cal.get("extrapolation", {}).get("full_cheap_pass")
    if ex:
        print(f"  full collection pass: {ex['core_hours']:.1f} core-hours -> "
              f"{ex['wall_hours_throttled_30pct']:.1f} h wall clock (throttled)")
else:
    print("\nalert calibration: no results file")

rep = load("results/03_model_report.json")
if rep:
    print(f"\ntrained endpoints: {len(rep)}")
    for name, e in rep.items():
        task = e.get("task")
        metric = "MAE" if task == "regression" else "ROC-AUC"
        best = e.get("selected_model", "?")
        cv = e.get("cv_scaffold", {})
        val = cv.get(best, {}).get(metric)
        nn = cv.get("nn_tanimoto", {}).get(metric)
        line = (f"  {name:28s} {best:14s} {metric} "
                f"{val if val is None else round(val, 4)}")
        if nn is not None and val is not None:
            beat = ("1-NN WINS" if ((nn < val) if task == "regression"
                                    else (nn > val)) else "model wins")
            line += f"   (1-NN {round(nn, 4)}, {beat})"
        print(line + f"   [{e.get('minutes', 0):.0f} min]")
else:
    print("\ntraining: no report file")

ad = load("results/04_ad_report.json")
if ad:
    print("\napplicability domain")
    for name, e in ad.get("endpoints", {}).items():
        v = e.get("ad_verdict", {})
        c = e.get("conformal", {})
        tag = ("informative" if v.get("informative")
               else ("uninformative" if v.get("testable") else "untestable"))
        print(f"  {name:28s} AD {tag:13s} coverage "
              f"{c.get('empirical_coverage', float('nan')):.1%} "
              f"(nominal {c.get('nominal_coverage', 0):.0%})")
    col = ad.get("collection", {}).get("per_endpoint", {})
    if col:
        print("\n  fraction of the collection OUTSIDE each model's domain:")
        for name, v in col.items():
            print(f"    {name:28s} {v['fraction_outside_ad']:7.2%}")
scr = load("results/05_screen_summary.json")
if scr:
    st = scr["stats"]
    n = max(st["molecules_out"], 1)
    state = "COMPLETE" if scr.get("complete") else "PARTIAL"
    print(f"\ncollection pass ({state})")
    print(f"  molecules written   {st['molecules_out']:,}")
    print(f"  passing Ro5+Veber   {st['ro5_pass']:,} / {st['veber_pass']:,}")
    print(f"  flagged by any      {st['flagged_any']:,} ({st['flagged_any']/n:.2%})")
    print(f"  rate                {scr['molecules_per_second']:,.0f} mol/s "
          f"on {scr['workers']} workers")
    if not scr.get("complete"):
        print(f"  resume from record  {scr['last_record_index']:,} "
              f"-- rerun 05_screen_collection.py")
pred = load("results/06_prediction_report.json")
if pred:
    print("\nwhat the models are worth on the catalogue")
    for name, e in pred.get("endpoints", {}).items():
        ep = e.get("expected_performance", {})
        if ep.get("available"):
            print(f"  {name:28s} {ep['metric']:8s} as tested "
                  f"{ep.get('reported_scaffold_cv')}  ->  on collection "
                  f"{ep['expected_on_collection']}")
        else:
            print(f"  {name:28s} not computable: "
                  f"{ep.get('reason', 'unknown')[:50]}")
    print("\n  outside domain (common cutoff "
          f"{pred.get('common_cutoff')}):")
    for name, e in pred.get("endpoints", {}).items():
        print(f"    {name:28s} {e['fraction_outside_common']:7.2%}")
tri = load("results/07_triage_report.json")
if tri:
    fn = tri["funnel"]
    print(f"\ntriage funnel ({fn['n_start']:,} in)")
    for st in fn["steps"]:
        print(f"  {st['filter']:44s} -> {st['remaining']:>12,}")
    print(f"  {'CLEAN SUBSET':44s} -> {fn['n_final']:>12,} "
          f"({fn['survival_rate']:.2%})")
    ctl = tri.get("approved_control", {})
    if ctl.get("available"):
        print(f"  same chain on {ctl['n']:,} approved drugs: "
              f"{ctl['survival_rate']:.2%} survive")
    dead = [c for c, m in tri["overlap"]["marginal"].items()
            if m["unique_flags"] == 0]
    if dead:
        print(f"  catalogs contributing nothing unique: {dead}")
    print("\n  conformal predictor declined to answer:")
    for e, c in tri.get("conformal", {}).items():
        if c.get("fraction_both_labels") is not None:
            print(f"    {e:28s} {c['fraction_both_labels']:7.2%} both labels")
    ex = tri.get("export")
    if ex:
        print(f"\n  clean subset written: {ex['rows']:,} molecules")
PYSUM

echo >> "$SUMMARY"
cat "$SUMMARY"
say "done -- summary at $SUMMARY"
