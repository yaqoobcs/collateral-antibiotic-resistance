#!/usr/bin/env bash
# Reproduce every number, table and figure in the article, in order.
# Expects the two ARMD releases in ARMD_dataset/ (Stanford) and ARMD_UTSW_raw/ (UTSW), as
# downloaded from Dryad. Run from the repository root. Each step can also be run on its own.
set -euo pipefail
PY=${PY:-python}
R=results
mkdir -p $R

# 0. Rename UTSW files, columns and labels to the Stanford conventions.
$PY -m scripts.utsw_harmonise ARMD_UTSW_raw ARMD_UTSW_dataset

# 1. Cohort, features and per-antibiotic susceptibility models at each site (all patients).
$PY -m armd.run_analysis --config configs/full_run.json --data-dir ARMD_dataset \
    --results-dir $R/run_stanford --device cpu
$PY -m armd.run_analysis --config configs/full_run.json --data-dir ARMD_UTSW_dataset \
    --results-dir $R/run_utsw --device cpu

# 2. Target trial analysis: overlap screen, AIPW, weighting for missing follow-up,
#    sensitivity analyses and negative controls, after removing natural resistance.
TT_INTRINSIC=1 $PY -m scripts.tt_analysis ARMD_dataset $R/run_stanford $R/stanford_primary
TT_INTRINSIC=1 $PY -m scripts.tt_analysis ARMD_UTSW_dataset $R/run_utsw $R/utsw_primary

# 3. Overlap screen for every pair of treatment class and outcome class, and on smaller samples.
$PY -m scripts.tt_screen ARMD_dataset $R/run_stanford $R/screen/pairs_stanford.csv
$PY -m scripts.tt_screen ARMD_UTSW_dataset $R/run_utsw $R/screen/pairs_utsw.csv
$PY -m scripts.tt_screen ARMD_dataset $R/run_stanford $R/screen/sizes_stanford.csv --sample 5000,10000,20000,40000
$PY -m scripts.tt_screen ARMD_UTSW_dataset $R/run_utsw $R/screen/sizes_utsw.csv --sample 5000,10000,20000

# 4. Meta-analysis across sites and correction by the negative controls.
$PY -m scripts.tt_synthesis $R/synthesis stanford=$R/stanford_primary utsw=$R/utsw_primary

# 5. Hand the class costs to the decision rule and the class matrices to the benchmark.
for s in stanford utsw; do
  rm -rf $R/decision_$s && cp -r $R/run_$s $R/decision_$s
  $PY -m scripts.tt_prepare $R/${s}_primary $R/decision_$s $R/jbi_$s
done

# 6. Decision rule restricted to the laboratory panel, without WHO Reserve agents.
$PY -m scripts.antibiogram_reserve ARMD_dataset $R/decision_stanford
$PY -m scripts.antibiogram_reserve ARMD_UTSW_dataset $R/decision_utsw

# 7. Estimator benchmark (simulated outcomes, overlap stress test), estimator comparison on the
#    real data and the joint bootstrap of class ranks. JBI_JOBS sets the number of workers.
$PY -m scripts.jbi_benchmark $R/jbi_stanford real bootstrap overlap semisynthetic
$PY -m scripts.jbi_benchmark $R/jbi_utsw real bootstrap

# 8. Tables and figures.
$PY -m scripts.jbi_figures $R/jbi_stanford $R/tables_stanford
$PY -m scripts.jbi_figures $R/jbi_utsw $R/tables_utsw
$PY -m scripts.paper_figures $R figures

# 9. Blinded case sheet for the clinician review of the decision rule (Stanford).
$PY -m scripts.clinician_review_sample ARMD_dataset $R/decision_stanford $R/clinician_review_sheet.xlsx
