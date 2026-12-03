# Collateral antibiotic resistance with overlap screening and target trial emulation

Analysis code for the article *Causal estimation of collateral antibiotic resistance from
health records with overlap screening and target trial emulation*.

The code estimates the **collateral cost** of an antibiotic class: how much giving the class
now raises the probability that the patient's next culture is resistant to it. It does this
for every class at two health systems and reports an estimate only where the data can
support one.

1. **Target trial design.** Each class is arranged as an emulated trial. Time zero is the
   index culture, covariates are measured at or before it, treatment is any use of the class
   on days 0 to 14, and the outcome is resistance at the first later culture with a result for
   the class, more than 14 and at most 379 days after the index. Results that are resistant by
   nature (EUCAST expected resistant phenotypes) are removed first.
2. **Overlap screen.** Before any outcome is used, out-of-fold propensity scores are fitted and
   a class passes only if at most 25% of index cultures have a score outside [0.025, 0.975].
   Classes that fail are reported as not estimable.
3. **Estimation and bias checks.** Classes that pass are estimated by cross-fitted augmented
   inverse probability weighting (AIPW) with patient-grouped folds and patient-clustered
   intervals, with weighting for missing follow-up, three sensitivity analyses, a negative
   control outcome, a negative control exposure, balance and E-values.
4. **Synthesis.** Random-effects meta-analysis across the two sites, correction by each
   negative control, and a joint patient-level bootstrap of the class ranks.
5. **Benchmark.** Eight estimators compared on the real covariates and real treatment
   decisions with simulated outcomes, and an overlap stress test.
6. **Decision rule.** Each candidate antibiotic is scored by
   `λ × P(failure now) + (1 − λ) × collateral cost of its class`, with candidates restricted
   to the laboratory panel and without WHO AWaRe Reserve agents.

## Repository layout

| Path | Contents |
|---|---|
| `armd/` | The library: data loading, cohort construction, drug-class mapping, features, causal estimators, the decision rule and the per-antibiotic susceptibility models. |
| `armd/target_trial.py` | Builds the emulated trial for one class (index cultures, treatment window, outcome culture). |
| `armd/intrinsic.py` | EUCAST expected resistant phenotypes and their removal. |
| `armd/synthetic.py` | Generates a synthetic ARMD-shaped release so the pipeline runs without the real data. |
| `scripts/` | One script per analysis step, run in the order given in `run_all.sh`. |
| `configs/full_run.json` | The configuration used for the article (seed 20240611). |
| `tests/` | Unit and integration tests on synthetic data. |

| Script | Step |
|---|---|
| `utsw_harmonise.py` | Renames UTSW files, columns, antibiotic spellings and organism labels to the Stanford conventions. |
| `tt_analysis.py` | Target trial analysis for every class, with the overlap screen, AIPW, sensitivity analyses and negative controls. |
| `tt_screen.py` | Overlap screen for every treatment and outcome class pair, and on random samples of patients. |
| `tt_synthesis.py` | Meta-analysis across sites and negative control correction. |
| `tt_prepare.py` | Passes the class costs to the decision rule and the class matrices to the benchmark. |
| `antibiogram_reserve.py` | Decision rule on the laboratory panel, and the comparison with the cumulative antibiogram. |
| `jbi_benchmark.py` | Simulation benchmark, overlap stress test, estimator comparison and rank bootstrap. |
| `jbi_figures.py` | Benchmark and robustness tables. |
| `paper_figures.py` | Figures 2 and 3 of the article. |
| `clinician_review_sample.py` | Blinded case sheet for the clinician review of the decision rule. |

## Installation

```bash
conda env create -f environment.yml
conda activate armd_env
pip install -e .
```

The article's results were produced on the CPU with Python 3.11, pandas 3.0, NumPy 2.4,
scikit-learn 1.9 and XGBoost 3.2. On macOS, XGBoost must be imported before PyTorch because
both ship an OpenMP runtime; `armd/__init__.py` handles this, so keep its import order.

## Checking the installation without the data

```bash
pytest -q                               # about 130 tests on synthetic data
python -m armd.run_analysis --smoke     # whole pipeline on a generated release
```

## Data

The data are not redistributed here. Download both releases of the Antibiotic Resistance
Microbiology Dataset (ARMD) from Dryad under the terms set by their authors:

- Stanford: https://doi.org/10.5061/dryad.jq2bvq8kp (described in *Sci Data* 2025; 12: 1299,
  https://doi.org/10.1038/s41597-025-05649-7). Put the CSV files in `ARMD_dataset/`.
- UT Southwestern: https://doi.org/10.5061/dryad.0rxwdbsd5. Put the CSV files in
  `ARMD_UTSW_raw/`; step 0 writes the harmonised copy to `ARMD_UTSW_dataset/`.

## Reproducing the article

```bash
./run_all.sh
```

runs every step in order and writes all outputs under `results/` and the figures under
`figures/`. The comments in `run_all.sh` say which step produces which result. The full run
takes several hours on a 24-core workstation; the benchmark (step 7) is the longest part, and
`JBI_JOBS` sets its number of parallel workers.

| Article | Output |
|---|---|
| Table 2, overlap screen and collateral costs | `results/{stanford,utsw}_primary/tt_results.csv` |
| Sensitivity analyses, negative controls, balance | same files (`analysis` column) and `tt_extra.json` |
| Pair screen and sample-size check | `results/screen/` |
| Meta-analysis and corrected estimates | `results/synthesis/` |
| Table 3, benchmark; overlap stress test | `results/jbi_stanford/semisynthetic_summary.csv`, `overlap_stress_summary.csv` |
| Screen verdicts under four propensity models | `results/tables_{stanford,utsw}/table3_real_robustness.csv` |
| Class ranks | `results/jbi_{stanford,utsw}/class_rank_bootstrap.csv` |
| Decision rule | `results/decision_{stanford,utsw}/decision_frontier_panel.csv` |
| Figures 2 and 3 | `figures/forest.pdf`, `figures/overlap_stress.pdf` |

