"""Overlap screen for every exposure-outcome class pair under the target-trial design.

Treatment is class A on days 0-14 after an index culture with a result for class B; the
outcome would be resistance to B at the next culture, but no outcome model is fitted and no
contrast is computed. For each pair the script reports the support (orders, treated) and the
clipped fraction of out-of-fold propensity scores. ``--sample N`` repeats the screen for the
diagonal pairs on a random sample of N patients, to ask whether more data creates overlap.

Run from the repository root:
    python -m scripts.tt_screen DATA_DIR RUN_DIR OUT_CSV [--sample 40000,80000,160000]
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("TT_NO_RUN", "1")

import numpy as np
import pandas as pd

data_dir, run_dir, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
samples = []
if "--sample" in sys.argv:
    samples = [int(x) for x in sys.argv[sys.argv.index("--sample") + 1].split(",")]

os.environ["TT_INTRINSIC"] = "1"
sys.argv = [sys.argv[0], data_dir, run_dir, os.path.dirname(out_csv) or "."]
import scripts.tt_analysis as T  # builds the cohort, covariates and exposures once  # noqa: E402
from armd import causal  # noqa: E402

CLIP, MIN_UNITS, MIN_ARM = 0.025, 400, 100
classes = sorted(T.d["drug_class"].dropna().unique())
treat_classes = sorted(T.expo["drug_class"].dropna().unique())
rng = np.random.default_rng(T.cfg.seed)
rows = []


def screen(a_cls, y_cls, keep_patients=None, label="all"):
    t, X = T.design(a_cls, outcome_class=y_cls)
    o = t["observed"].to_numpy()
    if keep_patients is not None:
        o = o & t["anon_id"].isin(keep_patients).to_numpy()
    a, g = t.loc[o, "a"].to_numpy(float), t.loc[o, "anon_id"].to_numpy()
    row = {"exposure": a_cls, "outcome": y_cls, "sample": label, "orders": int(o.sum()),
           "treated": int(a.sum()) if len(a) else 0}
    if o.sum() < MIN_UNITS or a.sum() < MIN_ARM or (1 - a).sum() < MIN_ARM:
        row["status"] = "insufficient support"
        return row
    pi = causal.crossfit_propensity(X[o], a, g, T.cfg.n_folds, T.cfg.seed, T.hgb)
    row["clipped"] = float(np.mean((pi < CLIP) | (pi > 1 - CLIP)))
    row["status"] = "estimable" if row["clipped"] <= 0.25 else "fails overlap"
    return row


if not samples:
    for a_cls in treat_classes:
        for y_cls in classes:
            r = screen(a_cls, y_cls)
            rows.append(r)
            print(f"{a_cls:<26} -> {y_cls:<26} {r['status']:<20} treated={r['treated']:>5} "
                  f"clip={r.get('clipped', float('nan')):.3f}", flush=True)
else:
    patients = T.df["anon_id"].unique()
    for n in samples:
        keep = set(rng.choice(patients, size=min(n, len(patients)), replace=False))
        for cls in classes:
            r = screen(cls, cls, keep, label=str(n))
            rows.append(r)
            print(f"n={n:>7} {cls:<26} {r['status']:<20} treated={r['treated']:>5} "
                  f"clip={r.get('clipped', float('nan')):.3f}", flush=True)

out = pd.DataFrame(rows)
out.to_csv(out_csv, index=False)
print(out["status"].value_counts().to_string())
