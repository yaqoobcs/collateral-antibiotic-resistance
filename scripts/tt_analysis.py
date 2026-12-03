"""Target-trial analysis of collateral resistance (time zero at the index culture).

For every class with enough treated and untreated index cultures:

1. overlap screen on out-of-fold propensity scores (no outcome model);
2. cross-fitted AIPW among index cultures with an outcome culture (the observed population);
3. the same, reweighted by the inverse probability of having an outcome culture
   (censoring weights, modelled on all index cultures from baseline covariates);
4. sensitivity analyses: treatment on days 0-3 only, new users (no class exposure in the 90
   days before the index culture), and an outcome culture sharing an organism with the index.

For the fluoroquinolones it also reports balance, the E-value, a negative control outcome
(nitrofuran resistance) and a negative control exposure (glycopeptides, with fluoroquinolone
resistance in Gram-negative isolates as the outcome). Set ``TT_INTRINSIC=1`` to remove
expected resistant phenotypes (EUCAST) first, as in the paper. Covariates are everything recorded at or before the index culture:
the base block, the 90-day prior exposure indicators, deprivation, comorbidity, the
laboratory and vital-sign summaries, and the index isolate's own result for the class.

Run from the repository root:
    python -m scripts.tt_analysis DATA_DIR RUN_DIR OUT_DIR
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

from armd import causal, cohort as cohort_mod, dataio
from armd.config import Config
from armd.drugclass import map_series
from armd.features import CATEGORICAL_COLS, TabularEncoder, group_organisms, temporal_split
from armd.labels import order_organisms
from armd.target_trial import class_cultures, trial_rows
from scripts.jbi_benchmark import _fit_predict, folds, hgb

data_dir, run_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out_dir, exist_ok=True)
W, W_SHORT, H = 14, 3, 365
CLIP, MAX_CLIPPED, MIN_ARM = 0.025, 0.25, 100
TARGET, CONTROL = "Fluoroquinolone", "Nitrofuran"

cfg_d = json.load(open(os.path.join(run_dir, "config.json")))
cfg = Config(**{k: v for k, v in cfg_d.items() if k in Config.__dataclass_fields__})
cfg.sample_n_patients = None
rng = np.random.default_rng(cfg.seed)
coh = cohort_mod.build(cfg, data_dir, rng)
df, d = coh.frame, coh.definitive
if os.environ.get("TT_INTRINSIC") == "1":
    # Outcome and index results defined only over organism-agent pairs without expected
    # (intrinsic) resistance; the covariates are unchanged.
    from armd.intrinsic import drop_expected_resistant
    n0 = len(d)
    d, removed = drop_expected_resistant(d)
    removed.to_csv(os.path.join(out_dir, "intrinsic_removed.csv"), index=False)
    print(f"expected-resistant results removed: {n0 - len(d):,} of {n0:,}", flush=True)
train_idx, _, _ = temporal_split(df["order_year"].to_numpy(), cfg.temporal_cutoff_year,
                                 df["anon_id"].to_numpy(), cfg.val_fraction, rng,
                                 cfg.group_by_patient)
df["organism_g"] = group_organisms(df, train_idx, cfg.top_k_organisms)
Xb = TabularEncoder(coh.base_numeric_cols, list(CATEGORICAL_COLS)).fit(df, train_idx).transform(df)
Xs = TabularEncoder(coh.sev_cols, []).fit(df, train_idx).transform(df)
Xe = df[coh.expo_cols].to_numpy(dtype=np.float32)
Xall = np.concatenate([Xb, Xe, Xs], axis=1).astype(np.float64)
first_row = pd.Series(np.arange(len(df)), index=df["order_proc_id_coded"]).groupby(level=0).first()

expo = dataio.load_table(data_dir, "microbiology_cultures_antibiotic_class_exposure.csv",
                         usecols=["order_proc_id_coded", "medication_name", "time_to_culturetime"])
expo["time_to_culturetime"] = pd.to_numeric(expo["time_to_culturetime"], errors="coerce")
expo = expo[(expo["time_to_culturetime"] >= 0) & (expo["time_to_culturetime"] <= W + H + 5)]
expo["drug_class"] = map_series(expo["medication_name"]).values
expo = expo.dropna(subset=["drug_class"])
prior = coh.exposure_window
orgs = order_organisms(d)


def design(cls, window=W, outcome_class=None, dd=None):
    """Trial rows joined to covariates; adds the index result for the outcome class."""
    dd = d if dd is None else dd
    t = trial_rows(dd, expo, cls, window_days=window, horizon_days=H, outcome_class=outcome_class)
    t = t[t["order_proc_id_coded"].isin(first_row.index)].reset_index(drop=True)
    idx_res = class_cultures(dd, outcome_class or cls).set_index("order_proc_id_coded")["resistant"]
    r = first_row.loc[t["order_proc_id_coded"]].to_numpy()
    X = np.column_stack([Xall[r], t["order_proc_id_coded"].map(idx_res).to_numpy(float)])
    return t, X


def nuis(X, a, y, groups, seed):
    n = len(a)
    pi, m0, m1 = np.zeros(n), np.zeros(n), np.zeros(n)
    for tr, te in folds(X, a, groups, seed):
        in1 = a[tr] == 1
        pi[te] = _fit_predict(X[tr], a[tr].astype(int), X[te], hgb, seed)
        m1[te] = _fit_predict(X[tr][in1], y[tr][in1].astype(int), X[te], hgb, seed)
        m0[te] = _fit_predict(X[tr][~in1], y[tr][~in1].astype(int), X[te], hgb, seed)
    return pi, m0, m1


def censoring_weights(t, X, seed):
    """1 / P(outcome culture observed | baseline), cross-fitted on all index cultures."""
    obs = t["observed"].to_numpy(float)
    g = t["anon_id"].to_numpy()
    p = np.zeros(len(obs))
    for tr, te in folds(X, obs, g, seed):
        p[te] = _fit_predict(X[tr], obs[tr].astype(int), X[te], hgb, seed)
    p = np.clip(p, 0.01, 1.0)
    return 1.0 / p, p


def summarise(label, a, y, groups, pi_raw, m0, m1, w=None):
    pi = np.clip(pi_raw, CLIP, 1 - CLIP)
    psi = causal.aipw_influence(a, y, pi, m0, m1)
    if w is None:
        est = float(psi.mean())
        se = causal.clustered_se(psi, groups)[0]
    else:
        w = w / w.mean()
        est = float(np.sum(w * psi) / np.sum(w))
        se = causal.clustered_se(w * (psi - est), groups)[0]
    base = float(y[a == 0].mean())
    return {"analysis": label, "n": int(len(a)), "patients": int(len(np.unique(groups))),
            "exposed": int(a.sum()), "clipped": float(np.mean((pi_raw < CLIP) | (pi_raw > 1 - CLIP))),
            "naive": float(y[a == 1].mean() - y[a == 0].mean()), "baseline_risk": base,
            "estimate": est, "se": se, "lo": est - 1.96 * se, "hi": est + 1.96 * se,
            "e_value_point": causal.e_value_point(est, base),
            "e_value_bound": causal.e_value_bound(est, est - 1.96 * se, est + 1.96 * se, base)}


def main():
    rows, extra = [], {}
    for cls in sorted(d["drug_class"].dropna().unique()):
        t, X = design(cls)
        o = t["observed"].to_numpy()
        if o.sum() < 400:
            continue
        to, Xo = t[o].reset_index(drop=True), X[o]
        a, y, g = to["a"].to_numpy(float), to["y"].to_numpy(float), to["anon_id"].to_numpy()
        if a.sum() < MIN_ARM or (1 - a).sum() < MIN_ARM or len(np.unique(y)) < 2:
            continue
        # 1. overlap screen: propensity only
        pi_screen = causal.crossfit_propensity(Xo, a, g, cfg.n_folds, cfg.seed, hgb)
        clipped = float(np.mean((pi_screen < CLIP) | (pi_screen > 1 - CLIP)))
        passes = clipped <= MAX_CLIPPED
        # 2-3. estimation, observed population and censoring-weighted
        pi, m0, m1 = nuis(Xo, a, y, g, cfg.seed)
        r = summarise("primary", a, y, g, pi, m0, m1)
        wc, pobs = censoring_weights(t, X, cfg.seed)
        rw = summarise("ipcw", a, y, g, pi, m0, m1, w=wc[o])
        rw["observed_share"] = float(o.mean())
        out = [r, rw]
        # 4. sensitivity analyses
        t3, X3 = design(cls, window=W_SHORT)
        o3 = t3["observed"].to_numpy()
        a3, y3, g3 = t3.loc[o3, "a"].to_numpy(float), t3.loc[o3, "y"].to_numpy(float), t3.loc[o3, "anon_id"].to_numpy()
        if a3.sum() >= MIN_ARM:
            out.append(summarise("window_0_3", a3, y3, g3, *nuis(X3[o3], a3, y3, g3, cfg.seed)))
        prior_cls = set(prior.loc[prior["drug_class"] == cls, "order_proc_id_coded"])
        nu = ~to["order_proc_id_coded"].isin(prior_cls).to_numpy()
        if a[nu].sum() >= MIN_ARM:
            out.append(summarise("new_users", a[nu], y[nu], g[nu], *nuis(Xo[nu], a[nu], y[nu], g[nu], cfg.seed)))
        same = np.array([bool(orgs.get(i, frozenset()) & orgs.get(j, frozenset()))
                         for i, j in zip(to["order_proc_id_coded"], to["next_order"])])
        if a[same].sum() >= MIN_ARM:
            out.append(summarise("same_organism", a[same], y[same], g[same],
                                 *nuis(Xo[same], a[same], y[same], g[same], cfg.seed)))
        for x in out:
            x.update({"drug_class": cls, "screen_clipped": clipped, "passes_screen": passes})
        rows += out
        np.savez_compressed(os.path.join(out_dir, f"tt_{cls.lower().replace(' ', '_')}.npz"),
                            X=Xo, a=a, y=y, groups=g.astype(str), pi=pi, m0=m0, m1=m1,
                            w_cens=wc[o], X_all=X, observed=o, groups_all=t["anon_id"].astype(str).to_numpy())
        print(f"{cls:<26} n={r['n']:>6} exp={r['exposed']:>5} clip={clipped:.3f} "
              f"rd={r['estimate']:+.3f} ({r['lo']:+.3f},{r['hi']:+.3f}) ipcw={rw['estimate']:+.3f}", flush=True)

        if cls == TARGET:
            pic = np.clip(pi, CLIP, 1 - CLIP)
            wts = np.where(a == 1, 1 / pic, 1 / (1 - pic))
            s0 = causal.standardised_differences(Xo, a)
            s1 = causal.standardised_differences(Xo, a, weights=wts)
            extra["balance"] = {"max_smd_unadjusted": float(np.nanmax(np.abs(s0))),
                                "max_smd_weighted": float(np.nanmax(np.abs(s1))),
                                "n_above_0.1_weighted": int(np.nansum(np.abs(s1) > 0.1)),
                                "n_covariates": int(Xo.shape[1])}
            tn, Xn = design(TARGET, outcome_class=CONTROL)
            on = tn["observed"].to_numpy()
            an, yn, gn = tn.loc[on, "a"].to_numpy(float), tn.loc[on, "y"].to_numpy(float), tn.loc[on, "anon_id"].to_numpy()
            nc = summarise("negative_control", an, yn, gn, *nuis(Xn[on], an, yn, gn, cfg.seed + 1))
            nc.update({"drug_class": f"{TARGET} -> {CONTROL}", "screen_clipped": np.nan, "passes_screen": np.nan})
            rows.append(nc)
            print(f"   negative control {nc['estimate']:+.3f} ({nc['lo']:+.3f},{nc['hi']:+.3f})", flush=True)
            # Second negative control, of a different kind: treatment with a glycopeptide, which
            # has no activity against Gram-negative bacteria, and fluoroquinolone resistance in
            # Gram-negative isolates at the outcome culture.
            from armd.intrinsic import GRAM_NEG
            gn = d["organism"].astype(str).str.upper().map(lambda o: any(x in o for x in GRAM_NEG))
            d_gn = d[(d["drug_class"] != TARGET) | gn]
            tg, Xg = design("Glycopeptide", outcome_class=TARGET, dd=d_gn)
            og = tg["observed"].to_numpy()
            ag, yg, gg = tg.loc[og, "a"].to_numpy(float), tg.loc[og, "y"].to_numpy(float), tg.loc[og, "anon_id"].to_numpy()
            if ag.sum() >= 30:
                pg = causal.crossfit_propensity(Xg[og], ag, gg, cfg.n_folds, cfg.seed, hgb)
                nc2 = summarise("negative_control_exposure", ag, yg, gg, *nuis(Xg[og], ag, yg, gg, cfg.seed + 2))
                nc2.update({"drug_class": f"Glycopeptide -> {TARGET} (Gram-negative)",
                            "screen_clipped": float(np.mean((pg < CLIP) | (pg > 1 - CLIP))), "passes_screen": np.nan})
                rows.append(nc2)
                print(f"   negative control exposure {nc2['estimate']:+.3f} ({nc2['lo']:+.3f},{nc2['hi']:+.3f})"
                      f" treated {int(ag.sum())} clipped {nc2['screen_clipped']:.3f}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "tt_results.csv"), index=False)
    json.dump(extra, open(os.path.join(out_dir, "tt_extra.json"), "w"), indent=2)
    print(res[res.analysis.isin(["primary", "ipcw"])][["drug_class", "analysis", "n", "exposed", "screen_clipped",
                                                        "estimate", "lo", "hi"]].round(3).to_string(index=False))


if os.environ.get("TT_NO_RUN") != "1":
    main()
