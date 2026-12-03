"""Estimator benchmark for the collateral-resistance analysis.

Four experiments, all run on the per-class matrices that ``scripts.tt_prepare`` links from
the target-trial analysis:

1. ``semisynthetic``: the real fluoroquinolone covariates and exposures, with outcomes drawn
   from a known model, so the true average effect is known. Compares the naive contrast,
   outcome regression, inverse probability weighting, AIPW (with and without cross-fitting,
   with gradient boosting or logistic nuisances), TMLE and DragonNet on bias, RMSE and
   interval coverage. Two outcome models: a tree ensemble and a logistic model.
2. ``overlap``: synthetic exposures of increasing strength on the same covariates. Measures
   how the clipped fraction relates to the bias and coverage of AIPW, which is the evidence
   behind the 25% overlap threshold.
3. ``real``: every estimator, nuisance learner and clipping choice on every estimable drug
   class in the real data, plus the spread of AIPW over ten fold seeds.
4. ``bootstrap``: a joint patient-level (Poisson) bootstrap of the class estimates that pass
   the overlap check, giving rank probabilities and pairwise contrasts.

Run from the repository root:
    python -m scripts.jbi_benchmark results/jbi [experiment ...]
"""

from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from armd.causal import _default_learner, aipw_influence, clustered_se

CLIP = 0.025
FOLDS = 5
SEED = 20240611
N_JOBS = int(os.environ.get("JBI_JOBS", "10"))
MAX_CLIPPED = 0.25


# --------------------------------------------------------------------------- learners
def hgb(seed=0):
    return _default_learner(seed)


def logreg(seed=0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def xgb_learner(seed=0):
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, n_jobs=1,
                             random_state=seed, eval_metric="logloss")


def stack(seed=0):
    """Stacked learner (a super learner with a logistic meta-learner on out-of-fold
    predictions of logistic regression, gradient boosting and XGBoost)."""
    from sklearn.ensemble import StackingClassifier
    return StackingClassifier(
        estimators=[("lr", logreg(seed)), ("gb", hgb(seed)), ("xgb", xgb_learner(seed))],
        final_estimator=LogisticRegression(max_iter=1000), cv=3, stack_method="predict_proba",
        n_jobs=1)


LEARNERS = {"hgb": hgb, "logistic": logreg, "xgboost": xgb_learner, "stack": stack}
STACK_REPS = int(os.environ.get("JBI_STACK_REPS", "50"))


def _fit_predict(Xtr, ytr, Xte, factory, seed):
    if len(np.unique(ytr)) < 2:
        return np.full(len(Xte), float(ytr.mean()) if len(ytr) else 0.0)
    m = factory(seed)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def folds(X, a, groups, seed):
    sp = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    return list(sp.split(X, a.astype(int), groups=groups))


def nuisances(X, a, y, groups, factory=hgb, seed=SEED, crossfit=True):
    """Out-of-fold propensity (unclipped) and arm-specific outcome predictions."""
    n = len(y)
    pi, m0, m1 = np.zeros(n), np.zeros(n), np.zeros(n)
    splits = folds(X, a, groups, seed) if crossfit else [(np.arange(n), np.arange(n))]
    for tr, te in splits:
        in1 = a[tr] == 1
        pi[te] = _fit_predict(X[tr], a[tr].astype(int), X[te], factory, seed)
        m1[te] = _fit_predict(X[tr][in1], y[tr][in1].astype(int), X[te], factory, seed)
        m0[te] = _fit_predict(X[tr][~in1], y[tr][~in1].astype(int), X[te], factory, seed)
    return pi, m0, m1


# --------------------------------------------------------------------------- estimators
def _ci(est, se):
    return est, se, est - 1.96 * se, est + 1.96 * se


def estimates(a, y, pi_raw, m0, m1, groups, clip=CLIP):
    """All estimators that share one set of nuisances. Returns name -> (est, se, lo, hi)."""
    pi = np.clip(pi_raw, clip, 1 - clip)
    out = {}
    naive = y[a == 1].mean() - y[a == 0].mean()
    out["naive"] = (naive, np.nan, np.nan, np.nan)
    out["outcome_regression"] = (float(np.mean(m1 - m0)), np.nan, np.nan, np.nan)
    # Hajek IPW; the interval treats the propensity as known, as is usual for this baseline.
    w1, w0 = a / pi, (1 - a) / (1 - pi)
    mu1, mu0 = (w1 * y).sum() / w1.sum(), (w0 * y).sum() / w0.sum()
    psi_ipw = w1 * (y - mu1) / w1.mean() - w0 * (y - mu0) / w0.mean()
    out["ipw"] = _ci(mu1 - mu0, clustered_se(psi_ipw, groups)[0])
    psi = aipw_influence(a, y, pi, m0, m1)
    out["aipw"] = _ci(float(psi.mean()), clustered_se(psi, groups)[0])
    out["tmle"] = tmle(a, y, pi, m0, m1, groups)
    # Overlap weights target the average effect in the overlap population (ATO), not the ATE.
    h1, h0 = a * (1 - pi), (1 - a) * pi
    ato = (h1 * y).sum() / h1.sum() - (h0 * y).sum() / h0.sum()
    out["overlap_weights_ato"] = (ato, np.nan, np.nan, np.nan)
    return out


def tmle(a, y, pi, m0, m1, groups, iters=50):
    """One-parameter logistic fluctuation on the clever covariate, then the plug-in."""
    eps_clip = 1e-6
    q0 = logit(np.clip(m0, eps_clip, 1 - eps_clip))
    q1 = logit(np.clip(m1, eps_clip, 1 - eps_clip))
    qa = np.where(a == 1, q1, q0)
    h = a / pi - (1 - a) / (1 - pi)
    eps = 0.0
    for _ in range(iters):
        p = expit(qa + eps * h)
        grad = np.sum(h * (y - p))
        hess = -np.sum(h * h * p * (1 - p))
        step = grad / hess
        eps -= step
        if abs(step) < 1e-10:
            break
    m1s = expit(q1 + eps / pi)
    m0s = expit(q0 - eps / (1 - pi))
    est = float(np.mean(m1s - m0s))
    psi = aipw_influence(a, y, pi, m0s, m1s)
    return _ci(est, clustered_se(psi - psi.mean() + est, groups)[0])


# --------------------------------------------------------------------------- DragonNet
def dragonnet(X, a, y, groups, seed=SEED, epochs=60, threads=None):
    """Cross-fitted DragonNet (shared trunk, propensity head, two outcome heads).

    Targeted regularization is included. Returns out-of-fold pi, m0, m1 so the network can
    be used as a plug-in estimator and inside AIPW.
    """
    import torch
    import torch.nn as nn
    if threads:
        torch.set_num_threads(threads)
    n = len(y)
    pi, m0, m1 = np.zeros(n), np.zeros(n), np.zeros(n)
    for k, (tr, te) in enumerate(folds(X, a, groups, seed)):
        torch.manual_seed(seed + k)
        rng = np.random.default_rng(seed + k)
        sc = StandardScaler().fit(X[tr])
        Xtr = np.nan_to_num(sc.transform(X[tr])).astype(np.float32)
        Xte = np.nan_to_num(sc.transform(X[te])).astype(np.float32)
        perm = rng.permutation(len(tr))
        nval = max(len(tr) // 10, 1)
        va, fi = perm[:nval], perm[nval:]
        d = X.shape[1]

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.trunk = nn.Sequential(nn.Linear(d, 200), nn.ELU(), nn.Linear(200, 200),
                                           nn.ELU(), nn.Linear(200, 200), nn.ELU())
                self.g = nn.Linear(200, 1)
                self.h0 = nn.Sequential(nn.Linear(200, 100), nn.ELU(), nn.Linear(100, 100),
                                        nn.ELU(), nn.Linear(100, 1))
                self.h1 = nn.Sequential(nn.Linear(200, 100), nn.ELU(), nn.Linear(100, 100),
                                        nn.ELU(), nn.Linear(100, 1))
                self.eps = nn.Parameter(torch.zeros(1))

            def forward(self, x):
                z = self.trunk(x)
                return self.g(z).squeeze(-1), self.h0(z).squeeze(-1), self.h1(z).squeeze(-1)

        net = Net()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        bce = nn.BCEWithLogitsLoss(reduction="none")
        T = {s: torch.from_numpy(v) for s, v in
             {"x": Xtr, "a": a[tr].astype(np.float32), "y": y[tr].astype(np.float32)}.items()}

        def loss_on(idx):
            x, aa, yy = T["x"][idx], T["a"][idx], T["y"][idx]
            g, l0, l1 = net(x)
            ly = torch.where(aa == 1, l1, l0)
            loss = bce(ly, yy).mean() + bce(g, aa).mean()
            p = torch.sigmoid(g).clamp(0.01, 0.99)
            q = torch.sigmoid(ly)
            hcl = aa / p - (1 - aa) / (1 - p)
            qt = (q + net.eps * hcl).clamp(1e-4, 1 - 1e-4)
            treg = (-(yy * torch.log(qt) + (1 - yy) * torch.log(1 - qt))).mean()
            return loss + 0.5 * treg

        best, best_state, bad = np.inf, None, 0
        for ep in range(epochs):
            net.train()
            order = rng.permutation(fi)
            for s in range(0, len(order), 512):
                b = torch.from_numpy(order[s:s + 512])
                opt.zero_grad()
                loss_on(b).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = float(loss_on(torch.from_numpy(va)))
            if v < best - 1e-4:
                best, bad = v, 0
                best_state = {kk: vv.clone() for kk, vv in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 6:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            g, l0, l1 = net(torch.from_numpy(Xte))
        pi[te], m0[te], m1[te] = (torch.sigmoid(g).numpy(), torch.sigmoid(l0).numpy(),
                                  torch.sigmoid(l1).numpy())
    return pi, m0, m1


# --------------------------------------------------------------------------- data
def load(out_dir, name):
    z = np.load(os.path.join(out_dir, name), allow_pickle=True)
    return z["X"].astype(np.float64), z["a"].astype(float), z["y"].astype(float), z["groups"]


def dgp_truth(X, a, y, kind, seed=SEED):
    """Baseline log-odds g(x) fitted once on the real unexposed outcomes, and an effect
    tau(x) on the log-odds scale that varies with g. Returns p0, p1 per unit."""
    if kind == "tree":
        m = HistGradientBoostingClassifier(max_iter=300, max_depth=5, learning_rate=0.05,
                                           random_state=seed)
    else:
        m = logreg()
    m.fit(X[a == 0], y[a == 0].astype(int))
    g = logit(np.clip(m.predict_proba(X)[:, 1], 0.01, 0.99))
    z = (g - g.mean()) / g.std()
    tau = 0.45 + 0.30 * z
    return expit(g), expit(g + tau), g


def summarise(rows, truth_col="truth"):
    df = pd.DataFrame(rows)
    df["err"] = df["est"] - df[truth_col]
    df["covered"] = ((df["lo"] <= df[truth_col]) & (df[truth_col] <= df["hi"])).astype(float)
    df.loc[df["lo"].isna(), "covered"] = np.nan
    keys = [c for c in ("dgp", "gamma", "estimator") if c in df.columns]
    agg = df.groupby(keys).agg(
        reps=("est", "size"), truth=(truth_col, "mean"), mean_est=("est", "mean"),
        bias=("err", "mean"), sd=("est", "std"),
        rmse=("err", lambda e: float(np.sqrt(np.mean(e ** 2)))),
        coverage=("covered", "mean"), ci_width=("hi", "mean"),
        clipped=("clipped", "mean")).reset_index()
    agg["ci_width"] = df.assign(w=df.hi - df.lo).groupby(keys)["w"].mean().to_numpy()
    return df, agg


# --------------------------------------------------------------------------- experiment 1
def _semisyn_rep(X, a, groups, p0, p1, dgp, r, with_neural):
    rng = np.random.default_rng(SEED + 1000 * r + (0 if dgp == "tree" else 7))
    y = rng.binomial(1, np.where(a == 1, p1, p0)).astype(float)
    truth = float(np.mean(p1 - p0))
    seed = SEED + r
    rows = []

    def add(prefix, pi_raw, m0, m1, which=None):
        clipped = float(np.mean((pi_raw < CLIP) | (pi_raw > 1 - CLIP)))
        for k, v in estimates(a, y, pi_raw, m0, m1, groups).items():
            if which and k not in which:
                continue
            name = k if prefix is None else f"{k}[{prefix}]"
            rows.append({"dgp": dgp, "rep": r, "estimator": name, "truth": truth,
                         "est": v[0], "se": v[1], "lo": v[2], "hi": v[3], "clipped": clipped})

    add(None, *nuisances(X, a, y, groups, hgb, seed))
    add("logistic", *nuisances(X, a, y, groups, logreg, seed),
        which={"outcome_regression", "ipw", "aipw", "tmle"})
    add("no_crossfit", *nuisances(X, a, y, groups, hgb, seed, crossfit=False),
        which={"aipw", "tmle"})
    if r < STACK_REPS:
        add("stack", *nuisances(X, a, y, groups, stack, seed),
            which={"outcome_regression", "ipw", "aipw", "tmle"})
    if with_neural:
        pi, m0, m1 = dragonnet(X, a, y, groups, seed, threads=1)
        add("dragonnet", pi, m0, m1, which={"outcome_regression", "aipw", "tmle"})
    return rows


def exp_semisynthetic(out_dir, reps=100, neural_reps=30):
    X, a, _, groups = load(out_dir, "matrix_target.npz")
    _, _, y_real, _ = load(out_dir, "matrix_target.npz")
    rows = []
    for dgp in ("tree", "logistic"):
        p0, p1, _ = dgp_truth(X, a, y_real, dgp)
        t0 = time.time()
        res = Parallel(n_jobs=N_JOBS, verbose=0)(
            delayed(_semisyn_rep)(X, a, groups, p0, p1, dgp, r, r < neural_reps)
            for r in range(reps))
        rows += [x for rr in res for x in rr]
        print(f"semisynthetic {dgp}: {reps} reps in {time.time() - t0:.0f}s, "
              f"truth {np.mean(p1 - p0):.4f}", flush=True)
    raw, agg = summarise(rows)
    raw.to_csv(os.path.join(out_dir, "semisynthetic_raw.csv"), index=False)
    agg.to_csv(os.path.join(out_dir, "semisynthetic_summary.csv"), index=False)
    print(agg.to_string(index=False))


# --------------------------------------------------------------------------- experiment 2
def _overlap_rep(X, groups, s, p0g, gamma, r, prevalence=0.14):
    rng = np.random.default_rng(SEED + 31 * r + int(100 * gamma))
    # Intercept chosen so the exposure prevalence stays near 14% at every strength.
    lin = gamma * s
    c = _intercept_for(lin, prevalence)
    pa = expit(c + lin)
    a = rng.binomial(1, pa).astype(float)
    g = logit(p0g)
    tau = 0.45 + 0.30 * (g - g.mean()) / g.std()
    p0, p1 = expit(g), expit(g + tau)
    y = rng.binomial(1, np.where(a == 1, p1, p0)).astype(float)
    truth = float(np.mean(p1 - p0))
    pi_raw, m0, m1 = nuisances(X, a, y, groups, hgb, SEED + r)
    clipped = float(np.mean((pi_raw < CLIP) | (pi_raw > 1 - CLIP)))
    true_clipped = float(np.mean((pa < CLIP) | (pa > 1 - CLIP)))
    rows = []
    for k, v in estimates(a, y, pi_raw, m0, m1, groups).items():
        if k in ("aipw", "ipw", "tmle", "outcome_regression"):
            rows.append({"gamma": gamma, "rep": r, "estimator": k, "truth": truth,
                         "est": v[0], "se": v[1], "lo": v[2], "hi": v[3],
                         "clipped": clipped, "true_clipped": true_clipped})
    return rows


def _intercept_for(lin, prevalence):
    lo, hi = -30.0, 30.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if expit(mid + lin).mean() > prevalence:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def exp_overlap(out_dir, reps=40, gammas=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)):
    X, a, y, groups = load(out_dir, "matrix_target.npz")
    # Confounding direction taken from the real data: the out-of-fold logit of the real
    # fluoroquinolone propensity, standardised; the outcome depends on the same covariates.
    pi_real, _, _ = nuisances(X, a, y, groups, hgb, SEED)
    s = logit(np.clip(pi_real, 1e-4, 1 - 1e-4))
    s = (s - s.mean()) / s.std()
    p0, _, _ = dgp_truth(X, a, y, "tree")
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(_overlap_rep)(X, groups, s, p0, gm, r)
                                  for gm in gammas for r in range(reps))
    rows = [x for rr in res for x in rr]
    print(f"overlap stress: {len(res)} fits in {time.time() - t0:.0f}s", flush=True)
    raw, agg = summarise(rows)
    tc = raw.groupby(["gamma", "estimator"])["true_clipped"].mean().to_numpy()
    agg["true_clipped"] = tc
    raw.to_csv(os.path.join(out_dir, "overlap_stress_raw.csv"), index=False)
    agg.to_csv(os.path.join(out_dir, "overlap_stress_summary.csv"), index=False)
    print(agg.to_string(index=False))


# --------------------------------------------------------------------------- experiment 3
def _real_class(out_dir, label, fname, neural):
    X, a, y, groups = load(out_dir, fname)
    rows = []

    def add(spec, pi_raw, m0, m1, clip=CLIP, which=None):
        clipped = float(np.mean((pi_raw < clip) | (pi_raw > 1 - clip)))
        for k, v in estimates(a, y, pi_raw, m0, m1, groups, clip).items():
            if which and k not in which:
                continue
            rows.append({"drug_class": label, "spec": spec, "estimator": k, "est": v[0],
                         "se": v[1], "lo": v[2], "hi": v[3], "clipped": clipped,
                         "n": len(y), "exposed": int(a.sum())})

    base = nuisances(X, a, y, groups, hgb, SEED)
    add("hgb_clip0.025", *base)
    add("hgb_clip0.01", *base, clip=0.01, which={"ipw", "aipw", "tmle"})
    add("hgb_clip0.05", *base, clip=0.05, which={"ipw", "aipw", "tmle"})
    add("logistic", *nuisances(X, a, y, groups, logreg, SEED), which={"outcome_regression", "ipw", "aipw", "tmle"})
    add("xgboost", *nuisances(X, a, y, groups, xgb_learner, SEED), which={"outcome_regression", "ipw", "aipw", "tmle"})
    # Trimming (Crump-style, 0.05-0.95) changes the population; reported as such.
    pi_raw = base[0]
    keep = (pi_raw >= 0.05) & (pi_raw <= 0.95)
    if keep.sum() > 50 and len(np.unique(a[keep])) == 2:
        psi = aipw_influence(a[keep], y[keep], np.clip(pi_raw[keep], CLIP, 1 - CLIP),
                             base[1][keep], base[2][keep])
        e, se = float(psi.mean()), clustered_se(psi, groups[keep])[0]
        rows.append({"drug_class": label, "spec": "hgb_trim0.05", "estimator": "aipw_trimmed",
                     "est": e, "se": se, "lo": e - 1.96 * se, "hi": e + 1.96 * se,
                     "clipped": float(1 - keep.mean()), "n": int(keep.sum()),
                     "exposed": int(a[keep].sum())})
    seeds = []
    for k in range(10):
        p, q0, q1 = nuisances(X, a, y, groups, hgb, SEED + 101 * (k + 1))
        seeds.append(float(aipw_influence(a, y, np.clip(p, CLIP, 1 - CLIP), q0, q1).mean()))
    rows.append({"drug_class": label, "spec": "hgb_10_fold_seeds", "estimator": "aipw_seed_sd",
                 "est": float(np.mean(seeds)), "se": float(np.std(seeds, ddof=1)),
                 "lo": float(np.min(seeds)), "hi": float(np.max(seeds)),
                 "clipped": np.nan, "n": len(y), "exposed": int(a.sum())})
    if neural:
        add("dragonnet", *dragonnet(X, a, y, groups, SEED, threads=1),
            which={"outcome_regression", "aipw", "tmle"})
    return rows


def exp_real(out_dir):
    meta = json.load(open(os.path.join(out_dir, "matrices.json")))["classes"]
    jobs = [(k, v["file"]) for k, v in meta.items() if k != "target"]
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(_real_class)(out_dir, k, f, True) for k, f in jobs)
    rows = [x for rr in res for x in rr]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "real_estimator_comparison.csv"), index=False)
    print(f"real data: {len(jobs)} classes in {time.time() - t0:.0f}s")
    piv = df[df.spec.isin(["hgb_clip0.025"])].pivot(index="drug_class", columns="estimator", values="est")
    print(piv.round(3).to_string())


# --------------------------------------------------------------------------- experiment 4
def exp_bootstrap(out_dir, draws=2000):
    meta = json.load(open(os.path.join(out_dir, "matrices.json")))["classes"]
    per = {}
    for k, v in meta.items():
        if k == "target":
            continue
        X, a, y, groups = load(out_dir, v["file"])
        pi_raw, m0, m1 = nuisances(X, a, y, groups, hgb, SEED)
        clipped = float(np.mean((pi_raw < CLIP) | (pi_raw > 1 - CLIP)))
        if clipped > MAX_CLIPPED:
            continue
        psi = aipw_influence(a, y, np.clip(pi_raw, CLIP, 1 - CLIP), m0, m1)
        s = pd.DataFrame({"g": groups, "psi": psi}).groupby("g")["psi"].agg(["sum", "size"])
        per[k] = s
        print(f"{k:<28} AIPW {psi.mean():+.4f} clipped {clipped:.3f}", flush=True)
    patients = sorted(set().union(*[set(s.index) for s in per.values()]))
    idx = {p: i for i, p in enumerate(patients)}
    rng = np.random.default_rng(SEED)
    classes = list(per)
    per_idx = {c: np.array([idx[p] for p in per[c].index]) for c in classes}
    B = np.zeros((draws, len(classes)))
    for d in range(draws):
        w = rng.poisson(1.0, len(patients)).astype(float)
        for j, c in enumerate(classes):
            ww = w[per_idx[c]]
            B[d, j] = ((ww * per[c]["sum"].to_numpy()).sum()
                       / max((ww * per[c]["size"].to_numpy()).sum(), 1))
    ranks = (-B).argsort(axis=1).argsort(axis=1) + 1
    point = {c: per[c]["sum"].sum() / per[c]["size"].sum() for c in classes}
    rows = []
    for j, c in enumerate(classes):
        rows.append({"drug_class": c, "aipw": point[c],
                     "boot_lo": float(np.percentile(B[:, j], 2.5)),
                     "boot_hi": float(np.percentile(B[:, j], 97.5)),
                     "median_rank": float(np.median(ranks[:, j])),
                     **{f"p_rank_{r}": float(np.mean(ranks[:, j] == r)) for r in range(1, len(classes) + 1)}})
    pd.DataFrame(rows).sort_values("aipw", ascending=False).to_csv(
        os.path.join(out_dir, "class_rank_bootstrap.csv"), index=False)
    pair = []
    for i, ci in enumerate(classes):
        for j, cj in enumerate(classes):
            if i < j:
                dlt = B[:, i] - B[:, j]
                pair.append({"class_a": ci, "class_b": cj, "diff": point[ci] - point[cj],
                             "lo": float(np.percentile(dlt, 2.5)), "hi": float(np.percentile(dlt, 97.5)),
                             "p_a_greater": float(np.mean(dlt > 0))})
    pd.DataFrame(pair).to_csv(os.path.join(out_dir, "class_pairwise_bootstrap.csv"), index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    # Re-import under the package name so joblib workers can unpickle these functions
    # (functions defined in __main__ are not importable by the worker processes).
    from scripts import jbi_benchmark as _m
    experiments = {"semisynthetic": _m.exp_semisynthetic, "overlap": _m.exp_overlap,
                   "real": _m.exp_real, "bootstrap": _m.exp_bootstrap}
    out = sys.argv[1]
    which = sys.argv[2:] or ["real", "bootstrap", "overlap", "semisynthetic"]
    for w in which:
        print(f"=== {w}", flush=True)
        experiments[w](out)
