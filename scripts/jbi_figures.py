"""Tables and figures for the benchmark experiments (outputs of ``scripts.jbi_benchmark``).

Run from the repository root:
    python -m scripts.jbi_figures results/jbi figures_out
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

res, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})

LABEL = {
    "naive": "Naive difference", "outcome_regression": "Outcome regression (GB)",
    "ipw": "IPW (GB)", "aipw": "AIPW, cross-fitted (GB)", "tmle": "TMLE (GB)",
    "aipw[no_crossfit]": "AIPW, no cross-fitting (GB)", "tmle[no_crossfit]": "TMLE, no cross-fitting (GB)",
    "outcome_regression[logistic]": "Outcome regression (LR)", "ipw[logistic]": "IPW (LR)",
    "aipw[logistic]": "AIPW (LR)", "tmle[logistic]": "TMLE (LR)",
    "outcome_regression[dragonnet]": "DragonNet plug-in", "aipw[dragonnet]": "AIPW (DragonNet)",
    "tmle[dragonnet]": "TMLE (DragonNet)",
    "outcome_regression[stack]": "Outcome regression (stacked)", "ipw[stack]": "IPW (stacked)",
    "aipw[stack]": "AIPW (stacked)", "tmle[stack]": "TMLE (stacked)",
}
# Overlap weights target the overlap population, not the average treatment effect whose
# true value the benchmark knows, so they are left out of the benchmark table and figure.
ORDER = list(LABEL)

# ------------------------------------------------------------------ semi-synthetic
p = os.path.join(res, "semisynthetic_summary.csv")
if os.path.exists(p):
    s = pd.read_csv(p)
    s = s[s.estimator.isin(ORDER)].copy()
    s["order"] = s.estimator.map(ORDER.index)
    rows = []
    for est in ORDER:
        r = {"Estimator": LABEL[est]}
        for dgp in ("tree", "logistic"):
            x = s[(s.estimator == est) & (s.dgp == dgp)]
            if not len(x):
                continue
            x = x.iloc[0]
            r[f"{dgp}_bias"] = x.bias
            r[f"{dgp}_rmse"] = x.rmse
            r[f"{dgp}_cov"] = x.coverage
            r[f"{dgp}_width"] = x.ci_width
            r[f"{dgp}_reps"] = int(x.reps)
        rows.append(r)
    t2 = pd.DataFrame(rows)
    t2.to_csv(os.path.join(out, "table2_semisynthetic.csv"), index=False)
    print(t2.round(4).to_string(index=False))
    print("truth:", s.groupby("dgp")["truth"].first().round(4).to_dict())

    show = [e for e in ORDER if e != "naive"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), sharey=True)
    for ax, metric, xl in ((axes[0], "bias", "Bias (risk difference)"),
                           (axes[1], "coverage", "95% interval coverage")):
        for k, (dgp, mk, col) in enumerate((("tree", "o", "#1f4e79"), ("logistic", "s", "#c55a11"))):
            x = s[s.dgp == dgp].set_index("estimator").reindex(show)
            yy = np.arange(len(show)) + (k - 0.5) * 0.3
            ax.scatter(x[metric], yy, marker=mk, color=col, s=22, label=f"{dgp.capitalize()} scenario", zorder=3)
        ax.axvline(0 if metric == "bias" else 0.95, color="grey", ls="--", lw=0.8)
        ax.set_xlabel(xl)
    axes[0].set_yticks(range(len(show)))
    axes[0].set_yticklabels([LABEL[e] for e in show])
    axes[0].invert_yaxis()
    axes[1].set_xlim(0, 1.02)
    axes[0].legend(frameon=False, loc="lower right", fontsize=8, scatterpoints=1)
    fig.tight_layout()
    for ext in ("tif", "png"):
        fig.savefig(os.path.join(out, f"fig3_semisynthetic.{ext}"), dpi=600 if ext == "tif" else 200,
                    pil_kwargs={"compression": "tiff_lzw"} if ext == "tif" else None)
    plt.close(fig)

# ------------------------------------------------------------------ overlap stress
p = os.path.join(res, "overlap_stress_summary.csv")
if os.path.exists(p):
    o = pd.read_csv(p)
    o.to_csv(os.path.join(out, "overlap_stress_table.csv"), index=False)
    print(o[["gamma", "estimator", "clipped", "true_clipped", "bias", "rmse", "coverage", "ci_width"]]
          .round(3).to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    sty = {"aipw": ("AIPW", "#1f4e79", "o"), "tmle": ("TMLE", "#548235", "^"),
           "ipw": ("IPW", "#c55a11", "s"), "outcome_regression": ("Outcome regression", "#7f7f7f", "D")}
    for est, (lab, col, mk) in sty.items():
        x = o[o.estimator == est].sort_values("clipped")
        axes[0].plot(x.clipped, x.bias, marker=mk, color=col, label=lab, lw=1, ms=4)
        if est != "outcome_regression":
            axes[1].plot(x.clipped, x.coverage, marker=mk, color=col, label=lab, lw=1, ms=4)
    for ax in axes:
        ax.axvline(0.25, color="grey", ls=":", lw=0.9)
        ax.set_xlabel("Clipped fraction")
    axes[0].axhline(0, color="grey", lw=0.6)
    axes[0].set_ylabel("Bias (risk difference)")
    axes[1].axhline(0.95, color="grey", ls="--", lw=0.8)
    axes[1].set_ylabel("95% interval coverage")
    axes[1].set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("tif", "png"):
        fig.savefig(os.path.join(out, f"fig4_overlap_stress.{ext}"), dpi=600 if ext == "tif" else 200,
                    pil_kwargs={"compression": "tiff_lzw"} if ext == "tif" else None)
    plt.close(fig)

# ------------------------------------------------------------------ real data
p = os.path.join(res, "real_estimator_comparison.csv")
if os.path.exists(p):
    d = pd.read_csv(p)
    base = d[d.spec == "hgb_clip0.025"].set_index(["drug_class", "estimator"])["est"]
    clip = d.groupby(["drug_class", "spec"])["clipped"].first().unstack()
    rows = []
    for c in sorted(d.drug_class.unique(), key=lambda c: -base[(c, "aipw")]):
        dr = d[(d.drug_class == c) & d.estimator.isin(["aipw", "tmle"])
               & d.spec.isin(["hgb_clip0.025", "logistic", "xgboost", "dragonnet"])]["est"]
        seeds = d[(d.drug_class == c) & (d.spec == "hgb_10_fold_seeds")].iloc[0]
        trim = d[(d.drug_class == c) & (d.spec == "hgb_trim0.05")]
        rows.append({
            "drug_class": c,
            "clip_gb": clip.loc[c, "hgb_clip0.025"], "clip_lr": clip.loc[c, "logistic"],
            "clip_xgb": clip.loc[c, "xgboost"], "clip_dragonnet": clip.loc[c, "dragonnet"],
            "aipw_gb": base[(c, "aipw")], "dr_min": dr.min(), "dr_max": dr.max(),
            "seed_lo": seeds.lo, "seed_hi": seeds.hi, "ipw_gb": base[(c, "ipw")],
            "or_gb": base[(c, "outcome_regression")],
            "trimmed": trim["est"].iloc[0] if len(trim) else np.nan,
            "naive": base[(c, "naive")],
        })
    t3 = pd.DataFrame(rows)
    t3["passes_all"] = t3[["clip_gb", "clip_lr", "clip_xgb", "clip_dragonnet"]].max(axis=1) <= 0.25
    t3["fails_all"] = t3[["clip_gb", "clip_lr", "clip_xgb", "clip_dragonnet"]].min(axis=1) > 0.25
    t3["dr_spread"] = t3.dr_max - t3.dr_min
    t3["ipw_minus_aipw"] = t3.ipw_gb - t3.aipw_gb
    t3["trim_minus_aipw"] = t3.trimmed - t3.aipw_gb
    t3.to_csv(os.path.join(out, "table3_real_robustness.csv"), index=False)
    print(t3.round(3).to_string(index=False))

    specs = [("hgb_clip0.025", "aipw", "AIPW (GB)", "o"), ("hgb_clip0.025", "tmle", "TMLE (GB)", "^"),
             ("xgboost", "aipw", "AIPW (XGBoost)", "v"), ("logistic", "aipw", "AIPW (LR)", "s"),
             ("dragonnet", "aipw", "AIPW (DragonNet)", "P"), ("hgb_clip0.025", "ipw", "IPW (GB)", "x"),
             ("hgb_trim0.05", "aipw_trimmed", "AIPW, trimmed (GB)", "d")]
    cols = ["#1f4e79", "#548235", "#2e75b6", "#7030a0", "#bf9000", "#c55a11", "#7f7f7f"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    classes = list(t3.drug_class)
    pretty = {"Folate Pathway Inhibitor": "Folate pathway inhibitor"}
    for k, ((sp, est, lab, mk), col) in enumerate(zip(specs, cols)):
        x = d[(d.spec == sp) & (d.estimator == est)].set_index("drug_class").reindex(classes)["est"]
        yy = np.arange(len(classes)) + (k - 3) * 0.1
        ax.scatter(x, yy, marker=mk, color=col, s=18, label=lab, zorder=3)
    for i, ok in enumerate(t3.passes_all):
        if not ok:
            ax.axhspan(i - 0.45, i + 0.45, color="#eeeeee", zorder=0)
    ax.axvline(0, color="grey", lw=0.6)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels([pretty.get(c, c) + ("" if ok else "*") for c, ok in zip(classes, t3.passes_all)])
    ax.invert_yaxis()
    ax.set_xlabel("Risk difference")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    for ext in ("tif", "png"):
        fig.savefig(os.path.join(out, f"fig6_class_robustness.{ext}"), dpi=600 if ext == "tif" else 200,
                    pil_kwargs={"compression": "tiff_lzw"} if ext == "tif" else None)
    plt.close(fig)

p = os.path.join(res, "class_rank_bootstrap.csv")
if os.path.exists(p):
    print(pd.read_csv(p).round(3).to_string(index=False))
    pw = pd.read_csv(os.path.join(res, "class_pairwise_bootstrap.csv"))
    print(pw.round(3).to_string(index=False))
