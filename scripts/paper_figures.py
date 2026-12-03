"""Figures 2 and 3 of the article: the forest plot of class costs and the overlap stress test.

RESULTS_DIR holds the outputs of the steps in the README: stanford_primary/, utsw_primary/,
synthesis/ and jbi_stanford/. The figures are written to OUT_DIR as PDF and PNG.

Run from the repository root:
    python -m scripts.paper_figures RESULTS_DIR OUT_DIR
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R, HERE = sys.argv[1], sys.argv[2]
os.makedirs(HERE, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#f2a600", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})

res = {s: pd.read_csv(f"{R}/{s}_primary/tt_results.csv") for s in ("stanford", "utsw")}
meta = pd.read_csv(f"{R}/synthesis/meta_analysis.csv").set_index("drug_class")
cal = pd.read_csv(f"{R}/synthesis/nc_calibrated.csv")

# ---------------------------------------------------------------- Figure 2: forest plot
order = ["Fluoroquinolone", "Folate Pathway Inhibitor", "Macrolide", "Penicillin", "Nitrofuran",
         "Glycopeptide", "Cephalosporin"]
label = {"Folate Pathway Inhibitor": "Folate pathway inhibitor"}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.75})
ticks, names, y = [], [], 0
for cls in order:
    rows = []
    for s, col, mk, nm in (("stanford", BLUE, "o", "Stanford"), ("utsw", ORANGE, "s", "UTSW")):
        r = res[s][(res[s].analysis == "primary") & (res[s].drug_class == cls)]
        if len(r) and bool(r.passes_screen.iloc[0]):
            rows.append((r.estimate.iloc[0], r.lo.iloc[0], r.hi.iloc[0], col, mk, nm))
    if cls in meta.index and meta.loc[cls, "sites_passing"] == 2:
        m = meta.loc[cls]
        rows.append((m.pooled, m.pooled_lo, m.pooled_hi, INK, "D", "Pooled"))
    top = y
    for e, lo, hi, col, mk, nm in rows:
        ax.plot([100 * lo, 100 * hi], [y, y], color=col, lw=1.4, solid_capstyle="round")
        ax.plot(100 * e, y, mk, color=col, ms=5.5, mec="white", mew=0.8, label=nm)
        y -= 0.62
    ticks.append((top + y + 0.62) / 2); names.append(label.get(cls, cls))
    y -= 0.55
ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)))
ax.set_yticks(ticks, names); ax.tick_params(axis="y", length=0)
ax.set_xlabel("Collateral cost (percentage points)")
ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
h, l = ax.get_legend_handles_labels(); keep = dict(zip(l, h))
ax.legend([keep[k] for k in ("Stanford", "UTSW", "Pooled")], ["Stanford", "UTSW", "Pooled"],
          frameon=False, loc="lower right", handletextpad=0.3, fontsize=7)
ax.set_title("a  Classes that pass the overlap screen", loc="left", fontsize=8.5, color=INK)

variants = [("primary", "Main analysis"), ("ipcw", "Weighted for missing follow-up"),
            ("window_0_3", "Treatment on days 0 to 3"), ("new_users", "No use in prior 90 days"),
            ("same_organism", "Same organism"), ("cal_nco", "Corrected, control outcome"),
            ("cal_nce", "Corrected, control exposure")]
yy = 0; ticks = []
for key, nm in variants:
    for s, col, mk, dy in (("stanford", BLUE, "o", 0.17), ("utsw", ORANGE, "s", -0.17)):
        if key.startswith("cal"):
            c = cal[(cal.site == s) & (cal.drug_class == "Fluoroquinolone") &
                    (cal.control == ("negative_control" if key == "cal_nco" else "negative_control_exposure"))].iloc[0]
            e, lo, hi = c.calibrated, c.lo, c.hi
        else:
            r = res[s][(res[s].analysis == key) & (res[s].drug_class == "Fluoroquinolone")].iloc[0]
            e, lo, hi = r.estimate, r.lo, r.hi
        bx.plot([100 * lo, 100 * hi], [yy + dy, yy + dy], color=col, lw=1.4, solid_capstyle="round")
        bx.plot(100 * e, yy + dy, mk, color=col, ms=5, mec="white", mew=0.8)
    ticks.append(yy); yy -= 1
bx.set_yticks(ticks, [v[1] for v in variants]); bx.tick_params(axis="y", length=0)
bx.axvline(0, color=MUTED, lw=0.6, ls=(0, (3, 2))); bx.set_xlim(left=-0.5)
bx.set_xlabel("Collateral cost (percentage points)")
bx.xaxis.grid(True, color=GRID, lw=0.5); bx.set_axisbelow(True)
bx.set_title("b  Fluoroquinolones under each check", loc="left", fontsize=8.5, color=INK)
fig.savefig(os.path.join(HERE, "forest.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(HERE, "forest.png"), bbox_inches="tight", dpi=200)

# ---------------------------------------------------------------- Figure 3: stress test
o = pd.read_csv(f"{R}/jbi_stanford/overlap_stress_summary.csv")
series = [("aipw", "AIPW", BLUE, "o"), ("tmle", "TMLE", AQUA, "^"), ("ipw", "IPW", ORANGE, "s"),
          ("outcome_regression", "Outcome regression", YELLOW, "D")]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.3})
for key, nm, col, mk in series:
    d = o[o.estimator == key].sort_values("clipped")
    x = 100 * d.clipped
    ax.plot(x, 100 * d.bias, "-", color=col, lw=1.5, marker=mk, ms=4.5, mec="white", mew=0.6, label=nm)
    if d.coverage.notna().any():
        bx.plot(x, 100 * d.coverage, "-", color=col, lw=1.5, marker=mk, ms=4.5, mec="white", mew=0.6, label=nm)
ax.axhline(0, color=MUTED, lw=0.6)
bx.axhline(95, color=MUTED, lw=0.6, ls=(0, (3, 2)))
for a in (ax, bx):
    a.axvline(25, color=MUTED, lw=0.6, ls=":")
    a.set_xlabel("Cultures outside the propensity range (%)")
    a.yaxis.grid(True, color=GRID, lw=0.5); a.set_axisbelow(True)
ax.text(25.6, ax.get_ylim()[0] * 0.95, "screen threshold", color=MUTED, fontsize=6.5, va="bottom")
ax.set_ylabel("Bias (percentage points)"); bx.set_ylabel("Coverage of 95% intervals (%)")
bx.set_ylim(-3, 103)
ax.set_title("a  Bias", loc="left", fontsize=8.5); bx.set_title("b  Interval coverage", loc="left", fontsize=8.5)
ax.legend(frameon=False, loc="lower left", fontsize=7, handletextpad=0.3)
fig.savefig(os.path.join(HERE, "overlap_stress.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(HERE, "overlap_stress.png"), bbox_inches="tight", dpi=200)
print("done")
