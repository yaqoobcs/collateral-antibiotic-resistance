"""Cross-site synthesis of the target-trial estimates.

1. Random-effects meta-analysis (DerSimonian-Laird) of each class that passes the overlap
   screen at both sites, with tau^2 and I^2.
2. Negative-control calibration: each site's estimates shifted by the estimate of a negative
   control, under the assumption that the bias it reveals is additive and shared, with the
   control's variance added. Done separately for the negative control outcome and the
   negative control exposure, because the two can disagree.

Run from the repository root:
    python -m scripts.tt_synthesis OUT_DIR SITE_NAME=TT_DIR [SITE_NAME=TT_DIR ...]
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
sites = dict(a.split("=", 1) for a in sys.argv[2:])
frames = []
for name, d in sites.items():
    r = pd.read_csv(os.path.join(d, "tt_results.csv"))
    r["site"] = name
    frames.append(r)
res = pd.concat(frames, ignore_index=True)
prim = res[res["analysis"] == "primary"]


def dl(est, se):
    w = 1 / se ** 2
    fixed = np.sum(w * est) / np.sum(w)
    q = np.sum(w * (est - fixed) ** 2)
    k = len(est)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    wr = 1 / (se ** 2 + tau2)
    pooled = np.sum(wr * est) / np.sum(wr)
    se_p = np.sqrt(1 / np.sum(wr))
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return pooled, se_p, tau2, i2, q


rows = []
for cls, g in prim.groupby("drug_class"):
    ok = g[g["passes_screen"] == True]  # noqa: E712
    row = {"drug_class": cls, "sites_estimated": len(g), "sites_passing": len(ok)}
    for _, x in g.iterrows():
        row[f"{x.site}_estimate"] = x.estimate
        row[f"{x.site}_lo"], row[f"{x.site}_hi"] = x.lo, x.hi
        row[f"{x.site}_clipped"] = x.screen_clipped
    if len(ok) >= 2:
        p, s, t2, i2, q = dl(ok["estimate"].to_numpy(), ok["se"].to_numpy())
        row.update({"pooled": p, "pooled_lo": p - 1.96 * s, "pooled_hi": p + 1.96 * s,
                    "pooled_p": 2 * norm.sf(abs(p / s)), "tau2": t2, "tau": np.sqrt(t2),
                    "I2": i2, "Q": q})
    rows.append(row)
meta = pd.DataFrame(rows)
meta.to_csv(os.path.join(out_dir, "meta_analysis.csv"), index=False)

cal = []
for site, g in res.groupby("site"):
    for nc_name in ("negative_control", "negative_control_exposure"):
        nc = g[g["analysis"] == nc_name]
        if not len(nc):
            continue
        b, sb = float(nc["estimate"].iloc[0]), float(nc["se"].iloc[0])
        for _, x in g[g["analysis"] == "primary"].iterrows():
            se = np.sqrt(x.se ** 2 + sb ** 2)
            e = x.estimate - b
            cal.append({"site": site, "control": nc_name, "bias": b, "drug_class": x.drug_class,
                        "passes_screen": x.passes_screen, "raw": x.estimate, "calibrated": e,
                        "lo": e - 1.96 * se, "hi": e + 1.96 * se})
cal = pd.DataFrame(cal)
cal.to_csv(os.path.join(out_dir, "nc_calibrated.csv"), index=False)

pd.set_option("display.width", 200)
cols = ["drug_class", "sites_passing"] + [c for c in meta.columns if c.endswith("_estimate")] + \
       [c for c in ("pooled", "pooled_lo", "pooled_hi", "I2") if c in meta]
print(meta[cols].round(3).to_string(index=False))
ncs = res[res["analysis"].str.startswith("negative_control")]
print(ncs[["site", "analysis", "drug_class", "exposed", "screen_clipped", "estimate", "lo", "hi"]]
      .round(3).to_string(index=False))
if len(cal):
    print(cal[cal.passes_screen == True][["site", "control", "drug_class", "raw", "calibrated", "lo", "hi"]]  # noqa: E712
          .round(3).to_string(index=False))
