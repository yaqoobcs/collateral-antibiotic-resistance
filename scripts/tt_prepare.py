"""Hand the target-trial results to the decision rule and to the estimator benchmark.

* ``DECISION_DIR/class_effects.csv``: the primary target-trial estimates as class costs,
  with ``positivity_ok`` from the overlap screen, in the format ``antibiogram_reserve`` reads.
* ``JBI_DIR``: links to the per-class matrices, ``matrix_target.npz`` for the
  fluoroquinolones and ``matrices.json`` in the format ``jbi_benchmark`` reads.

Run from the repository root:
    python -m scripts.tt_prepare TT_DIR DECISION_DIR JBI_DIR
"""

from __future__ import annotations

import glob
import json
import os
import sys

import pandas as pd

tt_dir, decision_dir, jbi_dir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(jbi_dir, exist_ok=True)
r = pd.read_csv(os.path.join(tt_dir, "tt_results.csv"))
p = r[r["analysis"] == "primary"].copy()
ce = pd.DataFrame({"drug_class": p["drug_class"], "risk_difference": p["estimate"], "lo": p["lo"],
                   "hi": p["hi"], "n": p["n"], "n_exposed": p["exposed"],
                   "baseline_risk": p["baseline_risk"], "clipped_fraction": p["screen_clipped"],
                   "positivity_ok": p["screen_clipped"] <= 0.25, "se": p["se"]})
ce.sort_values("risk_difference", ascending=False).to_csv(
    os.path.join(decision_dir, "class_effects.csv"), index=False)

classes = {}
for f in sorted(glob.glob(os.path.join(tt_dir, "tt_*.npz"))):
    name = os.path.basename(f)[3:-4]
    cls = next((c for c in p["drug_class"] if c.lower().replace(" ", "_") == name), None)
    if cls is None:
        continue
    dst = os.path.join(jbi_dir, f"matrix_{name}.npz")
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(f), dst)
    classes[cls] = {"file": f"matrix_{name}.npz"}
    if cls == "Fluoroquinolone":
        tgt = os.path.join(jbi_dir, "matrix_target.npz")
        if os.path.lexists(tgt):
            os.remove(tgt)
        os.symlink(os.path.abspath(f), tgt)
        classes["target"] = {"class": cls}
json.dump({"classes": classes}, open(os.path.join(jbi_dir, "matrices.json"), "w"), indent=2)
print("decision costs:", ce[["drug_class", "risk_difference", "positivity_ok"]].round(3).to_dict("records"))
print("matrices:", sorted(k for k in classes if k != "target"))
