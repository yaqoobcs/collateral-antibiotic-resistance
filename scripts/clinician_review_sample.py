"""Blinded sample of decision-rule recommendations for clinician review.

Rebuilds the cohort and split exactly as the pipeline does, reads the cached per-agent
gradient boosting predictions and the class effects of a finished follow-up run, applies the
panel-restricted decision rule (the paper's main decision analysis), and draws a stratified
sample of test-period cultures. Each case shows the information available once the organism
is identified but before susceptibilities are reported, the candidates the rule considered,
and two recommendations in random order: the susceptibility-only choice (lambda = 1) and the
balanced choice (lambda = 0.6). The key linking A/B to the rules, and the observed results,
go in a separate sheet that the reviewer should not open.

Run from the repository root:
    python -m scripts.clinician_review_sample ARMD_dataset results/decision_stanford out.xlsx
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

from armd import cohort as cohort_mod, decision
from armd.config import Config
from armd.drugclass import agent_to_class
from armd.features import temporal_split

data_dir, run_dir, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
N_CASES = {"URINE": 28, "BLOOD": 14, "RESPIRATORY": 8}
RESERVE = ("Ceftazidime/Avibactam", "Ceftolozane/Tazobactam")
PANEL_SHARE, MIN_ISOLATES, LAM = 0.5, 30, 0.6

cfg_d = json.load(open(os.path.join(run_dir, "config.json")))
cfg = Config(**{k: v for k, v in cfg_d.items() if k in Config.__dataclass_fields__})
rng = np.random.default_rng(cfg.seed)
coh = cohort_mod.build(cfg, data_dir, rng)
df, agents = coh.frame, coh.agents
train_idx, val_idx, test_idx = temporal_split(
    df["order_year"].to_numpy(), cfg.temporal_cutoff_year, df["anon_id"].to_numpy(),
    cfg.val_fraction, rng, cfg.group_by_patient)

Yraw = df[agents].to_numpy(dtype=float)
M = ~np.isnan(Yraw)
dense = np.load(os.path.join(run_dir, "xgb_test_predictions.npz"))["dense"]
assert dense.shape == (len(test_idx), len(agents)), dense.shape

ce = pd.read_csv(os.path.join(run_dir, "class_effects.csv"))
class_rd = {r.drug_class: float(r.risk_difference) for r in ce.itertuples() if r.positivity_ok}
agent_class = {a: agent_to_class(a) for a in agents}
cost, eligible = decision.agent_collateral_vector(agents, agent_class, class_rd)
p = dense.copy()
for a in RESERVE:
    p[:, agents.index(a)] = np.nan

org = df["organism"].astype("string").to_numpy()
spec = df["culture_description"].astype("string").to_numpy()
tr_M = M[train_idx]
panel_os, panel_s = {}, {}
for sp in np.unique(spec[train_idx]):
    ms = spec[train_idx] == sp
    panel_s[sp] = tr_M[ms].mean(axis=0) >= PANEL_SHARE
    for o in np.unique(org[train_idx][ms]):
        mo = ms & (org[train_idx] == o)
        if mo.sum() >= MIN_ISOLATES:
            panel_os[(o, sp)] = tr_M[mo].mean(axis=0) >= PANEL_SHARE
te_org, te_spec = org[test_idx], spec[test_idx]
cand = np.array([panel_os.get((o, sp), panel_s.get(sp, np.zeros(len(agents), bool)))
                 for o, sp in zip(te_org, te_spec)])
nitro = agents.index("Nitrofurantoin")
cand[:, nitro] &= te_spec == "URINE"
allowed = cand & (eligible & decision._predictable(p))[None, :]
c = np.where(np.isnan(cost), 0.0, cost)


def choose(lam):
    sc = np.where(allowed, decision.fuse(np.nan_to_num(p, nan=1.0), c[None, :], lam), np.inf)
    return np.argmin(sc, axis=1)


ch1, ch6 = choose(1.0), choose(LAM)
ok_rows = allowed.any(axis=1)

# One culture per patient, stratified by specimen; half of each stratum where the two rules
# disagree, so the review is informative about the trade-off rather than mostly identical pairs.
te = df.iloc[test_idx].reset_index(drop=True)
te["row"] = np.arange(len(te))
te = te[ok_rows].drop_duplicates("anon_id")
picked = []
for sp, n in N_CASES.items():
    pool = te[te["culture_description"].astype(str) == sp]
    diff = pool[ch1[pool.row] != ch6[pool.row]]
    same = pool[ch1[pool.row] == ch6[pool.row]]
    k = n // 2
    picked += list(diff.sample(min(k, len(diff)), random_state=cfg.seed).row)
    picked += list(same.sample(min(n - k, len(same)), random_state=cfg.seed).row)
order = np.random.default_rng(cfg.seed + 7).permutation(picked)

expo_cols = [col for col in df.columns if col.startswith("prior_expo_")]
cases, key = [], []
for case_no, r in enumerate(order, 1):
    row = df.iloc[test_idx[r]]
    recent = [col.replace("prior_expo_", "").replace("_", " ") for col in expo_cols if row[col] > 0]
    setting = [w.replace("hosp_ward_", "") for w in ("hosp_ward_IP", "hosp_ward_OP", "hosp_ward_ER", "hosp_ward_ICU")
               if w in row and row[w] > 0]
    cands = sorted(np.flatnonzero(allowed[r]), key=lambda j: p[r, j])
    cand_txt = "; ".join(f"{agents[j]} (P resistant {p[r, j]:.2f}, collateral cost {c[j]:.3f})"
                         for j in cands)
    flip = bool(np.random.default_rng(cfg.seed + case_no).integers(0, 2))
    a_idx, b_idx = (ch6[r], ch1[r]) if flip else (ch1[r], ch6[r])
    cases.append({
        "Case": case_no, "Specimen": row["culture_description"], "Organism identified": row["organism"],
        "Age group": row["age"], "Sex (recorded 0/1)": row.get("gender", ""),
        "Care setting": ", ".join(setting) or str(row.get("ordering_mode", "")),
        "Antibiotic classes in previous 90 days": ", ".join(recent) or "none recorded",
        "Prior resistant isolates (count)": int(row.get("n_prior_resistance", 0)),
        "Nursing home contact": "yes" if row.get("nursing_home", 0) > 0 else "no",
        "Comorbidity count": int(row.get("n_comorbidity", 0)),
        "Candidates considered (laboratory panel)": cand_txt,
        "Option A": agents[a_idx], "Option B": agents[b_idx],
        "Rating A (1-5)": "", "Rating B (1-5)": "",
        "Preferred (A / B / neither / equal)": "", "Safety concern? (Y/N)": "", "Comments": "",
    })
    obs = lambda j: ("not tested" if not M[test_idx[r], j]
                     else ("resistant" if Yraw[test_idx[r], j] == 1 else "susceptible"))
    key.append({"Case": case_no,
                "Option A rule": "balanced (lambda 0.6)" if flip else "susceptibility only (lambda 1)",
                "Option B rule": "susceptibility only (lambda 1)" if flip else "balanced (lambda 0.6)",
                "Rules agree": bool(ch1[r] == ch6[r]),
                "Observed result A": obs(a_idx), "Observed result B": obs(b_idx)})

instructions = pd.DataFrame({"Instructions": [
    "Each case is a positive culture from the test period (2021 onward) with the organism identified but susceptibilities not yet reported.",
    "Options A and B are two empirical antibiotic choices produced by different settings of the decision rule; the order is random.",
    "Rate each option for appropriateness as empirical therapy for this case: 1 = inappropriate, 3 = acceptable, 5 = what I would choose.",
    "Indicate which option you prefer, and flag any choice that would be unsafe (for example wrong site of infection, inadequate spectrum).",
    "Assume no allergy, normal renal function and that the oral or intravenous route is available unless stated.",
    "P resistant is the model's predicted probability that the isolate is resistant; collateral cost is the estimated rise in the risk of a resistant next culture for that class.",
    "Please do NOT open the sheet named 'Key' until all ratings are complete.",
]})
with pd.ExcelWriter(out_path) as xw:
    instructions.to_excel(xw, sheet_name="Instructions", index=False)
    pd.DataFrame(cases).to_excel(xw, sheet_name="Cases", index=False)
    pd.DataFrame(key).to_excel(xw, sheet_name="Key", index=False)
print("written", out_path, "cases", len(cases), "disagreeing", sum(not k["Rules agree"] for k in key))
