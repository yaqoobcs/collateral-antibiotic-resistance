"""Map the ARMD-UTSW release onto the Stanford ARMD file and column conventions.

The two releases share almost all of their schema. The differences handled here:

* ``order_time_jittered`` is called ``order_time_jittered_utc`` in the Stanford release.
* ``microbiology_cultures_prior_procedures.csv`` is ``microbiology_cultures_priorprocedures.csv``.
* ``microbiology_cultures_prior_infecting_organism.csv`` with column
  ``prior_infecting_organism_days_to_culture`` is
  ``microbiology_culture_prior_infecting_organism.csv`` with ``..._days_to_culutre``.
* Tested agents appear under several spellings (``Pip/tazobactam``, ``Trimeth/sulf``); they are
  mapped to the Stanford names. Synergy screens and non-antibacterial agents are dropped.
* Some organism names carry a resistance phenotype (``ESBL ESCHERICHIA COLI``,
  ``METHICILLIN RESISTANT STAPHYLOCOCCUS AUREUS``); the prefix is removed so the organism
  covariate means the same thing at both sites.
* There is no vital-sign table; the pipeline skips it.

Files that need no change are linked, not copied. Run from the repository root:
    python -m scripts.utsw_harmonise RAW_DIR OUT_DIR
"""

from __future__ import annotations

import os
import re
import sys

import pandas as pd

raw, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

AGENT_ALIASES = {
    "Amikacin iv": "Amikacin",
    "Amox/clavulanate": "Amoxicillin/Clavulanic Acid",
    "Amoxicillin/clavulanic acid": "Amoxicillin/Clavulanic Acid",
    "Amoxicillin/k clavulanate aug": "Amoxicillin/Clavulanic Acid",
    "Ampicillin/sulbactam": "Ampicillin/Sulbactam",
    "Ceftazidime/avibactam": "Ceftazidime/Avibactam",
    "Ceftolozane/tazobactam": "Ceftolozane/Tazobactam",
    "Imipenem/relebactam": "Imipenem/Relebactam",
    "Meropenem/vaborbactam": "Meropenem/Vaborbactam",
    "Pip/tazobactam": "Piperacillin/Tazobactam",
    "Piperacillin/tazobactam": "Piperacillin/Tazobactam",
    "Polymixin e": "Colistin",
    "Ticarcil/clavulanate": "Ticarcillin/Clavulanic Acid",
    "Ticarcillin-clavulanic acid": "Ticarcillin/Clavulanic Acid",
    "Tobramycin rm": "Tobramycin",
    "Trimeth/sulf": "Trimethoprim/Sulfamethoxazole",
    "Trimethoprim/sulfamethoxazole": "Trimethoprim/Sulfamethoxazole",
    "Vancomycin rm": "Vancomycin",
}
DROP_AGENTS = {
    "5 fluorocytosine", "Bedaquilline", "Caspofungin acetate", "Fluconizole", "Miconazole",
    "Isoniazid", "Isoniazid, high", "Isoniazid, low", "Gent screen", "Gentamicin screen",
    "Synercid", "Kanamycin",
}
ORG_PREFIX = re.compile(r"^(ESBL|CARBAPENEM RESISTANT|VANCOMYCIN RESISTANT)\s+")


def path(name):
    return os.path.join(raw, name)


def link(src, dst):
    target = os.path.join(out, dst)
    if os.path.lexists(target):
        os.remove(target)
    os.symlink(os.path.abspath(path(src)), target)


# ---- cohort ------------------------------------------------------------------------
c = pd.read_csv(path("microbiology_cultures_cohort.csv"), dtype=str, keep_default_na=False)
c = c.rename(columns={"order_time_jittered": "order_time_jittered_utc"})
ab = c["antibiotic"].str.strip()
c["antibiotic"] = ab.map(lambda a: AGENT_ALIASES.get(a, a))
before = len(c)
c = c[~c["antibiotic"].isin(DROP_AGENTS)]
org = c["organism"].str.strip()
org = org.str.replace(ORG_PREFIX, "", regex=True)
org = org.replace({"METHICILLIN RESISTANT STAPHYLOCOCCUS AUREUS": "STAPHYLOCOCCUS AUREUS"})
c["organism"] = org
c.to_csv(os.path.join(out, "microbiology_cultures_cohort.csv"), index=False)
print(f"cohort: {before:,} -> {len(c):,} rows; agents {c['antibiotic'].nunique()}")

# ---- prior infecting organism -------------------------------------------------------
p = pd.read_csv(path("microbiology_cultures_prior_infecting_organism.csv"), dtype=str,
                keep_default_na=False)
p = p.rename(columns={"prior_infecting_organism_days_to_culture":
                      "prior_infecting_organism_days_to_culutre"})
p.to_csv(os.path.join(out, "microbiology_culture_prior_infecting_organism.csv"), index=False)

# ---- unchanged tables ---------------------------------------------------------------
link("microbiology_cultures_prior_procedures.csv", "microbiology_cultures_priorprocedures.csv")
for name in ("microbiology_cultures_adi_scores.csv",
             "microbiology_cultures_antibiotic_class_exposure.csv",
             "microbiology_cultures_comorbidity.csv", "microbiology_cultures_demographics.csv",
             "microbiology_cultures_labs.csv", "microbiology_cultures_microbial_resistance.csv",
             "microbiology_cultures_nursing_home_visits.csv", "microbiology_cultures_ward_info.csv"):
    link(name, name)
print("harmonised release written to", out)
