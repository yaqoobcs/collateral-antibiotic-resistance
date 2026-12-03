"""Target-trial design with time zero at the index culture.

The original design defines the exposure as receipt of a class in the 90 days *before* the
index culture and adjusts for characteristics recorded *at* that culture, some of which the
exposure may have caused (the organism grown, prior resistance). Here the order is the one a
trial would use:

* time zero is the index positive culture with a result for the class;
* covariates are everything recorded at or before time zero, including earlier antibiotic
  exposure and the laboratory summaries that end at the culture;
* treatment is receipt of the class on days 0 to ``window_days`` after the index culture,
  the empirical and directed therapy that the decision rule is about;
* the outcome is resistance to the class at the patient's first culture with a result for
  that class taken more than ``window_days`` and at most ``window_days + horizon_days``
  after the index culture.

The release records exposures relative to each culture (``time_to_culturetime``, days
before that culture), so treatment after the index culture is read from the outcome
culture's exposure rows: a dose ``t`` days before the outcome culture, which itself lies
``gap`` days after the index, was given on day ``gap - t`` after the index. Treatment is
therefore only ascertainable for index cultures that have an outcome culture, which is the
same selection the outcome already imposes; ``observed`` marks it for censoring weights.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TIME = "order_time_jittered_utc"


def class_cultures(definitive: pd.DataFrame, drug_class: str) -> pd.DataFrame:
    """One row per culture order with a result for the class: patient, time, resistant."""
    sub = definitive[definitive["drug_class"] == drug_class]
    if not len(sub):
        return pd.DataFrame(columns=["anon_id", "order_proc_id_coded", TIME, "resistant"])
    out = (sub.groupby(["anon_id", "order_proc_id_coded", TIME], as_index=False)["resistant"].max()
           .sort_values(["anon_id", TIME], kind="mergesort").reset_index(drop=True))
    return out


def trial_rows(
    definitive: pd.DataFrame,
    exposure: pd.DataFrame,
    drug_class: str,
    window_days: float = 14,
    horizon_days: float = 365,
    tol_days: float = 0.5,
    outcome_class: str | None = None,
) -> pd.DataFrame:
    """Index cultures for one class with outcome, treatment and timing.

    ``exposure`` needs ``order_proc_id_coded``, ``drug_class`` and a numeric
    ``time_to_culturetime`` (days before that culture, positive in the past).

    Returns one row per index culture order with columns ``order_proc_id_coded``,
    ``anon_id``, ``observed`` (an outcome culture exists inside the horizon), and, where
    observed, ``next_order``, ``gap_days``, ``y`` (resistant at the outcome culture), ``a``
    (class given on days 0..window after the index) and ``first_day`` (earliest such day).

    ``outcome_class`` (default: the treatment class) sets the class whose results define both
    the index and the outcome cultures; a different class gives a negative control outcome.
    """
    cc = class_cultures(definitive, outcome_class or drug_class)
    if not len(cc):
        return pd.DataFrame()
    cc = cc.copy()
    cc["_t"] = pd.to_datetime(cc[TIME])
    left = cc[["anon_id", "order_proc_id_coded", "_t"]].copy()
    left["_key"] = left["_t"] + pd.Timedelta(days=window_days) + pd.Timedelta(seconds=1)
    right = cc[["anon_id", "order_proc_id_coded", "_t", "resistant"]].rename(
        columns={"order_proc_id_coded": "next_order", "_t": "_tn", "resistant": "y"})
    m = pd.merge_asof(left.sort_values("_key"), right.sort_values("_tn"), left_on="_key",
                      right_on="_tn", by="anon_id", direction="forward")
    m["gap_days"] = (m["_tn"] - m["_t"]).dt.total_seconds() / 86400.0
    m["observed"] = m["gap_days"].notna() & (m["gap_days"] <= window_days + horizon_days)
    m.loc[~m["observed"], ["next_order", "y", "gap_days"]] = np.nan

    obs = m[m["observed"]][["order_proc_id_coded", "next_order", "gap_days"]]
    e = exposure[exposure["drug_class"] == drug_class][["order_proc_id_coded", "time_to_culturetime"]]
    e = e.rename(columns={"order_proc_id_coded": "next_order"})
    if obs.empty:  # no index culture has an outcome culture inside the horizon
        j = obs.assign(time_to_culturetime=np.nan)
    else:
        j = obs.merge(e, on="next_order", how="inner")
    j["day_after_index"] = j["gap_days"] - pd.to_numeric(j["time_to_culturetime"], errors="coerce")
    j = j[(j["day_after_index"] >= -tol_days) & (j["day_after_index"] <= window_days + tol_days)]
    first = j.groupby("order_proc_id_coded")["day_after_index"].min()
    m["first_day"] = m["order_proc_id_coded"].map(first)
    m["a"] = np.where(m["observed"], m["first_day"].notna().astype(float), np.nan)
    return m[["order_proc_id_coded", "anon_id", "observed", "next_order", "gap_days", "y", "a",
              "first_day"]].reset_index(drop=True)
