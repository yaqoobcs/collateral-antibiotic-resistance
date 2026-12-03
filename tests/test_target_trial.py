"""Timing rules of the target-trial design in ``armd.target_trial``."""

import numpy as np
import pandas as pd

from armd.target_trial import TIME, class_cultures, trial_rows

T0 = pd.Timestamp("2015-01-01")


def _cultures(rows):
    """rows: (patient, order, days after T0, class, resistant)."""
    return pd.DataFrame([{"anon_id": p, "order_proc_id_coded": o, TIME: T0 + pd.Timedelta(days=d),
                          "drug_class": c, "resistant": r} for p, o, d, c, r in rows])


def _exposure(rows):
    """rows: (order the exposure is recorded against, class, days before that culture)."""
    return pd.DataFrame(rows, columns=["order_proc_id_coded", "drug_class", "time_to_culturetime"])


def test_class_cultures_one_row_per_order_and_any_resistance():
    d = _cultures([(1, 10, 0, "FQ", 0), (1, 10, 0, "FQ", 1), (1, 11, 30, "FQ", 0)])
    cc = class_cultures(d, "FQ")
    assert list(cc["order_proc_id_coded"]) == [10, 11]
    assert list(cc["resistant"]) == [1, 0]


def test_outcome_is_first_culture_after_the_treatment_window():
    # Index on day 0; cultures on day 10 (inside the window) and day 40 (outcome).
    d = _cultures([(1, 10, 0, "FQ", 0), (1, 11, 10, "FQ", 0), (1, 12, 40, "FQ", 1)])
    t = trial_rows(d, _exposure([]), "FQ").set_index("order_proc_id_coded")
    assert t.loc[10, "next_order"] == 12
    assert t.loc[10, "gap_days"] == 40
    assert t.loc[10, "y"] == 1


def test_no_outcome_beyond_horizon():
    d = _cultures([(1, 10, 0, "FQ", 0), (1, 12, 400, "FQ", 1)])
    t = trial_rows(d, _exposure([]), "FQ").set_index("order_proc_id_coded")
    assert not t.loc[10, "observed"]
    assert np.isnan(t.loc[10, "a"])


def test_treatment_read_from_outcome_culture_exposure_history():
    d = _cultures([(1, 10, 0, "FQ", 0), (1, 12, 40, "FQ", 1),
                   (2, 20, 0, "FQ", 0), (2, 22, 40, "FQ", 0)])
    # Patient 1: FQ 35 days before the outcome culture = day 5 after the index (treated).
    # Patient 2: FQ 5 days before the outcome culture = day 35 after the index (not treated).
    e = _exposure([(12, "FQ", 35), (22, "FQ", 5)])
    t = trial_rows(d, e, "FQ").set_index("order_proc_id_coded")
    assert t.loc[10, "a"] == 1 and t.loc[10, "first_day"] == 5
    assert t.loc[20, "a"] == 0


def test_other_class_exposure_is_not_treatment():
    d = _cultures([(1, 10, 0, "FQ", 0), (1, 12, 40, "FQ", 1)])
    t = trial_rows(d, _exposure([(12, "Penicillin", 35)]), "FQ")
    assert t["a"].iloc[0] == 0


def test_outcome_class_gives_negative_control_outcome():
    d = _cultures([(1, 10, 0, "Nitro", 0), (1, 12, 40, "Nitro", 1)])
    t = trial_rows(d, _exposure([(12, "FQ", 35)]), "FQ", outcome_class="Nitro")
    assert t["a"].iloc[0] == 1 and t["y"].iloc[0] == 1
