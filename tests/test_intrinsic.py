"""Expected resistant phenotypes (EUCAST) in ``armd.intrinsic``."""

import pandas as pd

from armd.intrinsic import drop_expected_resistant, expected_resistant


def test_known_natural_resistances():
    assert expected_resistant("KLEBSIELLA PNEUMONIAE", "Ampicillin")
    assert expected_resistant("PSEUDOMONAS AERUGINOSA", "Ceftriaxone")
    assert expected_resistant("ENTEROCOCCUS FAECALIS", "Cefazolin")
    assert expected_resistant("PROTEUS MIRABILIS", "Nitrofurantoin")
    assert expected_resistant("ESCHERICHIA COLI", "Vancomycin")


def test_acquired_resistance_is_kept():
    assert not expected_resistant("ESCHERICHIA COLI", "Ciprofloxacin")
    assert not expected_resistant("ESCHERICHIA COLI", "Ampicillin")
    assert not expected_resistant("KLEBSIELLA PNEUMONIAE", "Ampicillin/Sulbactam")
    assert not expected_resistant("STAPHYLOCOCCUS AUREUS", "Vancomycin")


def test_drop_expected_resistant_removes_only_flagged_rows():
    d = pd.DataFrame({"organism": ["KLEBSIELLA PNEUMONIAE", "KLEBSIELLA PNEUMONIAE", "ESCHERICHIA COLI"],
                      "antibiotic": ["Ampicillin", "Ciprofloxacin", "Ampicillin"],
                      "resistant": [1, 0, 1]})
    kept, removed = drop_expected_resistant(d)
    assert len(kept) == 2
    assert removed["results"].sum() == 1
