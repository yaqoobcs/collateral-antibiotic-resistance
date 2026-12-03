"""Expected (intrinsic) resistance, adapted from the EUCAST Expected Resistant Phenotypes
table (version 1.2, 2023).

A class-level outcome counts a culture as resistant when any tested agent of the class is
resistant. An organism that is naturally resistant to one agent of the class (Klebsiella to
ampicillin, Gram-negative bacteria to macrolides) would then always count as resistant, and
a shift towards such species after exposure would look like acquired resistance. Removing
expected-resistant organism-agent results before the outcome is built leaves the outcome
defined only over results that carry information.

Matching is on upper-case substrings of the organism name and lower-case substrings of the
agent name, so it works across the naming conventions of the two releases.
"""

from __future__ import annotations

import pandas as pd

GRAM_NEG = ("ESCHERICHIA", "KLEBSIELLA", "ENTEROBACTER", "CITROBACTER", "SERRATIA", "PROTEUS",
            "MORGANELLA", "PROVIDENCIA", "HAFNIA", "SALMONELLA", "SHIGELLA", "PSEUDOMONAS",
            "ACINETOBACTER", "STENOTROPHOMONAS", "ACHROMOBACTER", "BURKHOLDERIA", "AEROMONAS")
GRAM_POS = ("STAPHYLOCOCCUS", "STREPTOCOCCUS", "ENTEROCOCCUS")

AMINOPEN = ("ampicillin", "amoxicillin")          # matches ampicillin, ampicillin/sulbactam, amox/clav
AMP_ONLY = ("ampicillin",)
CEF12 = ("cefazolin", "cefoxitin", "cefuroxime", "cephalothin", "cefaclor")
TETRA = ("tetracycline", "tigecycline", "doxycycline", "minocycline", "eravacycline")
POLY = ("colistin", "polymyxin")
MACRO_ETC = ("erythromycin", "clarithromycin", "azithromycin", "clindamycin", "vancomycin",
             "daptomycin", "linezolid", "oxacillin")

# (organism substrings, agent substrings, exceptions to the agent match)
RULES = [
    (GRAM_NEG, MACRO_ETC + ("penicillin",), ("piperacillin", "ticarcillin")),
    (("KLEBSIELLA PNEUMONIAE", "KLEBSIELLA OXYTOCA", "CITROBACTER KOSERI"), AMP_ONLY, ("sulbactam",)),
    (("ENTEROBACTER", "KLEBSIELLA AEROGENES", "CITROBACTER FREUNDII", "HAFNIA"),
     AMINOPEN + ("cefazolin", "cefoxitin", "cephalothin"), ()),
    (("SERRATIA",), AMINOPEN + CEF12 + POLY + ("nitrofurantoin",), ()),
    (("MORGANELLA", "PROVIDENCIA"), AMINOPEN + CEF12 + TETRA + POLY + ("nitrofurantoin",), ()),
    (("PROTEUS MIRABILIS",), TETRA + POLY + ("nitrofurantoin",), ()),
    (("PROTEUS VULGARIS", "PROTEUS PENNERI"), AMINOPEN + ("cefazolin", "cefuroxime") + TETRA + POLY
     + ("nitrofurantoin",), ()),
    (("PSEUDOMONAS AERUGINOSA",), AMINOPEN + CEF12 + ("ceftriaxone", "cefotaxime", "ertapenem")
     + TETRA + ("trimethoprim", "nitrofurantoin", "kanamycin", "chloramphenicol"), ()),
    (("ACINETOBACTER",), AMINOPEN + ("aztreonam", "ertapenem", "cefazolin", "fosfomycin",
                                     "nitrofurantoin"), ("sulbactam",)),
    (("STENOTROPHOMONAS",), AMINOPEN + CEF12 + ("piperacillin", "ceftriaxone", "cefotaxime",
                                                "cefepime", "imipenem", "meropenem", "ertapenem",
                                                "gentamicin", "tobramycin", "amikacin"), ()),
    (("ENTEROCOCCUS",), ("cef", "ceph", "gentamicin", "tobramycin", "amikacin", "clindamycin",
                         "trimethoprim"), ()),
    (("ENTEROCOCCUS GALLINARUM", "ENTEROCOCCUS CASSELIFLAVUS"), ("vancomycin",), ()),
    (("STAPHYLOCOCCUS SAPROPHYTICUS",), ("fosfomycin",), ()),
    (GRAM_POS, ("aztreonam",) + POLY, ()),
]


def expected_resistant(organism: str, agent: str) -> bool:
    o, a = str(organism).upper(), str(agent).lower()
    for orgs, agents, exceptions in RULES:
        if any(s in o for s in orgs) and any(s in a for s in agents) \
                and not any(x in a for x in exceptions):
            return True
    return False


def drop_expected_resistant(definitive: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove expected-resistant organism-agent results; also return what was removed."""
    pairs = definitive[["organism", "antibiotic"]].drop_duplicates()
    pairs["expected"] = [expected_resistant(o, a) for o, a in zip(pairs["organism"], pairs["antibiotic"])]
    flagged = pairs[pairs["expected"]][["organism", "antibiotic"]]
    m = definitive.merge(flagged.assign(_x=1), on=["organism", "antibiotic"], how="left")
    keep = m["_x"].isna().to_numpy()
    removed = (definitive[~keep].groupby(["organism", "antibiotic"]).size()
               .rename("results").reset_index().sort_values("results", ascending=False))
    return definitive[keep].copy(), removed
