r"""Acceptance tests of the row refinement on the table side (A1 and A9; A2
to A8 build whole tables and are run outside the package), written before
any build of the final form existed.

A1 pins the tolerances the rows are judged by (the owner's condition (a)).
A9 pins the verdicts of the rule that ends a stretch's refinement, on
synthetic sequences of the stretch's worst failure ratio, so that the rule's
verdicts are tested without a 900 s build (the only other tests of the
rule, test_stages.py:76 and :97, accept either ending). The verdicts are
those of main's rule, pianistpy/observables/_losvd_table.py:878-883 (defined
at :497-504); a build that changes the rule changes this table with the
owner's word, in the same commit, and says so.
"""

import importlib

import pytest

from pianistpy.observables import _ellipse_rules as rules
from pianistpy.validation import TIER_BOUNDS

# ---------------------------------------------------------------------- A1


def test_a1_the_tolerances_the_rows_are_judged_by_are_unchanged():
    """A1: ``ROW_TOL_PW = 1e-7`` and ``ROW_TOL_M2 = 1e-8`` (the bounds a
    reading between rows is judged by), and ``T_TOL = 1e-6``, the first tier
    bound (the change at which a row's panels stop doubling), as published
    in _ellipse_rules.py:62-72. ROW_TOL_PW and ROW_TOL_M2 themselves do not
    change."""
    assert rules.ROW_TOL_PW == 1e-7
    assert rules.ROW_TOL_M2 == 1e-8
    assert TIER_BOUNDS[0] == 1e-6
    assert rules.T_TOL == TIER_BOUNDS[0]


# ---------------------------------------------------------------------- A9

# Main's rule, at the end of each round, for one stretch: "tolerance" where no
# midpoint fails; "stalled" where the worst failure ratio exceeds 1 and
# exceeds half of the previous round's worst; else the stretch goes on.
STALL_FACTOR = 0.5


def main_rule(worst, previous):
    """The verdict of _losvd_table.py:878-883 for one stretch in one round:
    `worst` is the round's worst failure ratio of the stretch's midpoints,
    `previous` the previous round's (None in the first round)."""
    if worst <= 1.0:
        return "tolerance"
    if previous is not None and worst > STALL_FACTOR * previous:
        return "stalled"
    return "go on"


def run(sequence):
    """The end of a stretch whose rounds give the worst failure ratios
    `sequence`, by `main_rule`; "go on" if the sequence ends first."""
    previous = None
    for worst in sequence:
        verdict = main_rule(worst, previous)
        if verdict != "go on":
            return verdict
        previous = worst
    return "go on"


# (sequence, the earlier rule's verdict). The stored sequences are the
# earlier first stretch of the beta_c = -0.5 table, 3.65 then 1.67 then 0.379
# (tolerance), and a later build's, 3.65 then 1.93 (stalled).
SEQUENCES = [
    ((0.9,), "tolerance"),
    ((1.0,), "tolerance"),
    ((3.65, 1.67, 0.379), "tolerance"),
    ((3.65, 1.93), "stalled"),
    ((3.65, 1.825), "go on"),
    ((3.65, 1.8250000000000002), "stalled"),
    ((5.0, 2.4, 1.1), "go on"),
    ((5.0, 2.4, 1.3), "stalled"),
    ((1.5, 1.4), "stalled"),
    ((139.97, 60.0, 25.0, 10.0, 4.0, 1.5, 0.5), "tolerance"),
]


@pytest.mark.parametrize(("sequence", "verdict"), SEQUENCES)
def test_a9_the_reference_of_main_s_rule(sequence, verdict):
    """A9, the reference: `run` gives main's verdict on each sequence."""
    assert run(sequence) == verdict


def _package_rule():
    """The package's own function of the rule, once a build factors it out of
    the round loop (the literals 0.5 and 1.0 named, with a unit test of the
    decision). The name proposed here is
    `_losvd_table.stretch_end(worst, previous)`, returning "tolerance",
    "stalled" or None; the build may choose another and set it here."""
    module = importlib.import_module("pianistpy.observables._losvd_table")
    return getattr(module, "stretch_end", None)


@pytest.mark.parametrize(("sequence", "verdict"), SEQUENCES)
def test_a9_the_package_rule_gives_the_pinned_verdicts(sequence, verdict):
    """A9: the package's rule gives the pinned verdict on each sequence."""
    rule = _package_rule()
    if rule is None:
        pytest.skip("the rule is inline in the round loop (_losvd_table.py:881-883)")
    previous, got = None, "go on"
    for worst in sequence:
        end = rule(worst, previous)
        if end is not None:
            got = end
            break
        previous = worst
    assert got == verdict, (sequence, got)
