"""Tests of the report of a superposition's observable: each check is the
worst over the members and the tier is the worst tier of the members, in
either order of the members (technical notes, verification, Superposition)."""

import dataclasses
import types

import numpy as np
import pytest

from pianistpy import (
    AccuracyError,
    Anisotropy,
    Component,
    DoublePowerLaw,
    Settings,
    Truncation,
    superpose,
)
from pianistpy.df import compute_df, truncate
from pianistpy.observables import LosTable, core, pdf_v
from pianistpy.particles.tests.test_stages import _lowered_hernquist
from pianistpy.superposition.tests.test_core import _member
from pianistpy.validation import Check, ValidationReport

NAN = float("nan")


@pytest.fixture(scope="module")
def members():
    r"""Return two Method II models on the truncated profile of
    `_lowered_hernquist`, with :math:`\beta_{\rm c} = 0` and
    :math:`\beta_{\rm c} = -0.2`, both with the quick settings."""
    parent = _lowered_hernquist()
    return [
        dataclasses.replace(_member(parent, beta_c), settings=Settings(quick=True))
        for beta_c in (0.0, -0.2)
    ]


@pytest.fixture(scope="module")
def thinned_pair():
    r"""Return two members whose velocity distributions at r = 0.5 are within
    the goal: a Method II model with :math:`\beta_{\rm c} = 0`, the quick
    settings and the DF of the isotropic Hernquist model truncated by
    ``Truncation(k_t=0.05)``, and the same model with its DF table kept only
    at every other node and at the last node."""
    df = compute_df(Component(DoublePowerLaw.hernquist(), Anisotropy(), name="hern"))
    truncated = truncate(df, Truncation(k_t=0.05))
    parent = dataclasses.replace(_member(truncated, 0.0), settings=Settings(quick=True))
    t = parent.table
    n = t.k.shape[1]
    keep = np.unique(np.r_[np.arange(0, n, 2), n - 1])
    thinned = dataclasses.replace(
        parent,
        table=dataclasses.replace(
            t,
            k=t.k[:, keep],
            log_df=t.log_df[:, keep],
            log_df_slope=t.log_df_slope[:, keep],
            i_last=(keep.size - 1,),
        ),
    )
    return parent, thinned


def _report(error, parents_level=0):
    """Return a report of one judged check "a" with relative error `error`."""
    return ValidationReport(
        keys=("a",), checks={"a": Check(error=error)}, parents_level=parents_level
    )


@pytest.mark.parametrize("order", [1, -1], ids=["nan_last", "nan_first"])
def test_a_judged_nan_of_any_member_is_the_check_and_the_tier(order):
    """Assert that the merged report keeps a member's judged NaN check and has
    tier refused, whichever member holds the NaN."""
    merged = core._worst([_report(1e-8), _report(NAN)][::order])
    assert np.isnan(merged.checks["a"].error)
    assert merged.tier == "refused"


@pytest.mark.parametrize("order", [1, -1], ids=["warned_last", "warned_first"])
def test_a_members_own_level_is_the_tier(order):
    """Assert that a member's own check level, not only its parents' level,
    sets the merged tier, in either order."""
    merged = core._worst([_report(1e-8), _report(5e-3)][::order])
    assert merged.checks["a"].error == 5e-3
    assert merged.tier == "warned"


@pytest.mark.parametrize("order", [1, -1], ids=["rows_first", "rows_last"])
def test_a_part_built_without_rows_keeps_the_tier(order):
    """Assert that a part built without rows (no keys, no checks, the model's
    tier as its parents' level) merged with a part whose check is a judged NaN
    gives tier refused in either order, and that two parts built without rows
    give the larger of the two models' tiers."""
    no_rows = ValidationReport(keys=(), checks={}, parents_level=1)
    assert core._worst([no_rows, _report(NAN)][::order]).tier == "refused"
    other = ValidationReport(keys=(), checks={}, parents_level=2)
    assert core._worst([no_rows, other][::order]).tier == "warned"


@pytest.mark.parametrize("member", [0, 1])
def test_pdf_v_of_a_superposition_refuses_a_judged_nan_of_either_member(
    thinned_pair, monkeypatch, member
):
    """Assert that pdf_v of a superposition of two members returns values with
    no injection, and raises AccuracyError when one check of the velocity
    distribution of the first or of the second member is a judged NaN."""
    model = superpose({thinned_pair[0]: 0.3, thinned_pair[1]: 0.7})
    r, v = 0.5, np.array([0.1, 0.3])
    assert np.all(np.isfinite(np.asarray(pdf_v(model, r, v))))
    original = core.velocity_distribution
    calls = []

    def injected(view, radius, settings, profile):
        result = original(view, radius, settings, profile)
        calls.append(None)
        if len(calls) - 1 != member:
            return result
        report = result.record["report"]
        key = next(iter(report.checks))
        checks = {**report.checks, key: Check(error=NAN)}
        return types.SimpleNamespace(
            record={
                **result.record,
                "report": dataclasses.replace(report, checks=checks),
            },
            read=result.read,
        )

    monkeypatch.setattr(core, "velocity_distribution", injected)
    with pytest.raises(AccuracyError, match="tier 'refused'"):
        pdf_v(model, r, v)
    assert len(calls) == 2


@pytest.mark.parametrize("order", [1, -1], ids=["warned_second", "warned_first"])
def test_a_lostable_built_without_rows_carries_the_worst_members_tier(members, order):
    """Assert that a LosTable of a superposition built with ``losvd=False``,
    whose parts have no rows, carries the worst tier of its members, here a
    member whose report is raised to tier warned, in either order."""
    a, b = members
    report = b.validation
    warned = dataclasses.replace(
        b,
        validation=ValidationReport(
            keys=report.keys, checks=report.checks, parents_level=2
        ),
    )
    pair = [(a, 0.4), (warned, 0.6)][::order]
    table = LosTable(superpose(dict(pair)), losvd=False)
    assert all(part.table is None for part in table.parts)
    assert table.validation.tier == "warned"
