"""Tests that `pdf_v` carries the tier of the model it is computed from.

A computation that takes a result as input carries the input's tier
(`validation.refuse_unless_asked`): a model in the tier "warned" gives a
distribution announced with an AccuracyWarning, and a model in the tier
"refused" gives a distribution only with ``write_anyway=True``, announced in
the tier "refused". The tests set the model's tier with a replaced report.
"""

import dataclasses
import warnings

import numpy as np
import pytest

from pianistpy import (
    AccuracyError,
    AccuracyWarning,
    Component,
    DoublePowerLaw,
    Settings,
    solve,
)
from pianistpy.observables import LosTable, pdf_v
from pianistpy.validation import ValidationReport

QUICK = Settings(quick=True)
ANYWAY = Settings(quick=True, write_anyway=True)
R = np.array([0.5, 1.0])
V = np.array([0.1, 0.3, 0.5])


@pytest.fixture(scope="module")
def model():
    """Return the Hernquist model solved with the quick settings."""
    return solve(Component(DoublePowerLaw.hernquist()), settings=QUICK)


def _at_level(model, level, settings=QUICK):
    """Return `model` with its report's parents' tier level set to `level`
    and its settings set to `settings`."""
    report = model.validation
    return dataclasses.replace(
        model,
        validation=ValidationReport(
            keys=report.keys, checks=report.checks, parents_level=level
        ),
        settings=settings,
    )


def _tiers(caught):
    """Return the tiers named by the AccuracyWarnings in `caught` that
    announce a velocity distribution."""
    return [
        str(w.message).split("(tier '")[1].split("'")[0]
        for w in caught
        if issubclass(w.category, AccuracyWarning)
        and str(w.message).startswith("The velocity distribution")
    ]


def test_a_silent_model_gives_no_warning(model):
    """Assert that the model as solved gives its distribution without an
    AccuracyWarning, the control of the tests below."""
    assert model.validation.level < 2
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pdf_v(model, R[:, None], V)
    assert _tiers(caught) == []


@pytest.mark.parametrize("source", ["model", "table"])
def test_a_warned_model_gives_a_warned_distribution(model, source):
    """Assert that the distribution of a model in the tier "warned", given
    the model or its LosTable built without rows, is announced with an
    AccuracyWarning in the tier "warned", and that its values are those of
    the model as solved."""
    warned = _at_level(model, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AccuracyWarning)
        given = warned if source == "model" else LosTable(warned, losvd=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = pdf_v(given, R[:, None], V)
    assert _tiers(caught) and set(_tiers(caught)) == {"warned"}
    np.testing.assert_array_equal(got, pdf_v(model, R[:, None], V))


def test_a_refused_model_is_refused_unless_asked(model):
    """Assert that a model in the tier "refused" raises AccuracyError without
    ``write_anyway=True``, and that with it the distribution is returned,
    announced in the tier "refused", with the values of the model as
    solved."""
    with pytest.raises(AccuracyError, match="beyond 0.01"):
        pdf_v(_at_level(model, 3), R[:, None], V)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = pdf_v(_at_level(model, 3, ANYWAY), R[:, None], V)
    assert _tiers(caught) and set(_tiers(caught)) == {"refused"}
    np.testing.assert_array_equal(got, pdf_v(model, R[:, None], V))
