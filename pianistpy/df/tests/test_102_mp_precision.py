"""Tests of the mpmath precision around the exact derivatives: a call leaves
the caller's working precision as it found it, and the values are those of
the requested model whatever precision was current when the object was built
or called and whatever ran before in the process."""

import mpmath as mp
import numpy as np
import pytest

from pianistpy import DoublePowerLaw
from pianistpy.df.derivatives import ExactDerivs, ParameterDerivs

# A model whose quotients (3 - gamma) / alpha and (beta - 3) / alpha are not
# doubles, so that a constant rounded at the precision of construction moves
# the values.
PROFILE = DoublePowerLaw(1.0, 3.0, 0.7)
# Radii that the derivatives evaluate in mpmath: below R_SMALL and, for the
# orders from 1, above 1e6.
RADII = np.array([1e-4, 5e-3, 1e7])
ORDERS = (0, 1, 2)


def _build(kind):
    """Return the exact derivatives of PROFILE, of rho_aux when `kind` is
    "exact" and of its derivative in ``beta_c`` when `kind` is "parameter"."""
    if kind == "exact":
        return ExactDerivs(PROFILE, beta_c=-0.25, model="constant", max_order=2)
    return ParameterDerivs(PROFILE, -0.25, "constant", 1.0, 2, wrt="beta_c")


def _values(source):
    """Return the values of `source` at RADII for the orders ORDERS."""
    return np.array([source._eval(n, RADII) for n in ORDERS])


@pytest.mark.parametrize("kind", ["exact", "parameter"])
def test_a_call_keeps_the_callers_precision(kind):
    """Assert that with mpmath at 100 digits before a build and a call, mpmath
    is at 100 digits after both, and that the values equal, bit for bit, those
    of the same call made at mpmath's default precision."""
    with mp.workdps(15):
        want = _values(_build(kind))
    with mp.workdps(100):
        got = _values(_build(kind))
        assert mp.mp.dps == 100
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("kind", ["exact", "parameter"])
def test_the_values_do_not_depend_on_the_precision_at_construction(kind):
    """Assert that an object built at 15 digits, one built at 100 digits and
    one built after another object's call give, bit for bit, the same
    values, all called at mpmath's default precision."""
    with mp.workdps(15):
        at_15 = _build(kind)
    with mp.workdps(100):
        at_100 = _build(kind)
    with mp.workdps(15):
        _values(_build(kind))
        after_a_call = _build(kind)
        want = _values(at_15)
        np.testing.assert_array_equal(_values(at_100), want)
        np.testing.assert_array_equal(_values(after_a_call), want)
