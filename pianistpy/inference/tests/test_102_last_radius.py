"""The log-likelihood of `sigma_los` data at the last projected radius that the
model tabulates, and beyond that radius within the accepted tolerance, uses the
dispersion that `sigma_los` returns there, with finite gradients."""

import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import pianistpy as pp
from pianistpy.inference.core import _square
from pianistpy.observables._differentiable import _Free
from pianistpy.observables._projection import DispersionReading, spline_value


@pytest.fixture(scope="module")
def fixed():
    return pp.solve(pp.Component(pp.DoublePowerLaw.hernquist()))


@pytest.fixture(scope="module")
def member():
    parent = pp.truncate(
        pp.compute_df(pp.Component(pp.DoublePowerLaw.hernquist(), pp.Anisotropy())),
        pp.Truncation(k_t=0.05),
    )
    return pp.truncate(
        pp.compute_df(
            pp.Component(profile=parent.profile, anisotropy=pp.Anisotropy(beta_c=0.25))
        )
    )


@pytest.fixture(scope="module")
def pair(member):
    """A component with two free anisotropy parameters, and the superposition of
    that component and a fixed component on one truncated profile."""
    both = pp.truncate(
        pp.compute_df(
            pp.Component(
                profile=member.components[0].profile,
                anisotropy=pp.Anisotropy(beta_c=-0.2, r_a=1.5),
            )
        )
    )
    return both, pp.superpose({member: 0.4, both: 0.6})


def _last(model):
    return float(pp.LosTable(model, losvd=False).projected.r_2d[-1])


def _likelihood(model, r, **kwargs):
    """Return the likelihood of one datum equal to `sigma_los` at `r`, offset by
    one standard deviation, and its value at that dispersion."""
    sigma = float(np.asarray(pp.sigma_los(model, [r]))[0])
    error = 0.01 * sigma
    data = pp.Data("sigma_los", [sigma + error], r_2d=[r], errors=[error])
    # Beyond the last row the likelihood continues the last cubic and sigma_los
    # clips. At 0.9999 of the edge radius, 1e-12 in ln R is about 5e-9 in sigma
    # and 5e-7 in the log-likelihood.
    expected = -math.log(error) - 0.5 * math.log(2.0 * math.pi) - 0.5
    return pp.likelihood(model, data, **kwargs), expected


@pytest.mark.parametrize("excess", [0.0, 1e-13, 9e-13])
def test_a_datum_beyond_the_last_radius_within_the_tolerance(fixed, excess):
    r = _last(fixed) * (1.0 + excess)
    like, expected = _likelihood(fixed, r)
    assert abs(float(like()) - expected) <= 1e-6
    gradient = np.asarray(jax.grad(lambda s: like(scale=s))(like.scale))
    assert np.all(np.isfinite(gradient)) and np.all(gradient != 0.0)


def _near(last, where):
    """Return `last` times 1 + `where`, or the float just below `last`."""
    return float(np.nextafter(last, 0.0)) if where is None else last * (1.0 + where)


@pytest.mark.parametrize("where", [None, 0.0, 1e-13, 9e-13])
def test_a_datum_at_the_last_radius_with_a_free_component(member, where):
    r = _near(_last(member), where)
    like, expected = _likelihood(member, r, free=[0])
    assert abs(float(like(theta=like.theta)) - expected) <= 1e-6
    gradient = np.asarray(jax.grad(lambda t: like(theta=t))(like.theta))
    inside, _ = _likelihood(member, _last(member) * (1.0 - 1e-9), free=[0])
    reference = np.asarray(jax.grad(lambda t: inside(theta=t))(inside.theta))
    assert reference[0, 0] != 0.0
    np.testing.assert_allclose(gradient, reference, rtol=1e-3, atol=1e-12)
    for x in (np.asarray(like.scale), np.asarray(like.scale) * [1.0, 1.0 + 1e-13]):
        assert np.all(np.isfinite(jax.grad(lambda s: like(scale=s))(jnp.asarray(x))))


@pytest.mark.slow
@pytest.mark.parametrize("where", [None, 0.0, 9e-13])
@pytest.mark.parametrize("superposed", [False, True])
def test_a_free_r_a_alone_and_beside_a_fixed_component(pair, superposed, where):
    model, last, free = pair[int(superposed)], _last(pair[0]), [int(superposed)]
    like, expected = _likelihood(model, _near(last, where), free=free)
    assert abs(float(like(theta=like.theta)) - expected) <= 1e-6
    gradient = np.asarray(jax.grad(lambda t: like(theta=t))(like.theta))
    inside, _ = _likelihood(model, last * (1.0 - 1e-9), free=free)
    reference = np.asarray(jax.grad(lambda t: inside(theta=t))(inside.theta))
    assert np.all(reference != 0.0)
    np.testing.assert_allclose(gradient, reference, rtol=1e-3)


def test_another_theta_at_the_last_radius(member):
    last = _last(member)
    at, _ = _likelihood(member, last, free=[0])
    inside, _ = _likelihood(member, last * (1.0 - 1e-9), free=[0])
    theta = np.asarray(at.theta) + [0.02, 0.0]
    assert abs(float(at(theta=theta)) - float(inside(theta=theta))) <= 1e-3


@pytest.mark.parametrize("n", [1, 3, 7, 8])
def test_the_padded_spline_at_and_past_the_last_break(n):
    r = np.geomspace(1e-2, 3.7, n + 1)
    reading = DispersionReading(r, 1.0 / (1.0 + r))
    breaks, c = _Free._padded(SimpleNamespace(bucket=8), reading._spline)
    assert breaks.size == 9 and np.all(np.diff(breaks) > 0.0)
    np.testing.assert_array_equal(breaks[:n], reading._spline.x[:-1])
    last = float(r[-1])
    x = last * np.array([0.9, 1.0, 1.0 + 9e-13, 1.0 + 2e-12])
    padded = np.asarray(_square(jnp.asarray(breaks), jnp.asarray(c), x, last))
    np.testing.assert_allclose(padded, reading.traced(x), rtol=1e-12)
    np.testing.assert_allclose(padded[1:], [1 / (1 + last)] * 2 + [0.0], rtol=1e-11)


@pytest.mark.parametrize("n", [1, 3, 7, 8])
def test_the_padded_spline_below_the_last_break_is_the_spline_itself(n):
    r = np.geomspace(1e-2, 3.7, n + 1)
    spline = DispersionReading(r, 1.0 / (1.0 + r))._spline
    breaks, c = _Free._padded(SimpleNamespace(bucket=8), spline)
    x = np.linspace(spline.x[0] - 2.0, spline.x[-1], 4001)[:-1]
    x = np.concatenate([x, spline.x[:-1], np.nextafter(spline.x, -np.inf)])
    for xp in (np, jnp):
        padded = np.asarray(spline_value(breaks, c, x, xp))
        np.testing.assert_array_equal(
            padded, np.asarray(spline_value(spline.x, spline.c, x, xp))
        )
