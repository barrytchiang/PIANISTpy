r"""Tests of `ln_k_from_depth`, the coordinate :math:`\ln(\mathcal{K}/P_0)`
formed from the depth.

Near the top of the well a table's cells are narrow in :math:`\mathcal{K}`
and wide only in the depth :math:`u = P_0 - \mathcal{K}`. The coordinate
must keep the depths' relative digits in the differences an interpolation
forms from it, the cell width and the position in a cell, for every
:math:`P_0`, and it must be :math:`\ln\mathcal{K}` up to a constant
everywhere.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from pianistpy.df.lookup import ln_k_from_depth
from pianistpy.numerics.pchip import interp1d

P_0S = [1.0, 0.8349711790741229, 0.6, 2.5]


def _top_table(p_0, s=-3.5):
    """Nodes ending near p_0, log-spaced in the depth, with a power law of it."""
    x = p_0 - np.logspace(-5.0, -9.0, 1417)
    d = p_0 - x  # the depth each node has in double precision
    return x, d**s, s * (-x / d)  # slopes d ln f / d ln x


@pytest.mark.parametrize("p_0", P_0S)
def test_the_cell_widths_keep_the_depths_digits_for_every_p_0(p_0):
    # The width of a cell is ln(K_{i+1} / K_i). The difference K_{i+1} - K_i
    # of two stored nodes is exact, so log1p of it over K_i is the width to
    # rounding; the coordinate's own differences must meet it. A difference
    # of two logarithms of K misses it by 1e-6 at a depth of 1e-9 unless
    # p_0 is 1.
    x, _, _ = _top_table(p_0)
    exact = np.log1p((x[1:] - x[:-1]) / x[:-1])
    width = np.diff(ln_k_from_depth(x, p_0, np))
    assert np.max(np.abs(width / exact - 1.0)) < 1e-12
    if p_0 != 1.0:
        by_logs = np.diff(np.log(x))
        assert np.max(np.abs(by_logs / exact - 1.0)) > 1e-8


@pytest.mark.parametrize("p_0", P_0S)
def test_the_depth_gives_the_position_for_every_p_0(p_0):
    # A point K = p_0 - u formed in double precision is off by half the
    # spacing of doubles at p_0, 1e-5 of a cell at a depth of 1e-9. Read by
    # its K, a power law of the depth is then missed by 1e-7; read by its
    # depth, it is met to the order of the Hermite cubic, at every p_0.
    x, f, m = _top_table(p_0)
    rng = np.random.default_rng(7)
    u = np.exp(rng.uniform(np.log(1.01e-9), np.log(9.9e-6), 4000))
    xq = p_0 - u
    nodes = ln_k_from_depth(jnp.asarray(x), p_0, jnp)
    kw = dict(order="cubic", logx=False, logf=True, m=jnp.asarray(m))

    def read(points):
        return np.asarray(interp1d(points, nodes, jnp.asarray(f), 0.0, 0.0, **kw))

    by_u = read(ln_k_from_depth(jnp.asarray(xq), p_0, jnp, jnp.asarray(u))) / u**-3.5
    by_k = read(ln_k_from_depth(jnp.asarray(xq), p_0, jnp)) / u**-3.5
    assert np.max(np.abs(by_u - 1.0)) < 1e-9
    assert np.max(np.abs(by_k - 1.0)) > 100.0 * np.max(np.abs(by_u - 1.0))
    # The error by K grows as one over the depth; the error by the depth
    # does not.
    near = u < 1e-8
    assert np.max(np.abs(by_k[near] - 1.0)) > 1e-8
    assert np.max(np.abs(by_u[near] - 1.0)) < 1e-9


@pytest.mark.parametrize("p_0", P_0S)
def test_the_coordinate_is_ln_k_up_to_the_constant(p_0):
    # Away from the top, where K holds its own digits, the coordinate is
    # ln(K / p_0) on both sides of p_0 / 2, and it has no step there.
    k = p_0 * np.concatenate(
        [np.logspace(-12.0, -0.31, 200), np.linspace(0.4999, 0.5001, 201), [0.7, 0.9]]
    )
    z = ln_k_from_depth(k, p_0, np)
    assert np.max(np.abs(z - np.log(k / p_0))) < 4e-16
    below = k < 0.5 * p_0
    assert np.array_equal(z[below], np.log(k[below] / p_0))
    assert np.all(np.diff(z) > 0.0)


def test_a_depth_that_is_not_finite_means_the_depth_is_not_held():
    p_0 = 0.8349711790741229
    k = p_0 - np.array([3e-9, 2e-7, 0.1, 0.6])
    u = np.array([np.nan, 2.5e-7, np.inf, 0.6])
    plain = ln_k_from_depth(k, p_0, np)
    mixed = ln_k_from_depth(k, p_0, np, u)
    assert mixed[0] == plain[0] and mixed[2] == plain[2]
    assert mixed[1] == np.log1p(-2.5e-7 / p_0)
    # Below p_0 / 2 the point's own K is read, whatever depth is given.
    assert mixed[3] == plain[3]


def test_numpy_and_jax_agree():
    p_0 = 0.6
    k = np.concatenate(
        [p_0 - np.logspace(-9.0, -0.5, 300), np.logspace(-300.0, -2, 50)]
    )
    u = np.where(k > 0.5 * p_0, p_0 - k, np.nan)
    a = ln_k_from_depth(k, p_0, np, u)
    b = np.asarray(ln_k_from_depth(jnp.asarray(k), p_0, jnp, jnp.asarray(u)))
    assert np.max(np.abs(a - b)) <= 4e-16 * np.max(np.abs(a))
    assert np.all(np.isfinite(ln_k_from_depth(np.array([0.0, 1e-320]), p_0, np)))
