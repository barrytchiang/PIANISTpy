r"""A test of the definition of the line-of-sight route's reads near the top of
F: the route forms every distance to the top and every read of F above half
the end value from the depth of :math:`Q_c` below :math:`P_0`, which the route
holds exactly (`EllipseRoute._top_distance`, `EllipseRoute._plane_s`).

Where the route formed those quantities by the difference
:math:`Q_{\rm end} - Q_c` instead, a row near the center lost the depth's
digits, and a move of the row's support intervals at the level of rounding
moved the row's peak by up to :math:`10^{-7}` of the peak (one over the
projected radius). With the depth carried, the same move leaves the peak
within :math:`10^{-12}`.

The model is the :math:`\beta_{\rm c} = -0.5` member of the truncated NFW
profile of the notebook of Figs. 13, 15 and 16."""

import numpy as np
import pytest

import pianistpy as pp
from pianistpy.observables._ellipse_model import ellipse_route
from pianistpy.observables._losvd_stages import ellipse_rules

pytestmark = pytest.mark.slow

RADII = (2e-10, 2e-9, 2e-8)
LEVEL = 4
MOVE = 1e-13
BOUND = 1e-12


@pytest.fixture(scope="module")
def route():
    """Return the route, with its DF, of the member whose central anisotropy is -0.5."""
    z_t = 0.16502882092587715
    truncated = pp.solve(
        pp.Component(pp.DoublePowerLaw.nfw(), pp.Anisotropy()), pp.Truncation(k_t=z_t)
    )
    model = pp.solve(
        pp.Component(truncated.profile, pp.Anisotropy(beta_c=-0.5)),
        settings=pp.Settings(write_anyway=True),
    )
    return ellipse_route(model, ellipse_rules(model.settings))


@pytest.mark.parametrize("r2d", RADII)
def test_a_rounding_move_of_the_intervals_leaves_the_peak(route, r2d):
    _, v_end, _ = route.breaks_many(np.array([r2d]))
    v_end = float(np.asarray(v_end)[0])
    va = np.concatenate([[0.0], np.geomspace(1e-9 * v_end, 0.95 * v_end, 80)])
    rule, _ = route.rule(r2d)
    trace = []
    route.row(r2d, va, rule, w=np.gradient(va), trace=trace)
    n_p = int(trace[0][0]) * 2**LEVEL
    n_lay = int(trace[0][1]) + LEVEL * route.rules.t_layers
    jv, tl, th = route.supports(r2d, va)
    jv, tl, th, cut = route.l0_split(r2d, va, jv, tl, th)
    rng = np.random.default_rng(1)
    sign_l = np.where(rng.random(tl.size) < 0.5, -1.0, 1.0)
    sign_h = np.where(rng.random(th.size) < 0.5, -1.0, 1.0)
    d = np.asarray(route._row_at(r2d, va, jv, tl, th, rule, n_p, n_lay, cut))
    moved = np.asarray(
        route._row_at(
            r2d,
            va,
            jv,
            tl * (1.0 + MOVE * sign_l),
            th * (1.0 + MOVE * sign_h),
            rule,
            n_p,
            n_lay,
            cut,
        )
    )
    peak = float(np.max(np.abs(d)))
    near = np.abs(d) > 0.5 * peak
    change = float(np.max(np.abs(moved - d)[near])) / peak
    assert change < BOUND, (r2d, change)
