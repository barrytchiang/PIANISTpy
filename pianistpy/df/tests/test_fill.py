"""Tests of the fills of the profile's rows and of the rows' mass column.

The outer fill (`fill._low_psi_fill`) replaces the rows whose potential lies
at or below a threshold by rows on potentials geometric from the threshold
down to `K_FLOOR`; its tables here are closed forms. The tests of the inner
fill, of `profile_rows` and of the mass column start from the stages of one
truncated Hernquist model (`truncation_chain`) and change one input each.
"""

import dataclasses

import numpy as np
import pytest
from scipy.integrate import quad

from pianistpy import Anisotropy, Component, DoublePowerLaw
from pianistpy.df import compute_df
from pianistpy.df.fill import (
    _high_psi_fill,
    _low_psi_fill,
    _mass,
    fill_profile,
    profile_rows,
)
from pianistpy.df.truncated import truncation_chain
from pianistpy.df.truncation import K_FLOOR
from pianistpy.exceptions import AccuracyError, InputError


def _rows(n=121, r_max=1e6):
    # The potential 1 / r and the density Phi**4 on radii geometric from 1 to
    # r_max: a pure power law of the density in the potential.
    r = np.geomspace(1.0, r_max, n)
    return r, 1.0 / r, r**-4.0


def _fill(threshold, r, phi, rho, valid=None, edge=None):
    valid = np.ones(r.size, dtype=bool) if valid is None else valid
    return _low_psi_fill(
        r,
        phi,
        rho,
        threshold,
        r[valid],
        phi[valid],
        rho[valid],
        8,
        0.5,
        valid,
        edge,
        1.0,
    )


def test_the_fill_runs_geometrically_from_the_threshold_to_the_floor():
    r, phi, rho = _rows()
    r_f, phi_f, rho_f = _fill(1e-3, r, phi, rho)
    assert np.all(np.diff(r_f) >= 0.0)
    # The rows above the threshold are the given rows.
    above = phi_f > 1e-3
    assert np.array_equal(r_f[above], r[phi > 1e-3])
    assert np.array_equal(rho_f[above], rho[phi > 1e-3])
    # At least 100 potentials, at least 8 per half decade, with one ratio.
    filled = np.sort(phi_f[~above])[::-1]
    assert filled.size == 7 * 2 * 8 - 1
    assert filled[-1] == pytest.approx(K_FLOOR, rel=1e-12)
    assert filled[0] < 1e-3
    assert np.allclose(filled[1:] / filled[:-1], filled[1] / filled[0], rtol=1e-12)


def test_the_fill_interpolates_the_rows_and_extrapolates_their_slope():
    # Down to the solve's lowest potential 1e-6 the radius interpolates the
    # rows; below it the radius is the solve's last radius. The density of a
    # pure power law is the power law on every filled potential.
    r, phi, rho = _rows()
    r_f, phi_f, rho_f = _fill(1e-3, r, phi, rho)
    filled = phi_f <= 1e-3
    inside = filled & (phi_f >= 1e-6)
    assert np.allclose(r_f[inside], 1.0 / phi_f[inside], rtol=1e-12)
    assert np.allclose(r_f[filled & (phi_f < 1e-6)], r[-1], rtol=1e-12)
    assert np.allclose(rho_f[filled], phi_f[filled] ** 4.0, rtol=1e-9)


def test_the_rows_return_unchanged_where_the_fill_cannot_be_made():
    r, phi, rho = _rows()
    for same in (
        _fill(None, r, phi, rho),
        _fill(1e-3, r, phi, rho, valid=np.zeros(r.size, dtype=bool)),
        _fill(2.0, r, phi, rho),
        _fill(1e-7, r, phi, rho),
        # Fewer than four rows from the threshold's radius outward.
        _fill(phi[-3], r, phi, rho),
    ):
        assert same[0] is r and same[1] is phi and same[2] is rho


def test_the_density_below_the_taylor_switch_is_the_closed_form():
    # Below the switch the truncated DF is F1 K + F2 K**2 / 2, and the density
    # of an isotropic model is 4 pi sqrt(2) times the integral of
    # F(K) sqrt(Phi - K) over K from 0 to Phi.
    r, phi, rho = _rows()
    f_1, f_2, k_switch = 3.0, 5.0, 1e-5
    edge = (f_1, f_2, k_switch, 0.0, "OM_I", 1.0)
    r_f, phi_f, rho_f = _fill(1e-3, r, phi, rho, edge=edge)
    plain = _fill(1e-3, r, phi, rho)
    below = phi_f < k_switch
    assert np.array_equal(rho_f[~below], plain[2][~below])
    for i in np.flatnonzero(below)[[0, -1]]:
        p = phi_f[i]
        integral = quad(
            lambda x, p=p: (f_1 * x * p + 0.5 * f_2 * (x * p) ** 2) * np.sqrt(1.0 - x),
            0.0,
            1.0,
            epsabs=0.0,
            epsrel=1e-12,
        )[0]
        isotropic = 4.0 * np.pi * np.sqrt(2.0) * p**1.5 * integral
        # The OM factor of the edge at R_a = 1 is 1 + R**2.
        assert rho_f[i] * (1.0 + r_f[i] ** 2) == pytest.approx(isotropic, rel=1e-10)


def test_a_type_ii_edge_row_at_or_beyond_r_a_is_refused():
    r, phi, rho = _rows()
    with pytest.raises(InputError, match="lies at or beyond R_a"):
        _fill(1e-3, r, phi, rho, edge=(3.0, 5.0, 1e-5, 0.0, "OM_II", 10.0))


@pytest.fixture(scope="module")
def chain():
    # Every stage of the isotropic Hernquist model truncated at K_t = 0.2,
    # whose central potential is P_0 = 0.8 and whose center is a lowered one.
    df = compute_df(Component(DoublePowerLaw.hernquist(), Anisotropy(), name="hern"))
    stages = truncation_chain(df, 0.2)
    stages["settings"] = dict(df.settings.truncation, log10_r_max=stages["log10_r_max"])
    return stages


def _filled(chain, center=None, rho=None):
    at = chain["center_in"]
    return fill_profile(
        chain["solve"],
        chain["rho"] if rho is None else rho,
        at["p_0"],
        chain["center"] if center is None else center,
        at["profile"],
        at["bc"],
        at["factor"],
        (*chain["source"].taylor, at["bc"], "isotropic", 1.0),
        chain["ode_in"],
        chain["settings"],
    )


def _made_rows(chain, center=None, filled=None):
    at = chain["center_in"]
    return profile_rows(
        chain["filled"] if filled is None else filled,
        chain["solve"],
        at["p_0"],
        chain["center"] if center is None else center,
        at["profile"],
        at["bc"],
        at["k_t"],
        1.0,
        at["q"],
        at["df"],
        at["f_at_k_t"],
    )


def _other_center(chain, **changed):
    center = chain["center"]
    return dataclasses.replace(center, lowered=dict(center.lowered, **changed))


def test_the_stages_rebuild_the_chain_s_own_rows(chain):
    filled = _filled(chain)
    assert np.array_equal(filled.r, chain["filled"].r)
    assert np.array_equal(filled.rho, chain["filled"].rho)
    made = _made_rows(chain)
    assert np.array_equal(made.mass, chain["rows"].mass)
    assert made.ceiling["set_by"] == chain["rows"].ceiling["set_by"]


def test_a_lowered_center_of_another_central_potential_is_refused(chain):
    other = _other_center(chain, P0=0.5)
    with pytest.raises(InputError, match="these rows are P0 = 0.8, bc = 0.0"):
        _filled(chain, center=other)
    with pytest.raises(InputError, match="this mass column is P0 = 0.8, bc = 0.0"):
        _made_rows(chain, center=other)


def test_rows_that_disagree_with_the_lowered_center_are_refused(chain):
    # A density 1.5 times the solve's agrees with the center's series nowhere.
    with pytest.raises(AccuracyError, match="agree in no half-decade of depth"):
        _filled(chain, rho=1.5 * np.asarray(chain["rho"]))


def test_the_mass_ceiling_stops_at_the_lowered_center_s_reach(chain):
    assert chain["rows"].ceiling["set_by"] != "center_reach"
    reach = 0.5 * chain["rows"].ceiling["r_ceil"]
    made = _made_rows(chain, center=_other_center(chain, R_hi=reach))
    assert made.ceiling["set_by"] == "center_reach"
    assert made.ceiling["r_ceil"] == reach


def test_a_row_without_a_finite_density_is_dropped(chain):
    filled = chain["filled"]
    rho = np.array(filled.rho, dtype=np.float64)
    rho[5] = np.nan
    made = _made_rows(chain, filled=dataclasses.replace(filled, rho=rho))
    assert made.r.size == chain["rows"].r.size - 1
    assert np.all(np.isfinite(made.mass))


def test_rows_without_the_fill_s_depths_take_the_solve_s(chain):
    bare = dataclasses.replace(chain["filled"], u_fill_r=None, u_fill=None)
    made = _made_rows(chain, filled=bare)
    assert made.r.size == chain["rows"].r.size
    assert np.all(np.isfinite(made.u))


@pytest.mark.parametrize("outside", [0, 1])
def test_the_mass_with_fewer_than_two_rows_outside_the_ceiling(chain, outside):
    # Inside the ceiling the mass is the series'; one row outside adds one
    # trapezoid of 4 pi r**2 rho from the ceiling.
    at, rows = chain["center_in"], chain["rows"]
    r_ceil = float(rows.ceiling["r_ceil"])
    n = int(np.sum(rows.r <= r_ceil)) + outside
    r, rho = np.asarray(rows.r)[:n], np.asarray(rows.rho)[:n]
    mass, zone = _mass(
        r, rho, chain["center"], at["profile"], at["p_0"], r_ceil, at["bc"]
    )
    inside = n - outside
    assert np.allclose(mass[:inside], np.asarray(rows.mass)[:inside], rtol=1e-12)
    assert zone["levels"] == 0 and zone["nodes"] == 2 * outside
    if outside:
        rho_ceil = np.interp(r_ceil, r, rho)
        at_ceil, _ = _mass(
            np.array([r_ceil]),
            np.array([rho_ceil]),
            chain["center"],
            at["profile"],
            at["p_0"],
            r_ceil,
            at["bc"],
        )
        ring = 2.0 * np.pi * (r_ceil**2 * rho_ceil + r[-1] ** 2 * rho[-1])
        assert mass[-1] == pytest.approx(
            at_ceil[0] + ring * (r[-1] - r_ceil), rel=1e-12
        )


def test_no_inner_fill_where_the_rows_reach_the_join_depth(chain):
    # No depth bin is short and the threshold depth lies inside the join
    # depth: the rows return as given, without a fill.
    at, filled = chain["center_in"], chain["filled"]
    r, phi, rho = filled.r, filled.phi, filled.rho
    out = _high_psi_fill(
        r, phi, rho, None, 1e-9, None, r, phi, rho, 8, 0.5, chain["center"],
        at["profile"], at["p_0"], 1e-8, at["bc"], at["factor"], chain["solve"],
        chain["ode_in"],
    )  # fmt: skip
    assert out[0] is r and out[1] is phi and out[2] is rho and out[3] is None


def test_a_first_order_center_fills_from_the_series_join(chain):
    # Without the lowered center, the inner fill takes the first-order
    # deficit and joins at the series' own join depth; with it, the join
    # moves in to a row depth where the solve's rows agree with the series.
    first = dataclasses.replace(chain["center"], lowered=None)
    filled = _filled(chain, center=first)
    assert filled.threshold == chain["filled"].threshold
    assert filled.join > chain["filled"].join
    assert np.all(np.isfinite(filled.rho)) and np.all(np.diff(filled.r) > 0.0)
