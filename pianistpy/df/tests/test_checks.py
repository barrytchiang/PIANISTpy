"""Tests of `table_checks`, `slope_column_excess` and `validity_certificate`.

`table_checks` reads the checks of a DF table: the exponent of the DF at the
center and the error that the stated slope column makes. `validity_certificate`
states, from closed forms, whether float64 holds the DF and the radius at the
table's top.
"""

import math

import numpy as np
import pytest

from pianistpy.df.analytic import hernquist_df
from pianistpy.df.checks import (
    measure_table,
    slope_column_excess,
    table_checks,
    validity_certificate,
)
from pianistpy.exceptions import ResultError


def test_the_certificate_of_a_hernquist_table():
    # For inner slope gamma = 1, DF exponent kappa = -5/2 at the center and the
    # table's top at a depth of 1e-9 below the central potential, the projected
    # log10 F at the table's top is 22.5 and the projected log10 R there is -9.
    # Float64 represents both the DF and the radius at the table's top.
    cert = validity_certificate(1.0, -2.5, 1e-9)
    assert cert["valid_gamma"] and cert["linearF_representable"]
    assert cert["proj_log10F_at_ceiling"] == pytest.approx(22.5)
    assert cert["inner_R_exponent"] == 1.0
    assert cert["proj_log10R_at_ceiling"] == pytest.approx(-9.0)
    assert cert["R_representable"]


def test_no_exponent_without_a_valid_inner_slope():
    cert = validity_certificate(2.5, -2.5, 1e-9)
    assert not cert["valid_gamma"]
    assert math.isnan(cert["kappa_top"]) and not cert["linearF_representable"]


def _hernquist_table(n=400):
    # The nodes are uniform in x = ln(k / (1 - k)), from k = 1e-6 to the depth
    # 1 - k = 1e-6 below the central potential 1. The table holds k, log10 of the
    # closed-form Hernquist DF and the DF's derivative in k.
    x = np.linspace(np.log(1e-6), np.log((1.0 - 1e-6) / 1e-6), n)
    k = 1.0 / (1.0 + np.exp(-x))
    f, ddf = hernquist_df(k)
    return k, np.log10(f), ddf


def test_the_exact_slope_column_is_within_1e_6():
    k, log_df, ddf = _hernquist_table()
    slope = k * ddf * 10.0 ** (-log_df) / np.log(10.0)
    assert np.max(slope_column_excess(np.log(k), log_df, slope)) < 1e-6


def test_a_wrong_slope_column_is_refused():
    k, log_df, ddf = _hernquist_table()
    top = {"top_kappa": -2.5}
    with pytest.raises(ResultError):
        table_checks(k, log_df, -ddf, 1.0, top)


def test_the_stated_exponent_of_the_hernquist_center():
    # The Hernquist DF goes as u^(-5/2) in the depth u = 1 - k at the center, so
    # the slope of the table's top decade must be within 1e-4 of the stated
    # exponent -5/2.
    k, log_df, ddf = _hernquist_table()
    checks = table_checks(k, log_df, ddf, 1.0, {"top_kappa": -2.5})
    assert checks.kappa == -2.5
    assert checks.kappa_residual < 1e-4
    assert checks.k_top == k[-1]
    assert math.isnan(checks.edge_rel_at_floor)


# The refusals and the branches of the checks, one rule per test. Each table is
# a closed form on a few hundred nodes, so each test runs in milliseconds.


def _power_table(n=61, log10_u_top=-6.0, exponent=-2.5):
    # A pure power law in the depth u = 1 - k, F = u**exponent, on nodes
    # uniform in log10 u from u = 0.5 down to the top depth.
    u = 10.0 ** np.linspace(np.log10(0.5), log10_u_top, n)
    return 1.0 - u, exponent * np.log10(u)


def _hernquist_below(k, n=20):
    # Nodes below the table's first K that end at the first K exactly.
    kb = np.geomspace(1e-8, k[0], n)
    kb[-1] = k[0]
    fb, ddfb = hernquist_df(kb)
    return kb, np.log10(fb), ddfb


def test_fewer_than_five_nodes_have_no_slope_excess():
    x = np.log(np.array([0.1, 0.2, 0.3, 0.4]))
    assert np.array_equal(slope_column_excess(x, x, 5.0 + x), np.zeros(4))


def test_a_next_term_without_finite_coefficients_is_refused():
    k, log_df, ddf = _hernquist_table()
    top = {
        "top_form": "power",
        "top_kappa": -2.5,
        "top_singular_exponent": -2.5,
        "top_amplitude": 1.0,
        "top_next_form": "log_power",
        "top_next_exponent": math.nan,
        "top_next_coefficient": 1.0,
    }
    with pytest.raises(ResultError, match="next term 'log_power'"):
        table_checks(k, log_df, ddf, 1.0, top)


def test_a_top_decade_of_fewer_than_five_nodes():
    # About two nodes per decade of the depth: the top decade holds two nodes.
    k, log_df = _power_table(n=12)
    with pytest.raises(ResultError, match="Only 2 nodes in the last decade"):
        table_checks(k, log_df, None, 1.0, {"top_kappa": -2.5})
    measured = measure_table(k, log_df, None, 1.0, {"top_kappa": -2.5})
    assert measured.kappa == -2.5 and measured.kappa_residual == np.inf
    assert math.isnan(measure_table(k, log_df, None, 1.0, {}).kappa)


@pytest.mark.parametrize(
    "top",
    [
        {"top_form": "power", "top_kappa": -2.5},
        {"top_form": "log", "top_kappa": 0.0},
        {"top_form": "unknown", "top_kappa": -2.5},
    ],
)
def test_a_stated_form_without_its_coefficient_is_refused(top):
    k, log_df, ddf = _hernquist_table()
    with pytest.raises(ResultError, match="without its finite coefficient"):
        table_checks(k, log_df, ddf, 1.0, top)


def test_a_constant_plus_power_center_describes_its_own_table():
    # F = 2 + 3 sqrt(u): less the singular part, F is the constant 2, so the
    # table less its singular part does not change across the top decade.
    k, _ = _power_table(n=241)
    u = 1.0 - k
    top = {
        "top_form": "constant_plus_power",
        "top_kappa": 0.0,
        "top_singular_exponent": 0.5,
        "top_amplitude": 3.0,
    }
    checks = table_checks(k, np.log10(2.0 + 3.0 * np.sqrt(u)), None, 1.0, top)
    assert checks.kappa == 0.0
    assert checks.kappa_residual < 1e-6


def test_a_stated_form_that_does_not_describe_the_table():
    # The stated amplitude is twice the table's: the table less the stated
    # singular part changes by about F_top across the top decade.
    k, log_df = _power_table(n=241)
    top = {
        "top_form": "power",
        "top_kappa": -2.5,
        "top_singular_exponent": -2.5,
        "top_amplitude": 2.0,
    }
    with pytest.raises(ResultError, match="does not describe the table"):
        table_checks(k, log_df, None, 1.0, top)
    measured = measure_table(k, log_df, None, 1.0, top)
    assert measured.kappa_residual == pytest.approx(1.0, abs=0.01)
    exact = table_checks(k, log_df, None, 1.0, dict(top, top_amplitude=1.0))
    assert exact.kappa_residual < 1e-6


def test_a_stated_exponent_that_the_table_converges_to():
    # F = u**(-5/2) (1 + u) down to the depth 1e-4: the local exponent is
    # -5/2 + u / (1 + u), so the fitted exponent differs from -5/2 by a gap
    # that shrinks tenfold per decade toward the center.
    k, log_df = _power_table(n=241, log10_u_top=-4.0)
    log_df = log_df + np.log10(2.0 - k)
    checks = table_checks(k, log_df, None, 1.0, {"top_kappa": -2.5})
    assert checks.kappa == -2.5
    assert 1e-5 < checks.kappa_residual < 1e-2


def test_a_stated_exponent_that_the_table_does_not_reach():
    # The table's exponent is -5/2 on every decade; the stated one is -2.
    k, log_df = _power_table(n=241)
    with pytest.raises(ResultError, match="does not converge to its stated exponent"):
        table_checks(k, log_df, None, 1.0, {"top_kappa": -2.0})
    measured = measure_table(k, log_df, None, 1.0, {"top_kappa": -2.0})
    assert measured.kappa == -2.0 and measured.kappa_residual == np.inf


def test_a_stated_exponent_reached_one_decade_below_the_top():
    # The exponent is the stated -5/2 below the top decade and -2.51 inside it:
    # the gaps do not shrink toward the center, and the second gap is zero.
    k, log_df = _power_table(n=241)
    log10_u = np.log10(1.0 - k)
    log_df = log_df + 0.01 * np.clip(-5.0 - log10_u, 0.0, None)
    checks = table_checks(k, log_df, None, 1.0, {"top_kappa": -2.5})
    assert checks.kappa_residual == pytest.approx(np.log(10.0) * 0.01, rel=1e-3)


def test_a_table_that_is_not_finite_inside_its_support_is_refused():
    k, log_df, ddf = _hernquist_table()
    log_df[0], log_df[10] = -np.inf, np.nan
    with pytest.raises(ResultError, match="not finite inside its support"):
        table_checks(k, log_df, ddf, 1.0, {"top_kappa": -2.5})


def test_the_nodes_below_the_floor_join_the_table():
    k, log_df, ddf = _hernquist_table()
    kb, lgb, ddfb = _hernquist_below(k)
    top = {"top_kappa": -2.5}
    below = {"K": kb[::-1], "logF": lgb[::-1], "dFdK": ddfb[::-1]}
    checks = table_checks(k, log_df, ddf, 1.0, top, below=below)
    assert abs(checks.below_join) < 1e-12
    assert checks.slope_column_excess < 1e-6
    no_slope = table_checks(k, log_df, ddf, 1.0, top, below={"K": kb, "logF": lgb})
    assert no_slope.slope_column_excess == 0.0


def test_nodes_below_the_floor_that_do_not_end_at_the_floor_are_refused():
    k, log_df, ddf = _hernquist_table()
    kb, lgb, _ = _hernquist_below(k)
    top = {"top_kappa": -2.5}
    for bad in ({"K": 2.0 * kb, "logF": lgb}, {"K": kb, "logF": lgb * np.nan}):
        with pytest.raises(ResultError, match="not a finite table ending"):
            table_checks(k, log_df, ddf, 1.0, top, below=bad)


def test_nodes_below_the_floor_that_do_not_join_the_table_are_refused():
    k, log_df, ddf = _hernquist_table()
    kb, lgb, _ = _hernquist_below(k)
    top = {"top_kappa": -2.5}
    with pytest.raises(ResultError, match=r"do not join .* off by 2\.\d+e-01"):
        table_checks(k, log_df, ddf, 1.0, top, below={"K": kb, "logF": lgb + 0.1})
    # Nodes that end below the floor leave the join unmeasured.
    with pytest.raises(ResultError, match="do not join .* off by nan"):
        table_checks(k, log_df, ddf, 1.0, top, below={"K": 0.5 * kb, "logF": lgb})


def test_a_tail_that_does_not_join_the_table_is_refused():
    # The pure power-law tail A k**(-a) through the table's first node joins
    # the table; the same tail at twice the amplitude does not.
    k, log_df, ddf = _hernquist_table()
    top = {"top_kappa": -2.5}
    amplitude = 10.0 ** log_df[0] * k[0] ** -2.5
    joined = table_checks(k, log_df, ddf, 1.0, top, tail={"A": amplitude, "a": -2.5})
    assert abs(joined.tail_join) < 1e-12
    with pytest.raises(ResultError, match="tail does not join"):
        table_checks(k, log_df, ddf, 1.0, top, tail={"A": 2.0 * amplitude, "a": -2.5})
    measured = measure_table(
        k,
        log_df,
        k * ddf * 10.0 ** (-log_df) / np.log(10.0),
        1.0,
        top,
        tail={"A": 2.0 * amplitude, "a": -2.5},
    )
    assert measured.tail_join == pytest.approx(1.0)


def test_the_taylor_form_at_the_floor():
    k, log_df, ddf = _hernquist_table()
    top = {"top_kappa": -2.5}
    f_1 = 10.0 ** log_df[0] / k[0]
    agreed = table_checks(k, log_df, ddf, 1.0, top, edge_taylor=(f_1, 0.0, k[0]))
    assert abs(agreed.edge_rel_at_floor) < 1e-12
    with pytest.raises(ResultError, match="floor is above the Taylor form's switch"):
        table_checks(k, log_df, ddf, 1.0, top, edge_taylor=(f_1, 0.0, 0.5 * k[0]))
    with pytest.raises(ResultError, match="Taylor form disagrees"):
        table_checks(k, log_df, ddf, 1.0, top, edge_taylor=(2.0 * f_1, 0.0, k[0]))


def test_the_boundary_form_at_the_floor():
    k, log_df, ddf = _hernquist_table()
    top = {"top_kappa": -2.5}
    c_0 = 10.0 ** log_df[0] / k[0] ** 2.5
    agreed = table_checks(k, log_df, ddf, 1.0, top, boundary_form=(2.5, c_0, 0.0))
    assert abs(agreed.edge_rel_at_floor) < 1e-12
    with pytest.raises(ResultError, match="boundary form disagrees"):
        table_checks(k, log_df, ddf, 1.0, top, boundary_form=(2.5, 2.0 * c_0, 0.0))
    with pytest.raises(ResultError, match="both a Taylor form and a boundary form"):
        table_checks(
            k,
            log_df,
            ddf,
            1.0,
            top,
            edge_taylor=(10.0 ** log_df[0] / k[0], 0.0, k[0]),
            boundary_form=(2.5, c_0, 0.0),
        )
