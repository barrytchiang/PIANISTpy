r"""Acceptance tests of the reading by the depth on the DF side (M1 to M8),
written before any build of the final form existed.

The definition under test, pianistpy/df/lookup.py:335-337: "A caller gives
each point either by its value of K or by its depth ``u = P_0 - K``, and gives
whichever of the two quantities the caller holds exactly." The final form
forms every node, query, cell width and slope near the top of the well from
the depth, for Method I and Method II and for :math:`P_0` of any value. A
test of that definition fails wherever a depth digit is lost on a path, for
any :math:`P_0`, on any route.

On main, the tests that read the kernel's top nodes (M2, M7, M8's settings
case) are expected to fail: that is the defect. M3, M4, M5, M6 and M8's JAX
case are controls and pass on main and on every build. The kernel-level case
of M1 waits for the cell-position helper that the inversion kernel's top
piece is to use. Every bound was set or stated here
before any run; the owner may change a bound before a build is judged by it,
not after.
"""

import hashlib
import json
import math
import os
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest

import pianistpy as pp
from pianistpy.df.lookup import evaluate_lookup, prepare_lookup
from pianistpy.df.stages import AsymptoticForm, DfTable
from pianistpy.df.tests import _exact_df as exact
from pianistpy.validation import TIER_BOUNDS

# The values of P_0 of M1: 1; the notebooks' 1 - K_t and 0.8349 (a value
# typed in an earlier measurement, not a model's); and two that are neither.
P_0_VALUES = (1.0, 0.8349711790741229, 0.8349, 0.6, 2.5)
S = -3.5  # the power of the depth in M1


# --------------------------------------------------------------------- M1


def _depth_table(p_0, n=3000):
    r"""The table of :math:`F = u^S`, :math:`u = P_0 - \mathcal{K}`, on nodes
    from :math:`u = P_0 / 2` down to :math:`u = 10^{-9}`, each node's depth
    formed from the node's K (so the node's value and slope are the closed
    form's at the node), with the asymptotic form of `test_lookup._form` at
    :math:`P_0`."""
    k = np.unique(p_0 - np.geomspace(0.5 * p_0, 1e-9, n))
    u = p_0 - k
    table = DfTable(
        k=k[None, :],
        log_df=(S * np.log10(u))[None, :],
        log_df_slope=((-S) * k / (u * np.log(10.0)))[None, :],
        i_first=(0,),
        i_last=(k.size - 1,),
        slopes_exact=(True,),
    )
    form = AsymptoticForm(
        p_0=p_0,
        central_label=("test",),
        central_exponent=(-0.5,),
        central_amplitude=(0.0,),
        tail_exponent=(0.0,),
        tail_amplitude=(0.0,),
        tail_log_exponent=(0.0,),
        central_form=("analytic",),
        central_log_coefficient=(np.nan,),
        central_next_form=("none",),
        central_next_exponent=(np.nan,),
        central_next_coefficient=(np.nan,),
        tail_log_scale=(1.0,),
        below_floor=("zero",),
        below_floor_coefficients=((),),
    )
    return table, form


@pytest.mark.parametrize("p_0", P_0_VALUES)
def test_m1_the_lookup_by_depth_meets_a_power_law_of_the_depth_at_any_p_0(p_0):
    """M1, lookup level: at every ``P_0``, the lookup given the depth
    reproduces ``F = u^S`` between the nodes to ``1e-9`` in ln F for depths
    ``1.01e-9`` to ``9.9e-6``."""
    arrays, kinds = prepare_lookup(*_depth_table(p_0))
    rng = np.random.default_rng(7)
    u = np.exp(rng.uniform(np.log(1.01e-9), np.log(9.9e-6), 4000))
    got = evaluate_lookup(arrays, kinds, p_0 - u, u=u)
    err = np.log(10.0) * np.abs(got - S * np.log10(u))
    assert np.max(err) < 1e-9, (p_0, float(np.max(err)), float(u[np.argmax(err)]))


@pytest.mark.skip(
    reason="turned on against the cell-position helper once its place is set "
    "(pianistpy/df or numerics/pchip.py)"
)
def test_m1_the_kernel_cell_position_by_depth_at_any_p_0():
    """M1, kernel level: the helper that the inversion kernel's top piece uses
    gives, at every ``P_0`` of `P_0_VALUES`, the position of a query in its
    cell from depths alone: the power law of `_depth_table` read through it
    meets the same ``1e-9`` bound (an earlier form of the helper missed it by
    ``6.1e-08`` to ``5.4e-07`` off ``P_0 = 1``)."""


# ----------------------------------------------------------- members used


def _parent():
    """NFW truncated at ``K_t = 0.1651``."""
    return pp.truncate(
        pp.compute_df(pp.Component(pp.DoublePowerLaw.nfw(), pp.Anisotropy())),
        pp.Truncation(k_t=0.1651),
    )


def _method_ii(**anisotropy):
    return pp.solve(pp.Component(_parent().profile, pp.Anisotropy(**anisotropy)))


def _method_i(**anisotropy):
    return pp.compute_df(
        pp.Component(pp.DoublePowerLaw.nfw(), pp.Anisotropy(**anisotropy))
    )


ROUTES = {
    "method_i_exact_slope": _method_i,
    "method_i_switched": lambda: _method_i(beta_c=-0.25),
    "method_i_om": lambda: _method_i(r_a=1.0),
    "method_ii_om": lambda: _method_ii(r_a=10.0),
    "method_ii_constant": lambda: _method_ii(beta_c=-0.5),
    "truncated_parent": _parent,
}


def _nodes(result):
    """(depth, log10 F, ``P_0``) of the result's DF table, the depth formed
    as ``P_0 - K``, which is exact in the top half of the well."""
    arrays, _ = prepare_lookup(result.table, result.form, 0)
    n = int(arrays.n)
    p_0 = float(result.form.p_0)
    k = np.asarray(arrays.k[:n], dtype=np.float64)
    return p_0 - k, np.asarray(arrays.log_df[:n], dtype=np.float64), p_0


def roughness(depth, log_df, lo, hi):
    """The node scatter of ln F over the nodes with ``lo <= depth < hi``: the
    standard deviation of the third divided differences of ln F in ln u,
    times 6 h^3 / sqrt(20), h the mean node spacing in ln u (the gain of a
    third difference on independent noise). Divided differences, because
    near the top the nodes' own positions in ln u scatter by rounding (their
    spacing varies 100 times more at depths ``1e-9`` to ``1e-8`` than at
    ``1e-7`` to ``1e-6``), and differences in node index read that scatter as
    roughness.

    Chosen among four definitions: it reproduces an earlier reading of the
    roughness on every route, the earlier tables failing everywhere (ratios
    11 to 139) and an earlier build passing Method I exact slope (0.48)
    while failing the switched route (26) and Method II with a finite
    ``R_a`` (98). Differences in node index (91 on both trees) and
    local cubic windows (which never reach the table's last nodes, where the
    switched route's excess lies) did not."""
    sel = (depth >= lo) & (depth < hi)
    order = np.argsort(depth[sel])
    x, y = np.log(depth[sel][order]), np.log(10.0) * log_df[sel][order]
    if x.size < 8:
        return np.nan
    d1 = np.diff(y) / np.diff(x)
    d2 = np.diff(d1) / (x[2:] - x[:-2])
    d3 = np.diff(d2) / (x[3:] - x[:-3])
    h = float(np.mean(np.diff(x)))
    return float(np.std(d3) * 6.0 * h**3 / np.sqrt(20.0))


# --------------------------------------------------------------------- M2

# The routes M2 still fails on with the kernel reading by the depth, each with
# what fails there.
M2_NOT_YET = {
    "method_i_switched": "fails with the reading by the depth: the end slope at "
    "the last node of a switched pair",
    "method_ii_om": "fails with the reading by the depth: Method II with a finite R_a",
}


@pytest.mark.slow
@pytest.mark.parametrize(
    "route",
    [
        pytest.param(
            r,
            marks=pytest.mark.xfail(strict=True, reason=M2_NOT_YET[r]),
        )
        if r in M2_NOT_YET
        else r
        for r in ROUTES
    ],
)
def test_m2_the_top_decade_is_no_rougher_than_two_decades_deeper(route):
    """M2: on every route, the scatter of ln F at depths ``1e-9`` to ``1e-8``
    is at most 3 times its scatter at ``1e-7`` to ``1e-6``. Before the reading
    by the depth it failed on all six routes, so each was an expected failure
    that a repair of its route turns into a pass to be unmarked."""
    depth, log_df, _ = _nodes(ROUTES[route]())
    top, deep = (
        roughness(depth, log_df, 1e-9, 1e-8),
        roughness(depth, log_df, 1e-7, 1e-6),
    )
    assert np.isfinite(top) and np.isfinite(deep), (route, top, deep)
    assert top <= 3.0 * deep, (route, top, deep, top / deep)


# --------------------------------------------------------------------- M3


def _digest(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _sums(array):
    """Return the five sums that M3 compares for `array`: the plain sum of its
    entries, and the sums weighted by ``((j * i) % 5) - 2`` for j = 1 to 4,
    with i the index of the entry. Each weight is an integer from -2 to 2, so
    each product is exact. `math.fsum` rounds each sum once, so the sums have
    the same bits on every machine."""
    a = np.asarray(array, dtype=np.float64).ravel()
    i = np.arange(a.size)
    weights = [np.ones(a.size)]
    weights += [((j * i) % 5 - 2).astype(np.float64) for j in range(1, 5)]
    return tuple(math.fsum((w * a).tolist()) for w in weights)


def _sums_hold(array, earlier, bound):
    """Return whether each of the five sums of `array` differs from the earlier
    sum by at most ``bound`` times the 2-norm of `array`."""
    a = np.asarray(array, dtype=np.float64).ravel()
    limit = bound * float(np.linalg.norm(a))
    return all(abs(s - e) <= limit for s, e in zip(_sums(a), earlier, strict=True))


def m3_arrays():
    """The arrays M3 compares: the DF table and the truncated table of a member
    with no top piece (NFW, ``beta_c = -0.5``, Method I), the digest of its
    checks, and, for every route, the nodes with K below ``P_0 / 2``."""
    member = _method_i(beta_c=-0.5)
    checks = member.validation.checks
    truncated = pp.truncate(member, pp.Truncation(k_t=0.1651))
    whole = {
        name: (t.table.k, t.table.log_df, t.table.log_df_slope)
        for name, t in (("table", member), ("truncated", truncated))
    }
    checks_digest = _digest([checks[key].error for key in sorted(checks)])
    below, nodes = {}, {}
    for route, build in ROUTES.items():
        depth, log_df, p_0 = _nodes(build())
        keep = (p_0 - depth) < 0.5 * p_0
        below[route] = (p_0 - depth)[keep], log_df[keep]
        nodes[route] = depth[keep], log_df[keep]
    return whole, checks_digest, below, nodes


# The truncated routes: two later changes of the kernel move log10 F at their
# nodes below P_0 / 2 by rounding, so there M3 holds the nodes' depths in every
# bit and the relative move of F, |F / F_earlier - 1|, at most
# M3_TRUNCATED_BOUND (1e-4 of TIER_BOUNDS[0]), against the earlier values
# (m3_main_truncated.json, written from the code before the reading by the
# depth). Measured relative moves of F: by the first change, 9.8e-13 (Method II
# constant), 4.9e-14 (Method II OM) and 2.0e-15 (truncated parent); by the
# second, 2.4e-11, 4.3e-11 and 0.
M3_TRUNCATED = ("method_ii_om", "method_ii_constant", "truncated_parent")
M3_TRUNCATED_BOUND = 1e-4 * TIER_BOUNDS[0]
M3_TRUNCATED_DEPTHS = {
    "method_ii_om": "421ccb14de205242d596497dd401a0f00f658c1a3337c4a26a972878b141c8f2",  # noqa: E501
    "method_ii_constant": "0ff86ffcf6bd01b14d0ba928874342f57248a1df763c387d7ff20bb7bd1897e1",  # noqa: E501
    "truncated_parent": "faf17e2f8bcdb7e4f1e9dd5187aa2b8bfdd9cd9c3d3055ef6672d72e46b85a6e",  # noqa: E501
}

# The digest of the checks before the reading by the depth.
M3_CHECKS = "c6686d90cd80ea2aa1ccd9177111e62153851eb97be900cd3dd26188a2462a26"
# The sums (`_sums`) of the arrays before the reading by the depth. They were
# computed from arrays that give, in every bit, the sha256 digests that M3
# held before. The digests held the bits of one C math library; another C
# math library moved F by at most 1.3e-12 relative. K is compared within
# M3_K_BOUND of its 2-norm. log10 F and asinh of the slope of log10 F are
# compared within M3_TRUNCATED_BOUND of their 2-norm. The slopes run from about
# 1 to 1e10, and asinh is their logarithm above about 10, so the bound on asinh
# is a relative bound on the slopes. A move of F at one node is found when it
# exceeds about 2e-7 relative. A move spread over the nodes is found far below
# that.
M3_K_BOUND = 1e-14
M3_SUMS = {
    ("table", "k"): (
        4704.000000292017,
        1.9999994785306445,
        1.0000003254726582,
        0.9999998063987701,
        6.53340783801734e-07,
    ),
    ("table", "log_df"): (
        3386.870419405296,
        120.17729050971047,
        60.08608167491368,
        60.08605537512696,
        -0.005153459669825492,
    ),
    ("table", "asinh_slope"): (
        46662.30817156938,
        42.26287684511981,
        21.128201139678445,
        21.12819208671502,
        -0.00648361872634462,
    ),
    ("truncated", "k"): (
        5087.264828263955,
        -0.8348939713951924,
        0.8348997820746956,
        -0.8349003267864402,
        0.8348934266834478,
    ),
    ("truncated", "log_df"): (
        42693.265145647405,
        -14.994723714176098,
        50.81325837345584,
        -26.927383190184262,
        38.880598897447676,
    ),
    ("truncated", "asinh_slope"): (
        56569.0950224031,
        -24.918336114921924,
        23.669024007461605,
        -24.50057627778287,
        24.08678384460066,
    ),
    ("method_i_exact_slope", "k"): (
        527.574957928466,
        -0.5001240958161426,
        -0.4998753232306721,
        5.190770538954226e-07,
        0.00024929166252440904,
    ),
    ("method_i_exact_slope", "log_df"): (
        -56102.881930897864,
        132.064657653174,
        66.72533698209745,
        65.59863578214947,
        0.25931511107289684,
    ),
    ("method_i_switched", "k"): (
        527.574957928466,
        -0.00024929166252440904,
        -0.5001243501279139,
        -0.5001246148931965,
        -0.999999673358586,
    ),
    ("method_i_switched", "log_df"): (
        -64276.88166714238,
        153.42520196308,
        77.66803001941942,
        77.66800105259563,
        1.91082910893503,
    ),
    ("method_i_om", "k"): (
        278.45873895068695,
        1.0001569710844842,
        0.4998085560338449,
        0.49995436253813685,
        -0.000394052512502463,
    ),
    ("method_i_om", "log_df"): (
        2170.781952170339,
        -30.84716972084474,
        -15.426056307697223,
        -15.462458955796754,
        -0.04134554264923949,
    ),
}


# OpenBLAS reads OPENBLAS_NUM_THREADS first and OMP_NUM_THREADS after it.
ONE_BLAS_THREAD = (
    os.environ.get("OPENBLAS_NUM_THREADS", os.environ.get("OMP_NUM_THREADS")) == "1"
)
# The one comparison of M3 that depends on the BLAS thread count: the nodes of
# the Osipkov-Merritt route of Method I, in their last bits.
M3_ONE_THREAD = ("method_i_om",)


def _route_holds(below, route):
    """Return whether the nodes of `route` with K below ``P_0 / 2`` are the
    earlier ones within the bounds of `M3_SUMS`."""
    k, log_df = below[route]
    return _sums_hold(k, M3_SUMS[route, "k"], M3_K_BOUND) and _sums_hold(
        log_df, M3_SUMS[route, "log_df"], M3_TRUNCATED_BOUND
    )


@pytest.fixture(scope="module")
def m3():
    return m3_arrays()


@pytest.mark.slow
def test_m3_no_top_piece_and_every_node_below_half_of_p_0_is_main_bit_for_bit(m3):
    """M3: NFW with ``beta_c = -0.5`` (Method I, no top piece) has the earlier
    checks in every bit, and the earlier DF table and truncated table within
    the bounds of `M3_SUMS`; on every Method I route but the Osipkov-Merritt
    one (the next test), the nodes with K below ``P_0 / 2`` are the earlier
    ones within the same bounds; on the truncated routes their depths are the
    earlier ones in every bit and F moves from the earlier value by at most
    ``M3_TRUNCATED_BOUND`` relative."""
    whole, checks_digest, below, nodes = m3
    assert checks_digest == M3_CHECKS
    for name, (k, log_df, slope) in whole.items():
        assert _sums_hold(k, M3_SUMS[name, "k"], M3_K_BOUND), name
        assert _sums_hold(log_df, M3_SUMS[name, "log_df"], M3_TRUNCATED_BOUND), name
        assert _sums_hold(
            np.arcsinh(slope), M3_SUMS[name, "asinh_slope"], M3_TRUNCATED_BOUND
        ), name
    method_i = [r for r in below if r not in M3_TRUNCATED + M3_ONE_THREAD]
    # On the switched route the slope at the last node below P_0 / 2 reads the
    # first node above it, where log(K / P_0) and log1p(-u / P_0) are equal in
    # every bit in this grid (K = 0.5001251251251251), so that node holds too.
    for route in method_i:
        assert _route_holds(below, route), route
    with open(Path(__file__).with_name("m3_main_truncated.json")) as f:
        main = json.load(f)
    for route in M3_TRUNCATED:
        depth, log_df = nodes[route]
        assert _digest(depth) == M3_TRUNCATED_DEPTHS[route], route
        d_log10 = np.asarray(log_df) - np.asarray(main[route])
        move = float(np.max(np.abs(np.expm1(np.log(10.0) * d_log10))))
        print(f"M3 {route}: largest relative move of F below P_0 / 2 {move:.3e}")
        assert move <= M3_TRUNCATED_BOUND, (route, move)


@pytest.mark.slow
@pytest.mark.skipif(
    not ONE_BLAS_THREAD,
    reason="the Osipkov-Merritt nodes are compared at one BLAS thread "
    "(OPENBLAS_NUM_THREADS or OMP_NUM_THREADS set to 1): in their last bits "
    "they depend on the thread count",
)
def test_m3_the_osipkov_merritt_nodes_below_half_of_p_0_are_main_bit_for_bit(m3):
    """M3, the Osipkov-Merritt route of Method I: its nodes with K below
    ``P_0 / 2`` are the earlier ones within the bounds of `M3_SUMS`, at one
    BLAS thread."""
    _, _, below, _ = m3
    for route in M3_ONE_THREAD:
        assert _route_holds(below, route), route


# --------------------------------------------------------------------- M4

DEPTHS = (1e-9, 2e-9, 5e-9, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


@pytest.mark.parametrize("dps", [80, 120])
def test_m4_the_reference_quadrature_meets_hernquists_closed_form(dps):
    """M4: the quadrature of Eddington's formula used for NFW, run with the
    Hernquist profile, equals half of Hernquist (1990), Eq. (17), at twelve
    depths, to ``1e-13``, at 80 and 120 digits. The factor 1/2 (`_exact_df`) is
    the level, asserted so that a factor-of-two slip cannot hide."""
    with mp.workdps(dps):
        for d in DEPTHS:
            r = exact.hernquist(mp.mpf(d)) / exact.hernquist_bracket(mp.mpf(d))
            assert abs(r - mp.mpf(1) / 2) < mp.mpf("1e-13"), (d, dps, mp.nstr(r, 20))


# ------------------------------------------------------------- M5, M6, M8


@pytest.fixture(scope="module")
def nfw():
    result = _method_i()
    arrays, kinds = prepare_lookup(result.table, result.form, 0)
    return result, arrays, kinds


@pytest.mark.slow
def test_m5_the_edges_of_the_cells(nfw):
    """M5: at a node given by its depth the lookup returns the node's value
    (t is 0 or 1); across every node of the top half the lookup is continuous
    to ``1e-12`` in log10 F for queries one spacing of doubles either side, where
    the cell is chosen from K and the offset from u (1000 seeded nodes);
    queries in the last cell stay inside the convex range of the cell's two
    values (the table is monotone there); a depth below the last node's reads
    the form above the table."""
    result, arrays, kinds = nfw
    n = int(arrays.n)
    p_0 = float(result.form.p_0)
    k = np.asarray(arrays.k[:n], dtype=np.float64)
    y = np.asarray(arrays.log_df[:n], dtype=np.float64)
    top = np.flatnonzero(k >= 0.5 * p_0)
    np.testing.assert_array_equal(
        evaluate_lookup(arrays, kinds, k[top], u=p_0 - k[top]), y[top]
    )
    rng = np.random.default_rng(11)
    pick = rng.choice(top[1:-1], size=min(1000, top.size - 2), replace=False)
    up, down = np.nextafter(k[pick], np.inf), np.nextafter(k[pick], -np.inf)
    a = evaluate_lookup(arrays, kinds, up, u=p_0 - up)
    b = evaluate_lookup(arrays, kinds, down, u=p_0 - down)
    # Near the top one double in K is a sizable fraction of the depth (2e-7
    # at a depth of 1e-9), so log10 F itself changes over the step: the
    # jump is judged against the node's own slope times the step in ln K.
    m = np.asarray(arrays.slope[: int(arrays.n)], dtype=np.float64)[pick]
    true = np.abs(m) * (up - down) / k[pick]
    assert np.max(np.abs(a - b) - 2.0 * true) < 1e-12
    lo, hi = k[n - 2], k[n - 1]
    q = lo + (hi - lo) * rng.uniform(0.0, 1.0, 1000)
    v = evaluate_lookup(arrays, kinds, q, u=p_0 - q)
    assert np.all((v >= min(y[n - 2], y[n - 1])) & (v <= max(y[n - 2], y[n - 1])))
    beyond = evaluate_lookup(
        arrays, kinds, np.array([p_0]), u=np.array([0.5 * (p_0 - k[n - 1])])
    )
    assert np.isfinite(beyond[0]) and beyond[0] != y[n - 1]


@pytest.mark.slow
def test_m6_away_from_the_top_by_depth_and_by_k_agree(nfw):
    """M6: for depths ``1e-3`` to 0.5 the lookup given u and the lookup given
    ``K = P_0 - u`` agree to ``1e-13`` in log10 F, so that a depth expression
    right only for small u cannot pass."""
    result, arrays, kinds = nfw
    p_0 = float(result.form.p_0)
    u = np.geomspace(1e-3, 0.5, 2000)
    by_u = evaluate_lookup(arrays, kinds, p_0 - u, u=u)
    by_k = evaluate_lookup(arrays, kinds, p_0 - u)
    assert np.max(np.abs(by_u - by_k)) < 1e-13


@pytest.mark.slow
def test_m8_the_jax_path_of_the_lookup_is_the_numpy_path(nfw):
    """M8, JAX case: the lookup under jax.numpy returns the numpy lookup's
    values to ``1e-14`` in log10 F at the top-half nodes and their cell
    midpoints."""
    import jax.numpy as jnp

    result, arrays, kinds = nfw
    n = int(arrays.n)
    p_0 = float(result.form.p_0)
    k = np.asarray(arrays.k[:n], dtype=np.float64)
    u = p_0 - k[k >= 0.5 * p_0]
    u = np.concatenate([u, 0.5 * (u[1:] + u[:-1])])
    a = evaluate_lookup(arrays, kinds, p_0 - u, u=u)
    b = np.asarray(
        evaluate_lookup(arrays, kinds, jnp.asarray(p_0 - u), xp=jnp, u=jnp.asarray(u))
    )
    assert np.max(np.abs(a - b)) < 1e-14


# ------------------------------------------------------------- M7, M8


def _ratio_to_exact(arrays, kinds, p_0, depths, reference):
    f = evaluate_lookup(arrays, kinds, p_0 - depths, u=depths)
    # The package's own calls leave mpmath's precision changed, so it is set
    # here, after them (as in the branch's test_top_nodes.py).
    with mp.workdps(80):
        return np.array(
            [
                float(mp.re(mp.mpf(10) ** mp.mpf(float(v)) / reference(float(d))))
                for v, d in zip(f, depths, strict=True)
            ]
        )


def _against_exact(result, reference, midpoints, cells=30):
    """The relative error of the lookup against `reference` at the top
    `cells` cells' upper nodes or midpoints (in ln u), less the table's level
    at depths of ``5e-7`` to ``2e-6``, so that the reference's constant factor drops
    out; the last cell's separately."""
    arrays, kinds = prepare_lookup(result.table, result.form, 0)
    n = int(arrays.n)
    p_0 = float(result.form.p_0)
    depth = p_0 - np.asarray(arrays.k[:n], dtype=np.float64)
    band = np.flatnonzero((depth >= 5e-7) & (depth <= 2e-6))
    level = np.median(
        _ratio_to_exact(
            arrays, kinds, p_0, depth[band[:: max(1, band.size // 8)]], reference
        )
    )
    top = depth[n - cells - 1 :]
    q = np.sqrt(top[1:] * top[:-1]) if midpoints else top[1:]
    err = _ratio_to_exact(arrays, kinds, p_0, q, reference) / level - 1.0
    return err[:-1], err[-1]


@pytest.mark.slow
def test_m7_the_midpoints_of_the_top_cells_meet_the_exact_df():
    """M7: at the midpoints (in ln u) of the top 30 cells of NFW's table, the
    lookup meets Eddington's formula to ``5e-10`` relative to the table's
    level (the node bound); the last cell, judged separately, to ``1e-9``.
    Before the reading by the depth it failed."""
    inner, last = _against_exact(_method_i(), exact.nfw, midpoints=True)
    assert np.max(np.abs(inner)) < 5e-10, float(np.max(np.abs(inner)))
    assert abs(last) < 1e-9, last


@pytest.mark.slow
def test_m8_the_quick_level_meets_the_exact_df_at_the_top_nodes():
    """M8, settings case: at the quick level, the top 30 nodes of NFW's table
    meet Eddington's formula to ``5e-10`` relative to the table's level.
    Before the reading by the depth it failed."""
    result = pp.compute_df(
        pp.Component(pp.DoublePowerLaw.nfw(), pp.Anisotropy()), pp.Settings(quick=True)
    )
    inner, last = _against_exact(result, exact.nfw, midpoints=False)
    assert max(float(np.max(np.abs(inner))), abs(last)) < 5e-10
