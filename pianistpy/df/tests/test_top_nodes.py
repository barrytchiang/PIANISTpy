"""The DF table's nodes near its top against the exact isotropic DF.

A node at a depth ``u = P_0 - K`` below about ``1e-6`` is read by the rows'
top piece at points whose depths the piece holds exactly. The table must
then meet the exact DF there as well as it does farther from the center:
the error of a node, less the table's level at depths of ``5e-7`` to
``2e-6``, stays below ``5e-10`` down to the table's last node at a depth
of ``1e-9``. A top piece that hands its source the potential formed from
the depth, and not the depth, misses this bound by a factor of 70 or more.
"""

import mpmath as mp
import numpy as np
import pytest

import pianistpy as pp
from pianistpy.df.lookup import evaluate_lookup, prepare_lookup

BOUND = 5e-10


def _hernquist(depth):
    # Hernquist (1990), Eq. (17), up to its constant factor, with q^2 = K and
    # 1 - q^2 the depth, which is given exactly.
    d = mp.mpf(depth)
    q2 = 1 - d
    q = mp.sqrt(q2)
    return d ** mp.mpf(-2.5) * (
        3 * mp.asin(q) + q * mp.sqrt(d) * (1 - 2 * q2) * (8 * q2 * q2 - 8 * q2 - 3)
    )


def _p(r):
    return mp.log1p(r) / r


def _p1(r):
    return 1 / (r * (1 + r)) - mp.log1p(r) / r**2


def _p2(r):
    return (
        -(1 + 2 * r) / (r * (1 + r)) ** 2
        - 1 / (r**2 * (1 + r))
        + 2 * mp.log1p(r) / r**3
    )


def _rho1(r):
    return -1 / (r**2 * (1 + r) ** 2) - 2 / (r * (1 + r) ** 3)


def _rho2(r):
    return (
        2 / (r**3 * (1 + r) ** 2) + 4 / (r**2 * (1 + r) ** 3) + 6 / (r * (1 + r) ** 4)
    )


def _nfw(depth):
    # Eddington's formula for P = ln(1 + R) / R, rho = 1 / (R (1 + R)^2), up
    # to its constant factor; R = R_K (1 + x^2) removes the square-root
    # singularity at the upper limit.
    d = mp.mpf(depth)
    r_k = mp.findroot(lambda r: 1 - _p(r) - d, (2 * d, 2.1 * d), solver="anderson")
    k = _p(r_k)

    def integrand(x):
        r = r_k * (1 + x * x)
        p1 = _p1(r)
        d2 = (_rho2(r) * p1 - _rho1(r) * _p2(r)) / p1**3
        if x < mp.mpf(10) ** -20:
            return d2 * (-p1) * 2 * r_k / mp.sqrt(-p1 * r_k)
        return d2 * (-p1) * 2 * r_k * x / mp.sqrt(k - _p(r))

    nodes = [mp.mpf(0)] + [mp.mpf(10) ** j for j in range(14)] + [mp.inf]
    return mp.quad(integrand, nodes)


@pytest.mark.parametrize(
    ("profile", "exact", "stride"),
    [
        (pp.DoublePowerLaw(1.0, 4.0, 1.0), _hernquist, 1),
        (pp.DoublePowerLaw.nfw(), _nfw, 60),
    ],
    ids=["hernquist", "nfw"],
)
def test_the_top_nodes_meet_the_exact_isotropic_df(profile, exact, stride):
    df = pp.compute_df(pp.Component(profile, pp.Anisotropy()))
    arrays, kinds = prepare_lookup(df.table, df.form, 0)
    n = int(arrays.n)
    depth = 1.0 - np.asarray(arrays.k[:n], dtype=np.float64)
    band = np.flatnonzero((depth >= 5e-7) & (depth <= 2e-6))
    level = band[:: max(1, band.size // (4 if stride > 1 else 40))]
    top = np.flatnonzero(depth < 1e-7)[::-1][::stride]  # from the last node down
    assert level.size >= 4 and top.size >= 12 and float(depth[top].min()) < 1.1e-9

    def ratio_to_exact(i):
        f = evaluate_lookup(arrays, kinds, 1.0 - depth[i], np, u=depth[i])
        # The package's own calls leave mpmath's precision changed, so the
        # precision is set here, after them, and for this block alone.
        with mp.workdps(80):
            return np.array(
                [
                    float(mp.mpf(10) ** mp.mpf(float(v)) / exact(float(d)))
                    for v, d in zip(f, depth[i], strict=True)
                ]
            )

    ratio = ratio_to_exact(top) / np.median(ratio_to_exact(level)) - 1.0
    assert np.max(np.abs(ratio)) < BOUND
