r"""Exact isotropic DFs near the top of the well, for the acceptance tests of
the reading by the depth, computed in mpmath and independent of the package.

`eddington` evaluates Eddington's formula

.. math::

    I(\mathcal{K}) = \int_0^{\mathcal{K}} \frac{{\rm d}^2\rho}{{\rm d}P^2}
    \frac{{\rm d}P}{\sqrt{\mathcal{K} - P}}

at a depth :math:`u = P_0 - \mathcal{K}` held exactly, for a profile given by
:math:`P(R)`, :math:`\rho(R)` and their first two derivatives, with
:math:`P_0 = 1`. The substitution :math:`R = R_{\mathcal{K}} (1 + x^2)`
removes the square-root singularity at the upper limit. The boundary terms
of Eddington's formula vanish for the two profiles here
(:math:`{\rm d}\rho/{\rm d}P \to 0` as :math:`P \to 0`).

With :math:`G = M = a = 1`, the DF is :math:`F = I / (\sqrt{8}\,\pi^2)`. For
the Hernquist profile written as :math:`\rho = 1/(R (1 + R)^3)`, without its
:math:`1/(2\pi)`, Hernquist (1990), Eq. (17), then gives
:math:`I = \tfrac{1}{2}\,H(u)` exactly, with `hernquist_bracket` the bracket
of that equation times :math:`u^{-5/2}`. The factor 1/2 is the level that the
control asserts (an earlier form of this reference had subtracted a factor
of 2 instead of dividing by it).
"""

import mpmath as mp


def eddington(depth, p, p1, p2, rho1, rho2):
    """Eddington's integral I at the depth `depth` for the profile given by
    (P, P', P'', rho', rho'')."""
    d = mp.mpf(depth)
    r_k = mp.findroot(lambda r: 1 - p(r) - d, (2 * d, 2.1 * d), solver="anderson")
    k = p(r_k)

    def integrand(x):
        r = r_k * (1 + x * x)
        d1 = p1(r)
        d2 = (rho2(r) * d1 - rho1(r) * p2(r)) / d1**3
        if x < mp.mpf(10) ** -20:
            return d2 * (-d1) * 2 * r_k / mp.sqrt(-d1 * r_k)
        return d2 * (-d1) * 2 * r_k * x / mp.sqrt(k - p(r))

    nodes = [mp.mpf(0)] + [mp.mpf(10) ** j for j in range(14)] + [mp.inf]
    return mp.quad(integrand, nodes)


# NFW: P = ln(1 + R) / R, rho = 1 / (R (1 + R)^2).
NFW = (
    lambda r: mp.log1p(r) / r,
    lambda r: 1 / (r * (1 + r)) - mp.log1p(r) / r**2,
    lambda r: (
        -(1 + 2 * r) / (r * (1 + r)) ** 2
        - 1 / (r**2 * (1 + r))
        + 2 * mp.log1p(r) / r**3
    ),
    lambda r: -1 / (r**2 * (1 + r) ** 2) - 2 / (r * (1 + r) ** 3),
    lambda r: (
        2 / (r**3 * (1 + r) ** 2) + 4 / (r**2 * (1 + r) ** 3) + 6 / (r * (1 + r) ** 4)
    ),
)

# Hernquist: P = 1 / (1 + R), rho = 1 / (R (1 + R)^3).
HERNQUIST = (
    lambda r: 1 / (1 + r),
    lambda r: -1 / (1 + r) ** 2,
    lambda r: 2 / (1 + r) ** 3,
    lambda r: -(1 + 4 * r) / (r**2 * (1 + r) ** 4),
    lambda r: 2 * (10 * r**2 + 5 * r + 1) / (r**3 * (1 + r) ** 5),
)


def hernquist_bracket(depth):
    """Hernquist (1990), Eq. (17), without its constant factor, at the depth
    u = 1 - q^2 held exactly."""
    d = mp.mpf(depth)
    q2 = 1 - d
    q = mp.sqrt(q2)
    return d ** mp.mpf(-2.5) * (
        3 * mp.asin(q) + q * mp.sqrt(d) * (1 - 2 * q2) * (8 * q2 * q2 - 8 * q2 - 3)
    )


def nfw(depth):
    """Eddington's integral I for NFW at the depth `depth`."""
    return eddington(depth, *NFW)


def hernquist(depth):
    """Eddington's integral I for Hernquist at the depth `depth` (equal to
    `hernquist_bracket` / 2)."""
    return eddington(depth, *HERNQUIST)
