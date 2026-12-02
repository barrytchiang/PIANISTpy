r"""The truncated DF is read from the untruncated table by the depth.

The truncation shifts :math:`\mathcal{K}` by :math:`\mathcal{K}_{\rm t}` and
leaves the depth below the center unchanged, so the truncated DF at a given
depth, plus the constant :math:`F(\mathcal{K}_{\rm t})`, is the untruncated
DF at that depth, whatever :math:`\mathcal{K}_{\rm t}` is. Two truncation
values one unit of rounding apart must therefore give the same truncated DF
at equal depths, to rounding. A sum :math:`\mathcal{K} +
\mathcal{K}_{\rm t}` formed in double precision breaks this where
:math:`1 - \mathcal{K}_{\rm t}` is a rounding tie: about half of the top
nodes are then read at a depth off by one spacing of doubles, a relative
:math:`10^{-7}` at a depth of :math:`10^{-9}`.
"""

import numpy as np
import pytest

import pianistpy as pp
from pianistpy.df.lookup import P_0, evaluate_lookup, prepare_lookup

# 1 - 0.2 and 1 - 0.3 are rounding ties in double precision; 1 - 0.05 is not.
K_TS = [0.2, 0.3, 0.05]


@pytest.fixture(scope="module")
def df():
    return pp.compute_df(pp.Component(pp.DoublePowerLaw.nfw(), pp.Anisotropy()))


def _at_depths(df, k_t, u):
    model = pp.truncate(df, pp.Truncation(k_t=k_t))
    arrays, kinds = prepare_lookup(model.table, model.form, 0)
    p_0 = float(arrays.params[P_0])
    return np.asarray(evaluate_lookup(arrays, kinds, p_0 - u, np, u=u), np.float64)


@pytest.mark.parametrize("k_t", K_TS)
def test_one_unit_of_rounding_in_k_t_leaves_the_truncated_df_at_a_depth(df, k_t):
    u = np.logspace(np.log10(1.2e-9), -6.0, 400)
    here = _at_depths(df, k_t, u)
    next_to = _at_depths(df, float(np.nextafter(k_t, 1.0)), u)
    assert np.all(np.isfinite(here)) and np.all(np.isfinite(next_to))
    # log10 F at equal depths: the two models differ by rounding only. Read
    # by K + K_t, the tie values differ by 1e-7 near the top.
    assert np.max(np.abs(here - next_to)) * np.log(10.0) < 2e-9
