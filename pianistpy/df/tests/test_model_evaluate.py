r"""Test of `Model.evaluate` against the DF lookup of the model's table and forms."""

import numpy as np
import pytest

import pianistpy as pp
from pianistpy.df.lookup import log10_df


def test_model_evaluate_reads_the_models_table_and_forms():
    model = pp.solve(
        pp.Component(pp.DoublePowerLaw.hernquist()), pp.Truncation(k_t=0.05)
    )
    p_0 = float(model.form.p_0)
    support = slice(model.table.i_first[0], model.table.i_last[0] + 1)
    nodes = np.asarray(model.table.k[0, support], dtype=np.float64)
    # At the table's nodes, between them, and past the table's last node.
    between = np.sqrt(nodes[:-1] * nodes[1:])
    past = p_0 - np.geomspace(p_0 - nodes[-1], 1e-10, 9)[1:]
    k = np.concatenate([nodes, between, past])
    value = model.evaluate(k)
    assert value.shape == k.shape and value.dtype == np.float64
    assert np.array_equal(
        value, 10.0 ** np.asarray(log10_df(model.table, model.form, k))
    )
    at_nodes = model.evaluate(nodes) / 10.0 ** np.asarray(
        model.table.log_df[0, support]
    )
    assert np.max(np.abs(at_nodes - 1.0)) < 1e-12
    # By the depth near P_0, where P_0 - k loses its digits.
    depth = np.logspace(-14, -9, 6)
    by_depth = model.evaluate(p_0 - depth, depth=depth)
    assert np.all(np.isfinite(by_depth)) and np.all(by_depth >= 0.0)
    # A scalar in, a scalar shape out; zero at and above P_0 and at K = 0.
    assert np.shape(model.evaluate(0.5 * p_0)) == ()
    assert float(model.evaluate(p_0)) == 0.0
    assert float(model.evaluate(0.0)) == 0.0
    # In the physical system the DF is a quantity of mass per volume per
    # velocity cubed, equal to the internal value times the unit factor.
    astropy = pytest.importorskip("astropy")
    physical = model.to("physical", concentration=10.0, mass_0=1e9, r_0=1e3)
    factor = physical.units.convert("potential", 1.0, model.components[0].unit_profile)
    quantity = physical.evaluate(0.5 * p_0 * factor)
    unit = (
        astropy.units.Msun
        / astropy.units.pc**3
        / (astropy.units.km / astropy.units.s) ** 3
    )
    assert quantity.unit.is_equivalent(unit)
