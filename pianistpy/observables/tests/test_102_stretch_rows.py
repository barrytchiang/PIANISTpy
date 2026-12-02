"""Tests of the table built for the radii a read needs (`LosTable._for_radii`,
`stages.losvd_table` with ``r_read``): the rows chosen, and each built row
against the row of the whole table, bit for bit."""

import numpy as np
import pytest

from pianistpy import Anisotropy, Component, DoublePowerLaw, Settings, solve
from pianistpy.observables import LosTable, losvd
from pianistpy.observables._losvd_stages import rows_read


def test_the_rows_read_hold_the_radii_s_stretches_and_the_table_ends():
    """Assert the rows that `rows_read` keeps on a grid of rows with three
    R-breaks: every row of each stretch that holds a radius read, radii in a
    stretch's end gaps included, and the first and the last row always; every
    row for no radius."""
    rows = np.array([1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 11.0, 12.0, 21.0, 22.0])
    breaks = [4.0, 10.0, 20.0]

    def kept(radii):
        return list(rows[rows_read(rows, breaks, radii)])

    assert kept([5.5]) == [1.0, 5.0, 6.0, 7.0, 22.0]
    assert kept([4.5, 8.0]) == [1.0, 5.0, 6.0, 7.0, 22.0]
    assert kept([5.5, 11.5]) == [1.0, 5.0, 6.0, 7.0, 11.0, 12.0, 22.0]
    assert kept([0.5]) == [1.0, 2.0, 3.0, 22.0]
    assert kept([30.0]) == [1.0, 21.0, 22.0]
    assert kept([]) == list(rows)


def _rows_equal(a, b):
    """Return whether two `LosvdRow`s are equal bit for bit, apart from the
    wall-clock seconds in their records. The breaks and the records are
    compared by their text, in which a NaN equals a NaN."""

    def text(row):
        return repr(
            (
                row.layout,
                sorted(row.v_breaks.items()),
                row.v_escape,
                sorted((k, v) for k, v in row.record.items() if "second" not in k),
            )
        )

    return text(a) == text(b) and all(
        np.array_equal(getattr(a, f), getattr(b, f))
        for f in ("v_nodes", "v_weights", "panel_edges", "losvd")
    )


@pytest.fixture(scope="module")
def om_i():
    """Return the Osipkov-Merritt Hernquist model of :math:`r_a = 1` with the quick
    settings, a model of several stretches, and its whole LosTable."""
    model = solve(
        Component(DoublePowerLaw.hernquist(), Anisotropy(r_a=1.0)),
        settings=Settings(quick=True),
    )
    return model, LosTable(model)


@pytest.mark.slow
@pytest.mark.parametrize("radii", [[1.0], [0.1, 3.0], [1e-3]])
def test_a_table_for_radii_holds_the_whole_table_s_rows(om_i, radii):
    """Assert that the table built for the radii `radii` holds every row of
    the whole table in each stretch that holds a radius, and the whole
    table's first and last row, each row bit for bit; that it holds fewer
    rows than the whole table; that it records its stretches in
    ``certificate["r_built"]`` and the whole table records none; and that
    `losvd` on the model equals `losvd` on the whole table bit for bit."""
    model, whole = om_i
    part = LosTable._for_radii(model, np.array(radii))
    r_whole = np.array([row.r_2d for row in whole.table.rows])
    st_whole = np.searchsorted(whole.table.r_breaks, r_whole)
    r_part = np.array([row.r_2d for row in part.table.rows])
    assert np.array_equal(part.table.r_breaks, whole.table.r_breaks)
    mine = np.isin(st_whole, np.searchsorted(whole.table.r_breaks, radii))
    mine[[0, -1]] = True
    assert np.array_equal(r_part, r_whole[mine])
    assert all(
        _rows_equal(a, b)
        for a, b in zip(
            part.table.rows,
            [r for r, m in zip(whole.table.rows, mine, strict=True) if m],
            strict=True,
        )
    )
    assert len(r_part) < len(r_whole)
    assert "r_built" in part.table.certificate
    assert "r_built" not in whole.table.certificate
    v = np.linspace(-1.0, 1.0, 41)[:, None]
    assert np.array_equal(losvd(model, radii, v), losvd(whole, radii, v))
