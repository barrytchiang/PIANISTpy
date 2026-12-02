"""Tests of a LosTable built with ``losvd=False``:
the five dispersion functions return, bit for bit, what they return given
the model, with the projection built once; the aperture dispersion given a
table, built with or without its velocity distributions, is the model's; and
the calls that read velocity distributions refuse the table."""

import dataclasses

import numpy as np
import pytest

from pianistpy import (
    Anisotropy,
    Component,
    DoublePowerLaw,
    InputError,
    Settings,
    Truncation,
    solve,
    superpose,
)
from pianistpy.df import compute_df, truncate
from pianistpy.observables import (
    Aperture,
    LosTable,
    ProjectedSampler,
    aperture_losvd,
    losvd,
    pdf_v,
    sigma_los,
    sigma_los_aperture,
    sigma_r,
    sigma_t,
)
from pianistpy.superposition.tests.test_core import _member

R = np.geomspace(0.05, 0.5, 6)
APERTURES = (Aperture.circle(0.3), Aperture.circle(0.2, r_off=0.8))
V = np.array([0.1, 0.3, 0.5])
# pdf_v's radii: inside r_a of OM I and where both models' distributions meet
# the tolerance at the quick settings.
R_PDF = np.array([0.3, 0.5])


def _om_i():
    """Return the Osipkov-Merritt Hernquist model of :math:`r_a = 1` with the quick
    settings."""
    return solve(
        Component(DoublePowerLaw.hernquist(), Anisotropy(r_a=1.0)),
        settings=Settings(quick=True),
    )


def _superposed():
    r"""Return the superposition, with the weights 0.3 and 0.7, of a Method II
    model with :math:`\beta_{\rm c} = 0` on the isotropic Hernquist profile
    truncated at :math:`k_{\rm t} = 0.05` and of the same model with its DF
    table thinned, both with the quick settings. Its LosTable is accepted and
    its `pdf_v` answers at `R_PDF`."""
    df = compute_df(Component(DoublePowerLaw.hernquist(), Anisotropy(), name="hern"))
    parent = dataclasses.replace(
        _member(truncate(df, Truncation(k_t=0.05)), 0.0),
        settings=Settings(quick=True),
    )
    table = parent.table
    n = table.k.shape[1]
    keep = np.unique(np.r_[np.arange(0, n, 2), n - 1])
    thinned = dataclasses.replace(
        parent,
        table=dataclasses.replace(
            table,
            k=table.k[:, keep],
            log_df=table.log_df[:, keep],
            log_df_slope=table.log_df_slope[:, keep],
            i_last=(keep.size - 1,),
        ),
    )
    return superpose({parent: 0.3, thinned: 0.7})


def _reads(source):
    """Return the values of the five dispersion functions on `source`, as
    plain arrays."""
    values = [
        sigma_r(source, R),
        sigma_t(source, R),
        sigma_los(source, R),
        *[sigma_los_aperture(source, a) for a in APERTURES],
        pdf_v(source, R_PDF[:, None], V[None, :]),
    ]
    return [np.asarray(getattr(v, "value", v)) for v in values]


@pytest.mark.slow
@pytest.mark.parametrize("build", [_om_i, _superposed], ids=["om_i", "superposed"])
def test_a_table_without_rows_returns_the_models_values_bit_for_bit(build):
    """Assert that the five dispersion functions given a LosTable built
    with ``losvd=False`` return the values that they return given the model, bit for
    bit, in the internal and the physical systems, for a model of one
    component and for a superposition; and that the table holds no rows and
    a report with no check of its own at the model's tier."""
    model = build()
    table = LosTable(model, losvd=False)
    assert len(table.parts) == len(model.components)
    assert all(p.table is None and p.kept is None for p in table.parts)
    assert dict(table.validation.checks) == {}
    assert table.validation.level == model.validation.level
    for a, b in zip(_reads(table), _reads(model), strict=True):
        assert np.array_equal(a, b)
    scales = {"concentration": 10.0, "mass_0": 1e9, "r_0": 500.0}
    a = sigma_los(table.to("physical", **scales), R * 500.0)
    b = sigma_los(model.to("physical", **scales), R * 500.0)
    assert a.unit == b.unit
    assert np.array_equal(a.value, b.value)
    table.close()


def test_a_table_without_rows_projects_once(monkeypatch):
    """Assert that a LosTable built with ``losvd=False`` runs `projected_dispersion`
    once at its construction and never at later calls, where each call on
    the model runs it once."""
    from pianistpy.observables import core

    model = _om_i()
    built = []
    real = core.projected_dispersion

    def counted(*args, **kwargs):
        built.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(core, "projected_dispersion", counted)
    table = LosTable(model, losvd=False)
    assert len(built) == 1
    for _ in range(3):
        sigma_los(table, R)
        sigma_los_aperture(table, APERTURES[0])
    assert len(built) == 1
    sigma_los(model, R)
    assert len(built) == 2


@pytest.mark.slow
@pytest.mark.parametrize("build", [_om_i, _superposed], ids=["om_i", "superposed"])
@pytest.mark.parametrize("built", [True, False], ids=["losvd", "no_losvd"])
def test_a_tables_aperture_dispersion_is_the_models(build, built):
    """Assert that `sigma_los_aperture` given a LosTable, built with or
    without its velocity distributions, returns the value of the call given
    the model, bit for bit, for a centered circle, an offset circle and a
    rectangle, in the internal and the physical systems, for a model of one
    component and for a superposition."""
    model = build()
    table = LosTable(model, losvd=built)
    apertures = (
        Aperture.circle(0.3),
        Aperture.circle(0.2, r_off=0.8),
        Aperture.rectangle(0.4, 0.1, r_off=0.4, angle=0.4),
    )
    for aperture in apertures:
        assert sigma_los_aperture(table, aperture) == sigma_los_aperture(
            model, aperture
        )
    scales = {"concentration": 10.0, "mass_0": 1e9, "r_0": 500.0}
    in_parsecs = Aperture.circle(100.0, r_off=400.0)
    a = sigma_los_aperture(table.to("physical", **scales), in_parsecs)
    b = sigma_los_aperture(model.to("physical", **scales), in_parsecs)
    assert a.unit == b.unit
    assert a.value == b.value
    table.close()


def test_the_calls_that_read_rows_refuse_a_table_without_rows():
    """Assert that `losvd`, `aperture_losvd` and `ProjectedSampler` refuse
    a LosTable built with ``losvd=False`` with InputError that names the call and
    the state of the table. The refusals of this version are tested here
    only."""
    table = LosTable(_om_i(), losvd=False)
    calls = {
        "losvd": lambda: losvd(table, 0.5, 0.1),
        "aperture_losvd": lambda: aperture_losvd(table, APERTURES[0], 0.1),
        "ProjectedSampler": lambda: ProjectedSampler(table, (0.1, 1.0)),
    }
    for name, call in calls.items():
        with pytest.raises(
            InputError, match=f"^{name} reads the line-of-sight"
        ) as caught:
            call()
        assert "this LosTable was built with losvd=False" in str(caught.value)
