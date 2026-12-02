"""Tests of a length or a velocity given as an Astropy quantity: refused by
name in the internal and the model systems, and the value of the float in
parsecs or km/s in the physical system."""

import astropy.units as u
import numpy as np
import pytest

from pianistpy import (
    Anisotropy,
    Aperture,
    Component,
    DoublePowerLaw,
    InputError,
    Settings,
    Truncation,
)
from pianistpy.df import compute_df, truncate
from pianistpy.observables import (
    LosTable,
    aperture_losvd,
    core,
    losvd,
    pdf_v,
    sigma_los,
)


@pytest.fixture(scope="module")
def models():
    """Return the truncated Hernquist model in the three unit systems."""
    df = compute_df(
        Component(DoublePowerLaw.hernquist(), Anisotropy(), name="hern"),
        Settings(quick=True),
    )
    model = truncate(df, Truncation(k_t=0.05))
    return {
        "internal": model,
        "model": model.to("model", concentration=10.0),
        "physical": model.to(
            "physical", concentration=10.0, mass_0=1e10 * u.Msun, r_0=1000.0 * u.pc
        ),
    }


@pytest.mark.parametrize("system", ["internal", "model"])
def test_a_quantity_is_refused_by_name_outside_the_physical_system(models, system):
    """Assert that a length and a velocity given as quantities raise InputError
    that names the argument, the unit and the system, and that the same call
    with plain floats answers."""
    model = models[system]
    r, v = np.array([[0.5]]), np.array([[0.1]])
    length = f"^The argument r is a quantity in pc. The model's {system} system"
    velocity = f"^The argument v is a quantity in km / s. The model's {system} system"
    with pytest.raises(
        InputError, match=f"^The argument r_2d is a quantity in kpc.*{system}"
    ):
        sigma_los(model, 0.5 * u.kpc)
    with pytest.raises(InputError, match=length):
        pdf_v(model, r * u.pc, v)
    with pytest.raises(InputError, match=velocity):
        pdf_v(model, r, v * u.km / u.s)
    assert np.all(np.asarray(sigma_los(model, 0.5)) > 0.0)
    assert np.all(np.asarray(pdf_v(model, r, v)) > 0.0)


@pytest.mark.parametrize("system", ["internal", "model"])
@pytest.mark.parametrize(
    "call",
    [
        lambda model, v: losvd(model, 0.5, v),
        lambda model, v: aperture_losvd(model, Aperture.circle(1.0), v),
    ],
    ids=["losvd", "aperture_losvd"],
)
def test_a_velocity_quantity_is_refused_before_a_table_is_built(
    models, monkeypatch, system, call
):
    """Assert that a velocity quantity on a Model raises InputError by name
    without reaching the build of the table, and that the same call with a
    plain float does reach the build."""

    class TableReached(Exception):
        """The call reached the build of the model's table."""

    def reached(*args, **kwargs):
        raise TableReached

    monkeypatch.setattr(core, "_table_of", reached)
    model = models[system]
    with pytest.raises(
        InputError, match=f"^The argument v is a quantity in km / s.*{system}"
    ):
        call(model, np.array([0.1]) * u.km / u.s)
    with pytest.raises(TableReached):
        call(model, np.array([0.1]))


APERTURE_FIRST = "^The aperture's r_ap is a quantity in pc"
VELOCITY = "^The argument v is a quantity in km / s"


@pytest.mark.parametrize("system", ["internal", "model"])
def test_aperture_losvd_on_a_model_refuses_the_aperture_before_the_velocity(
    models, monkeypatch, system
):
    """Assert that aperture_losvd on a Model given a quantity aperture and a
    velocity quantity raises the aperture's InputError, that given only the
    velocity quantity it raises the velocity's InputError, and that neither
    call reaches the build of the table."""

    class TableReached(Exception):
        """The call reached the build of the model's table."""

    def reached(*args, **kwargs):
        raise TableReached

    monkeypatch.setattr(core, "_table_of", reached)
    model = models[system]
    v = np.array([0.1]) * u.km / u.s
    with pytest.raises(InputError, match=APERTURE_FIRST):
        aperture_losvd(model, Aperture.circle(1.0 * u.pc), v)
    with pytest.raises(InputError, match=VELOCITY):
        aperture_losvd(model, Aperture.circle(1.0), v)


def test_aperture_losvd_on_a_lostable_refuses_in_the_same_order(models):
    """Assert that the same two calls on a LosTable raise the same two
    InputErrors in the same order: the aperture's where both are quantities,
    the velocity's where only the velocity is."""
    table = LosTable(models["internal"])
    v = np.array([0.1]) * u.km / u.s
    with pytest.raises(InputError, match=APERTURE_FIRST):
        aperture_losvd(table, Aperture.circle(1.0 * u.pc), v)
    with pytest.raises(InputError, match=VELOCITY):
        aperture_losvd(table, Aperture.circle(1.0), v)


def test_a_quantity_is_the_float_in_the_physical_system(models):
    """Assert that in the physical system a length and a velocity given as
    quantities return, bit for bit, the value of the floats in parsecs and
    km/s."""
    model = models["physical"]
    r, v = np.array([[500.0]]), np.array([[10.0]])
    assert sigma_los(model, 0.5 * u.kpc).value == sigma_los(model, 500.0).value
    np.testing.assert_array_equal(
        pdf_v(model, (r * u.pc).to(u.kpc), v * u.km / u.s).value,
        pdf_v(model, r, v).value,
    )
