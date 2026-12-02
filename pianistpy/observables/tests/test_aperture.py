"""Tests of `Aperture`: the attributes that `Aperture.circle` and
`Aperture.rectangle` set, the default offset, the round trip through a
dictionary, and the InputError that an invalid aperture raises."""

import astropy.units as u
import pytest

from pianistpy import Aperture, InputError
from pianistpy.observables.aperture import plain_lengths


def test_circle_holds_its_radius_and_offset():
    """Assert that `Aperture.circle(1.0, r_off=10.0)` has the shape "circle",
    the radius r_ap = 1, the offset r_off = 10, and no side_x or side_y."""
    aperture = Aperture.circle(1.0, r_off=10.0)
    assert (aperture.shape, aperture.r_ap, aperture.r_off) == ("circle", 1.0, 10.0)
    assert aperture.side_x is None and aperture.side_y is None


def test_rectangle_holds_its_sides_offset_and_angle():
    """Assert that `Aperture.rectangle(2.0, 0.5, r_off=10.0, angle=0.3)` has
    the shape "rectangle", the sides side_x = 2 and side_y = 0.5, the offset
    r_off = 10, the angle 0.3 and no r_ap."""
    aperture = Aperture.rectangle(2.0, 0.5, r_off=10.0, angle=0.3)
    assert aperture.shape == "rectangle"
    assert (aperture.side_x, aperture.side_y) == (2.0, 0.5)
    assert (aperture.r_off, aperture.angle) == (10.0, 0.3)
    assert aperture.r_ap is None


def test_default_offset_is_the_center():
    """Assert that a circle and a rectangle built without r_off have the
    offset r_off = 0, at the center of the model."""
    assert Aperture.circle(1.0).r_off == 0.0
    assert Aperture.rectangle(1.0, 1.0).r_off == 0.0


@pytest.mark.parametrize(
    "aperture",
    [Aperture.circle(1.0, r_off=3.0), Aperture.rectangle(2.0, 0.5, 1.0, 0.3)],
)
def test_dictionary_round_trip(aperture):
    """Assert that `Aperture.from_dict` of `Aperture.to_dict` returns an
    aperture equal to the original aperture, for an offset circle and for an
    offset, rotated rectangle."""
    assert Aperture.from_dict(aperture.to_dict()) == aperture


@pytest.mark.parametrize(
    "aperture",
    [
        Aperture.circle(1.0 * u.pc, r_off=10.0 * u.pc),
        Aperture.rectangle(2.0 * u.kpc, 500.0 * u.pc, r_off=0.001 * u.Mpc, angle=0.3),
        Aperture.circle(1.0 * u.pc),
    ],
)
def test_dictionary_round_trip_of_quantities(aperture):
    """Assert that `Aperture.from_dict` of `Aperture.to_dict` returns an
    aperture equal to the original for lengths given as quantities, the
    offset included, and for a quantity radius beside the plain-float
    offset 0: `to_dict` returns a quantity as the quantity, and `from_dict`
    keeps it."""
    rebuilt = Aperture.from_dict(aperture.to_dict())
    assert rebuilt == aperture
    assert type(rebuilt.r_off) is type(aperture.r_off)


@pytest.mark.parametrize(
    "build",
    [
        lambda: Aperture.circle(0.0),
        lambda: Aperture.circle(-1.0),
        lambda: Aperture.circle(1.0, r_off=-1.0),
        lambda: Aperture.rectangle(0.0, 1.0),
        lambda: Aperture.rectangle(1.0, -1.0),
        lambda: Aperture(shape="ellipse", r_ap=1.0),
        lambda: Aperture(shape="circle", r_ap=1.0, side_x=1.0),
        lambda: Aperture(shape="circle", r_ap=1.0, angle=0.1),
        lambda: Aperture(shape="rectangle", side_x=1.0),
        lambda: Aperture(shape="rectangle", side_x=1.0, side_y=1.0, r_ap=1.0),
    ],
)
def test_illegal_apertures_are_refused(build):
    """Assert that building each of ten invalid apertures raises InputError.

    The ten invalid apertures are: a circle of radius 0; a circle of radius
    -1; a circle of offset -1; a rectangle of side_x = 0; a rectangle of
    side_y = -1; the unknown shape "ellipse"; a circle given side_x; a circle
    given a nonzero angle; a rectangle given no side_y; and a rectangle given
    r_ap.
    """
    with pytest.raises(InputError):
        build()


@pytest.mark.parametrize(
    "build, name",
    [
        (Aperture.circle, "r_ap"),
        (lambda q: Aperture.circle(q, r_off=q), "r_off"),
        (lambda q: Aperture.rectangle(q, q), "side_x"),
        (lambda q: Aperture.rectangle(q, q), "side_y"),
    ],
)
def test_a_quantity_length_is_kept_as_given(build, name):
    """Assert that each of the four lengths of an aperture, given as an
    Astropy quantity of 2 kpc, is held by the aperture as that quantity."""
    held = getattr(build(2.0 * u.kpc), name)
    assert held.unit == u.kpc and held.value == 2.0


def test_a_quantity_that_is_no_length_is_refused():
    """Assert that a radius of 2 km/s raises InputError, and that the
    message names the length r_ap and the unit."""
    with pytest.raises(InputError, match="r_ap must be a length.*km / s"):
        Aperture.circle(2.0 * u.km / u.s)


def test_one_aperture_does_not_mix_floats_and_quantities():
    """Assert that a circle with a quantity radius and a float offset of 1,
    and a rectangle with one quantity side and one float side, raise
    InputError, and that a circle with a quantity radius and the default
    offset of zero is built."""
    with pytest.raises(InputError, match="r_ap is a quantity and r_off is a plain"):
        Aperture.circle(2.0 * u.kpc, r_off=1.0)
    with pytest.raises(InputError, match="side_x is a quantity and side_y is a plain"):
        Aperture.rectangle(2.0 * u.kpc, 1.0)
    assert Aperture.circle(2.0 * u.kpc).r_off == 0.0


def test_arc_and_breaks_need_plain_floats():
    """Assert that `Aperture.arc` and `Aperture.breaks` of a circle with a
    quantity radius raise InputError that names the method, the length and
    the unit."""
    aperture = Aperture.circle(2.0 * u.kpc)
    with pytest.raises(InputError, match="Aperture.arc needs.*r_ap.*kpc"):
        aperture.arc(1.0)
    with pytest.raises(InputError, match="Aperture.breaks needs.*r_ap.*kpc"):
        aperture.breaks()


def test_the_physical_system_converts_quantities_to_parsecs():
    """Assert that `plain_lengths` in the physical system returns, for a
    rectangle of sides 2 kpc and 500 pc at an offset of 0.001 Mpc, the
    rectangle of the floats 2000, 500 and 1000, that the aperture built
    from quantities does not equal the aperture built from the floats, and
    that an aperture of floats is returned as the same object."""
    floats = Aperture.rectangle(2000.0, 500.0, r_off=1000.0, angle=0.3)
    quantities = Aperture.rectangle(
        2.0 * u.kpc, 500.0 * u.pc, r_off=0.001 * u.Mpc, angle=0.3
    )
    assert quantities != floats
    assert plain_lengths(quantities, "physical", "A model") == floats
    assert plain_lengths(floats, "physical", "A model") is floats


@pytest.mark.parametrize("system", ["internal", "model"])
def test_the_other_systems_refuse_a_quantity_by_name(system):
    """Assert that `plain_lengths` in the internal and the model systems
    raises InputError for a circle of radius 2 kpc, with a message that
    names the length, the unit and the reader, and returns an aperture of
    floats as the same object."""
    reader = f"A model in the {system} system"
    with pytest.raises(InputError) as caught:
        plain_lengths(Aperture.circle(2.0 * u.kpc), system, reader)
    message = str(caught.value)
    assert "The aperture's r_ap is a quantity in kpc" in message
    assert reader in message
    floats = Aperture.circle(2.0)
    assert plain_lengths(floats, system, reader) is floats


def test_the_dictionary_keeps_the_stored_key_of_the_radius():
    """Assert that `Aperture.to_dict` writes the radius of a circle under
    the key ``r_ape``, the name result files have stored since ver. 1.0.0,
    and that a dictionary written by ver. 1.0.1 reads back as the circle."""
    record = Aperture.circle(1.5, r_off=3.0).to_dict()
    assert record["r_ape"] == 1.5
    assert "r_ap" not in record
    former = {"shape": "circle", "r_off": 3.0, "r_ape": 1.5, "side_x": None}
    assert Aperture.from_dict(former) == Aperture.circle(1.5, r_off=3.0)
