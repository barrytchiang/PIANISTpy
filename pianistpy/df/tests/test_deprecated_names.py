"""Tests of the names ver. 1.0.0 used and ver. 1.0.1 renamed.

Each renamed name keeps a bridge for ver. 1.0.0 users: the class alias
``EnergyGrid`` resolves to `KGrid` with a `DeprecationWarning`, a
result file that names the rule ``"edge_law"`` reads back with the rule
``"boundary_form"``, and the losvd fields given under their former names
``n_energy_nodes`` and ``energy_layer_ratio`` are recorded as ``n_k_nodes``
and ``k_layer_ratio``.

Ver. 1.0.2 renamed the radius ``r_ape`` of a circular aperture to ``r_ap``.
The keyword ``r_ape`` and the attribute ``r_ape`` of `Aperture` stay through
ver. 1.0.x, each with a `DeprecationWarning`.
"""

import warnings

import pytest

import pianistpy.df.stages as stages
from pianistpy import Aperture, InputError
from pianistpy.df.results import _FORMER_RULES
from pianistpy.settings import FORMER_FIELDS, Settings


def test_energy_grid_is_a_deprecated_alias_of_kgrid():
    with pytest.warns(DeprecationWarning, match="EnergyGrid is KGrid since ver. 1.0.1"):
        alias = stages.EnergyGrid
    assert alias is stages.KGrid
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # The new name itself warns about nothing.
        assert stages.KGrid is not None
    with pytest.raises(AttributeError, match="has no attribute 'NoSuchName'"):
        stages.__getattr__("NoSuchName")


def test_the_former_rule_name_maps_to_the_boundary_form():
    assert _FORMER_RULES == {"edge_law": "boundary_form"}


def test_the_former_losvd_field_names_are_recorded_under_the_current_names():
    assert FORMER_FIELDS == {
        "losvd": {"n_energy_nodes": "n_k_nodes", "energy_layer_ratio": "k_layer_ratio"}
    }
    former = Settings(losvd={"n_energy_nodes": 6, "energy_layer_ratio": 0.3})
    current = Settings(losvd={"n_k_nodes": 6, "k_layer_ratio": 0.3})
    assert former == current
    assert dict(former.overrides["losvd"]) == {"n_k_nodes": 6, "k_layer_ratio": 0.3}
    # A settings record of ver. 1.0.0 reads through the same bridge.
    record = {"level": "default", "overrides": {"losvd": {"n_energy_nodes": 6}}}
    assert Settings.from_dict(record).losvd["n_k_nodes"] == 6


def test_r_ape_is_a_deprecated_name_of_r_ap():
    keyword = "keyword r_ape of Aperture is r_ap since ver. 1.0.2"
    with pytest.warns(DeprecationWarning, match=keyword):
        former = Aperture.circle(r_ape=1.5, r_off=3.0)
    with pytest.warns(DeprecationWarning, match=keyword):
        direct = Aperture(shape="circle", r_off=3.0, r_ape=1.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # The new name itself warns about nothing.
        current = Aperture.circle(r_ap=1.5, r_off=3.0)
        assert current.r_ap == 1.5
    assert former == current
    assert direct == current
    with pytest.warns(
        DeprecationWarning, match="attribute r_ape of Aperture is r_ap since ver. 1.0.2"
    ):
        assert current.r_ape == 1.5
    with pytest.warns(DeprecationWarning, match=keyword):
        with pytest.raises(InputError, match="both r_ap and its former name r_ape"):
            Aperture.circle(1.5, r_ape=1.5)
