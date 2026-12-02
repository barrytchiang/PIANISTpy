r"""Tests of the comparison in `_table_vjp._derived_params` of the DF
lookup's parameters formed again under JAX with the parameters of
`prepare_lookup`: a NaN or an infinity on one side only raises ResultError,
on the side of the host and on the side of the formed vector; a NaN on both
sides and the same infinity on both sides agree.

The entry `TAIL_EXPONENT` is set by the formed vector from the form's field
``tail_exponent`` alone, and no other entry reads it. The entry `K_0` is
copied from the host into the formed vector, so a value put there is on both
sides."""

import math

import pytest

from pianistpy import (
    Anisotropy,
    Component,
    DoublePowerLaw,
    ResultError,
    Settings,
    Truncation,
    compute_df,
    solve,
    truncate,
)
from pianistpy.df import lookup as lk
from pianistpy.df.lookup import prepare_lookup
from pianistpy.observables import _table_vjp as tv

QUICK = Settings(quick=True)
ONE_SIDED = (math.nan, math.inf, -math.inf)


@pytest.fixture(scope="module")
def lookup():
    """The prepared lookup, its kinds and the form of the
    Cuddeford-Osipkov-Merritt Type I Method II model of the truncated
    Hernquist profile, under the quick settings."""
    parent = solve(Component(DoublePowerLaw.hernquist()), Truncation(k_t=0.05), QUICK)
    component = Component(
        profile=parent.profile, anisotropy=Anisotropy(beta_c=0.25, r_a=5.0)
    )
    model = truncate(compute_df(component, QUICK))
    arrays, kinds = prepare_lookup(model.table, model.form, 0)
    return arrays, kinds, model.form


def _with_host(arrays, index, value):
    params = arrays.params.copy()
    params[index] = value
    return arrays._replace(params=params)


def test_the_unchanged_parameters_agree(lookup):
    arrays, kinds, form = lookup
    tv._derived_params(arrays, kinds, form, 0)


@pytest.mark.parametrize("value", ONE_SIDED)
def test_a_value_on_the_host_side_only_raises(lookup, value):
    arrays, kinds, form = lookup
    host = _with_host(arrays, lk.TAIL_EXPONENT, value)
    with pytest.raises(ResultError, match=rf"indices \[{lk.TAIL_EXPONENT}\]"):
        tv._derived_params(host, kinds, form, 0)


@pytest.mark.parametrize("value", ONE_SIDED)
def test_a_value_on_the_formed_side_only_raises(lookup, monkeypatch, value):
    arrays, kinds, form = lookup
    numbers = tv._form_numbers

    def moved(form, component):
        out = numbers(form, component)
        out["tail_exponent"] = value
        return out

    monkeypatch.setattr(tv, "_form_numbers", moved)
    with pytest.raises(ResultError, match=rf"indices \[{lk.TAIL_EXPONENT}\]"):
        tv._derived_params(arrays, kinds, form, 0)


@pytest.mark.parametrize("value", ONE_SIDED)
def test_the_same_value_on_both_sides_agrees(lookup, value):
    arrays, kinds, form = lookup
    tv._derived_params(_with_host(arrays, lk.K_0, value), kinds, form, 0)


def test_a_nan_and_an_infinity_differ(lookup, monkeypatch):
    arrays, kinds, form = lookup
    host = _with_host(arrays, lk.TAIL_EXPONENT, math.inf)
    numbers = tv._form_numbers

    def moved(form, component):
        out = numbers(form, component)
        out["tail_exponent"] = math.nan
        return out

    monkeypatch.setattr(tv, "_form_numbers", moved)
    with pytest.raises(ResultError, match=rf"indices \[{lk.TAIL_EXPONENT}\]"):
        tv._derived_params(host, kinds, form, 0)
