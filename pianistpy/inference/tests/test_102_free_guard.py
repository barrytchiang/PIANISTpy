r"""Tests of the guard of the likelihood's callbacks at a trial anisotropy
theta of a free component (`_Free.tables`, `_Free.forward`,
`_Free.tangents`): every exception but WorkerError and MemoryError makes the
model at theta invalid, with the validity flag 0.0, zero tangent
coefficients and one log line that names the exception's class; WorkerError
and MemoryError propagate. A tangent spline with more intervals than
`bucket` and a tangent row that is not finite also make the model invalid.
At an invalid model the likelihood is minus infinity with a zero gradient,
eagerly and under ``jax.jit``."""

import logging
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from pianistpy import (
    Anisotropy,
    Component,
    DoublePowerLaw,
    Settings,
    Truncation,
    superpose,
)
from pianistpy.df import compute_df, truncate
from pianistpy.exceptions import InputError, WorkerError
from pianistpy.inference import Data, likelihood
from pianistpy.observables import _differentiable

pytestmark = pytest.mark.slow

SETTINGS = Settings(
    observables={"n_radii": 400, "n_jeans_nodes": 200, "n_projection_nodes": 200}
)
MASS_0, R_0, CONCENTRATION = 1e9, 500.0, 10.0
THETA = (-0.2, 1.5)
TRIAL = np.array([THETA[0] + 0.03, THETA[1] * 1.1])
FLAGGED = (InputError, ValueError, FloatingPointError, RuntimeError)
PROPAGATED = (WorkerError, MemoryError)
STAGES = ("tables", "forward", "tangents")


def _physical(model):
    return model.to("physical", concentration=CONCENTRATION, mass_0=MASS_0, r_0=R_0)


@pytest.fixture(scope="module")
def function():
    """Return the likelihood of an isotropic and a Cuddeford-Osipkov-Merritt
    component on the truncated Hernquist profile, superposed, with the COM
    component free, for one dispersion datum."""
    parent = truncate(
        compute_df(Component(DoublePowerLaw.hernquist(), Anisotropy())),
        Truncation(k_t=0.05),
    )
    models = [
        _physical(truncate(compute_df(Component(profile=parent.profile, anisotropy=a))))
        for a in (Anisotropy(), Anisotropy(beta_c=THETA[0], r_a=THETA[1]))
    ]
    model = superpose({models[0]: 0.4, models[1]: 0.6})
    radii = R_0 * np.geomspace(0.05, 0.5, 6)
    data = [
        Data(
            "sigma_los",
            np.full(6, 20.0),
            r_2d=radii,
            errors=np.full(6, 0.4),
            unit_system="physical",
        )
    ]
    return likelihood(model, data, SETTINGS, free=(1,))


@pytest.fixture
def records():
    """Collect the records of the package's logger, which does not
    propagate to the root logger."""
    collected = []

    class Keep(logging.Handler):
        def emit(self, record):
            collected.append(record.getMessage())

    handler = Keep(level=logging.DEBUG)
    logger = logging.getLogger("pianistpy")
    logger.addHandler(handler)
    yield collected
    logger.removeHandler(handler)


@pytest.fixture
def free(function):
    """Return the free member, with the tables at TRIAL dropped before and
    after the test."""
    member = function.members[0]
    key = member.placed(TRIAL).tobytes()
    member._kept.pop(key, None)
    member._tangents.pop(key, None)
    yield member
    member._kept.pop(key, None)
    member._tangents.pop(key, None)


def _raiser(error):
    def raise_(*args, **kwargs):
        raise error

    return raise_


def _inject(monkeypatch, free, stage, error):
    """Make `stage` raise `error` at TRIAL. At the stage "tables", the DF
    inversion of the rebuild raises. Past the stage "tables", the tables at
    TRIAL are the component's own, so no model is rebuilt."""
    if stage == "tables":
        monkeypatch.setattr(_differentiable, "compute_df", _raiser(error))
        return
    own = free._kept[free._own]
    monkeypatch.setattr(free, "tables", lambda theta: own)
    if stage == "forward":
        monkeypatch.setattr(free, "_reading", _raiser(error))
    else:
        monkeypatch.setattr(_differentiable, "dispersion_table_reader", _raiser(error))


def _assert_own_with_flag_zero(free, reading):
    own = free._own_reading()
    np.testing.assert_array_equal(reading[0], own[0])
    np.testing.assert_array_equal(reading[1], own[1])
    assert reading[2] == 0.0


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("error_class", FLAGGED)
def test_an_exception_at_a_trial_theta_flags_the_model(
    monkeypatch, free, records, stage, error_class
):
    error = error_class("injected at the stage " + stage)
    _inject(monkeypatch, free, stage, error)
    # A failed read in forward leaves the tangent rows of the tables at TRIAL
    # to tangents; the backward pass masks them with the flag 0.0.
    if stage != "tangents":
        _assert_own_with_flag_zero(free, free.forward(TRIAL))
    if stage != "forward":
        np.testing.assert_array_equal(free.tangents(TRIAL), 0.0)
    lines = [m for m in records if "gives an invalid model" in m]
    assert lines, records
    assert all(f"raised {error_class.__name__}: injected" in m for m in lines), lines


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("error_class", PROPAGATED)
def test_a_worker_or_memory_error_propagates(monkeypatch, free, stage, error_class):
    _inject(monkeypatch, free, stage, error_class("injected"))
    call = free.tangents if stage == "tangents" else free.forward
    with pytest.raises(error_class):
        call(TRIAL)


def _fake_projected(free, n_rows, bad=None):
    """Return a projected table with `n_rows` rows and finite tangent rows,
    except a NaN in row 1 of the tangent rows in `bad`."""
    r_2d = np.geomspace(1e-3, 1.0, n_rows)
    rows = np.vstack([np.linspace(1.0, 2.0, n_rows)] * 2)
    tangents = {name: rows.copy() for name in ("beta_c", "r_a")}
    if bad is not None:
        tangents[bad][1, 3] = np.nan
    return SimpleNamespace(r_2d=r_2d, sigma_los=np.sqrt(rows), tangents=tangents)


def test_a_tangent_spline_wider_than_the_bucket_flags_the_model(monkeypatch, free):
    projected = _fake_projected(free, free.bucket + 11)
    monkeypatch.setattr(free, "tables", lambda theta: (None, projected))
    _assert_own_with_flag_zero(free, free.forward(TRIAL))
    np.testing.assert_array_equal(free.tangents(TRIAL), 0.0)


@pytest.mark.parametrize("bad", ("beta_c", "r_a"))
def test_a_tangent_row_not_finite_flags_the_model(monkeypatch, free, records, bad):
    projected = _fake_projected(free, 50, bad=bad)
    monkeypatch.setattr(free, "tables", lambda theta: (None, projected))
    _assert_own_with_flag_zero(free, free.forward(TRIAL))
    np.testing.assert_array_equal(free.tangents(TRIAL), 0.0)
    assert any(f"tangent rows in {bad}" in m for m in records), records


@pytest.mark.parametrize("jit", (False, True))
@pytest.mark.parametrize("error_class", FLAGGED)
def test_the_likelihood_at_a_flagged_theta(
    monkeypatch, function, free, jit, error_class
):
    _inject(monkeypatch, free, "tables", error_class("injected"))

    def value(theta):
        return function(theta=theta)

    call = jax.jit(value) if jit else value
    grad = jax.jit(jax.grad(value)) if jit else jax.grad(value)
    theta = TRIAL[None, :]
    assert float(call(theta)) == -np.inf
    gradient = np.asarray(grad(theta))
    np.testing.assert_array_equal(gradient, 0.0)
