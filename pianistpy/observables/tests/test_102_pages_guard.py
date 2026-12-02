r"""Tests of the guard of the host callbacks of the seven methods of
`Differentiable` at a trial theta, a theta other than the component's own.

An exception other than WorkerError and MemoryError raised while a method is
computed at a trial theta gives NaN for the value, a zero gradient and one
log line that names the exception's class, eagerly and under ``jax.jit``.
At the component's own theta the same exception reaches the caller, since
nothing is rebuilt there and the error is the caller's. WorkerError and
MemoryError reach the caller at every theta. A failure of the DF path's
rebuild at a trial theta gives NaN and a zero gradient.

The exception is raised by the method that every host callback of a method
reads first: `_Free.tables` for `sigma_r`, `sigma_t`, `sigma_los` and
`sigma_los_aperture`, and `_DfPath.entry` for `losvd`, `pdf_v` and
`aperture_losvd`."""

import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pianistpy import (
    Anisotropy,
    Aperture,
    Component,
    Differentiable,
    DoublePowerLaw,
    InputError,
    Settings,
    Truncation,
    compute_df,
    solve,
    truncate,
)
from pianistpy.exceptions import WorkerError
from pianistpy.observables import _differentiable

pytestmark = pytest.mark.slow

QUICK = Settings(quick=True)
RADII = np.array([0.3, 1.0, 2.5])
VELOCITIES = np.array([0.1, -0.35, 0.2])
APERTURE = Aperture.circle(r_ap=1.0)
AP_VELOCITIES = np.array([0.0, 0.15, -0.3])
FLAGGED = (InputError, ValueError, FloatingPointError, KeyError)
PROPAGATED = (WorkerError, MemoryError)
# Each method: its name, whether it reads the DF path, and the call.
PAGES = {
    "sigma_r": (False, lambda d, t: d.sigma_r(t, RADII)),
    "sigma_t": (False, lambda d, t: d.sigma_t(t, RADII)),
    "sigma_los": (False, lambda d, t: d.sigma_los(t, RADII)),
    "sigma_los_aperture": (False, lambda d, t: d.sigma_los_aperture(t, APERTURE)),
    "losvd": (True, lambda d, t: d.losvd(t, RADII, VELOCITIES)),
    "pdf_v": (True, lambda d, t: d.pdf_v(t, RADII, VELOCITIES)),
    "aperture_losvd": (True, lambda d, t: d.aperture_losvd(t, APERTURE, AP_VELOCITIES)),
}


@pytest.fixture(scope="module")
def com():
    r"""Return the Differentiable of a Cuddeford-Osipkov-Merritt Type I child
    (:math:`\beta_{\rm c} = -0.2`, :math:`R_{\rm a} = 5`) of the Hernquist
    model truncated at ``k_t = 0.05``, under the quick settings."""
    parent = solve(Component(DoublePowerLaw.hernquist()), Truncation(k_t=0.05), QUICK)
    component = Component(
        profile=parent.profile, anisotropy=Anisotropy(beta_c=-0.2, r_a=5.0)
    )
    return Differentiable(truncate(compute_df(component, QUICK)))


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


def _trial(d):
    return jnp.asarray(d.theta) + jnp.array([0.05, 0.5])


def _inject(monkeypatch, d, page, error, own_too=False):
    """Make the method that the host callbacks of `page` read first raise
    `error` at a trial theta, and at the component's own theta when
    `own_too`."""
    df_path = PAGES[page][0]
    target = d._df if df_path else d._free
    name = "entry" if df_path else "tables"
    inner = getattr(target, name)
    own = d._free._own

    def raising(theta):
        placed = d._free.placed(np.asarray(theta))
        if own_too or placed.tobytes() != own:
            raise error
        return inner(theta)

    monkeypatch.setattr(target, name, raising)


def _value_and_gradient(d, page, theta, jit):
    call = PAGES[page][1]

    def value(t):
        return call(d, t)

    def total(t):
        return jnp.sum(value(t))

    if jit:
        value, total = jax.jit(value), jax.jit(total)
    return np.asarray(value(theta)), np.asarray(jax.grad(total)(theta))


@pytest.mark.parametrize("page", list(PAGES))
@pytest.mark.parametrize("error_class", FLAGGED)
def test_an_exception_at_a_trial_theta_gives_nan_and_a_zero_gradient(
    monkeypatch, com, records, page, error_class
):
    _inject(monkeypatch, com, page, error_class("injected"))
    value, gradient = _value_and_gradient(com, page, _trial(com), jit=False)
    assert np.all(np.isnan(value)), value
    np.testing.assert_array_equal(gradient, 0.0)
    named = [m for m in records if f"raised {error_class.__name__}:" in m]
    assert named, records


@pytest.mark.parametrize("page", list(PAGES))
def test_the_fallback_holds_under_jit(monkeypatch, com, page):
    _inject(monkeypatch, com, page, ValueError("injected"))
    value, gradient = _value_and_gradient(com, page, _trial(com), jit=True)
    assert np.all(np.isnan(value)), value
    np.testing.assert_array_equal(gradient, 0.0)


@pytest.mark.parametrize("page", list(PAGES))
def test_an_exception_at_the_own_theta_reaches_the_caller(monkeypatch, com, page):
    _inject(monkeypatch, com, page, ValueError("injected at the own theta"), True)
    theta = jnp.asarray(com.theta)
    if page in ("sigma_r", "sigma_t", "sigma_los"):
        # A traced radius skips the check of the radii before the computation,
        # which reads the tables at the own theta, so the exception is raised
        # inside the host callback.
        method = getattr(com, page)
        with pytest.raises(Exception, match="injected at the own theta"):
            jax.jit(method)(theta, jnp.asarray(RADII))
        return
    with pytest.raises(Exception, match="injected at the own theta"):
        _value_and_gradient(com, page, theta, jit=False)


@pytest.mark.parametrize("page", list(PAGES))
@pytest.mark.parametrize("error_class", PROPAGATED)
def test_a_worker_or_memory_error_reaches_the_caller(
    monkeypatch, com, page, error_class
):
    _inject(monkeypatch, com, page, error_class("injected"))
    with pytest.raises(Exception, match=error_class.__name__):
        _value_and_gradient(com, page, _trial(com), jit=False)


@pytest.mark.parametrize("i, page", enumerate(["losvd", "pdf_v", "aperture_losvd"]))
def test_a_failed_rebuild_of_the_df_path_gives_nan(monkeypatch, com, records, i, page):
    def failing(*args, **kwargs):
        raise ZeroDivisionError("injected")

    monkeypatch.setattr(_differentiable, "compute_df", failing)
    # A theta of its own for each method, since the DF path keeps the result
    # of a failed rebuild and logs the failure once.
    theta = _trial(com) + jnp.array([0.01 * (i + 1), 0.0])
    value, gradient = _value_and_gradient(com, page, theta, jit=False)
    assert np.all(np.isnan(value)), value
    np.testing.assert_array_equal(gradient, 0.0)
    assert any("raised ZeroDivisionError:" in m for m in records), records
