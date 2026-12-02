"""Tests of the error handling of the truncation-value search.

The search for the truncation value that meets a target radius or mass
(`pianistpy.df.target.solve_target`) treats the package's own exceptions from
a trial truncation as an inadmissible truncation value. Any other exception from a trial
truncation is raised to the caller.
"""

import math

import pytest

from pianistpy import Anisotropy, Component, DoublePowerLaw
from pianistpy.df import compute_df, target


def test_an_error_that_is_not_the_solves_is_raised(monkeypatch):
    # A TypeError is not a package exception, so solve_target must raise the
    # TypeError instead of treating the trial value as inadmissible.
    df = compute_df(Component(DoublePowerLaw.hernquist(), Anisotropy()))

    def broken(df, z):
        raise TypeError("a fault, not an inadmissible K_t")

    monkeypatch.setattr(target, "truncation_chain", broken)
    with pytest.raises(TypeError, match="a fault"):
        target.solve_target(df, "radius", 10.0)


# A Type II model: an NFW profile with Osipkov-Merritt Type II anisotropy of
# anisotropy radius R_a = 3. Its DF is defined above P(R_a) = ln(4)/3, and the
# DF's rows below P(R_a) belong to the continuation.
R_A = 3.0


@pytest.fixture(scope="module")
def type_ii_df():
    return compute_df(
        Component(DoublePowerLaw.nfw(), Anisotropy(r_a=R_A, kind="II"), name="om2")
    )


def _fake_chain(radius, mass):
    """Return a stand-in for `truncation_chain` whose models are finite.

    The stand-in records the truncation values it is called at and returns a
    finite model of truncation radius ``radius(z)`` and enclosed mass
    ``mass(z)`` at truncation value z.
    """
    from types import SimpleNamespace

    import numpy as np

    calls = []

    def chain(df, z):
        calls.append(float(z))
        solve = SimpleNamespace(event_hit=True, r_event=radius(z))
        rows = SimpleNamespace(mass=np.array([mass(z)]))
        return {"solve": solve, "rows": rows}

    return chain, calls


@pytest.mark.parametrize("kind", ["radius", "mass"])
def test_a_type_ii_search_starts_at_the_domain_edge(type_ii_df, monkeypatch, kind):
    # The search's shallowest truncation value lies above P(R_a), the edge of
    # the anisotropy's domain, so that no trial truncation reads the
    # continuation's rows. A target that the models at that shallowest truncation value
    # do not reach is refused with the domain's gate stated as the binding
    # limit, at the first truncation value above P(R_a) (the next double,
    # which the message prints to 8 significant digits).
    from pianistpy.exceptions import UnphysicalModelError

    p_edge = math.log(1.0 + R_A) / R_A
    chain, calls = _fake_chain(lambda z: 0.5 / z, lambda z: 1.0 / z)
    monkeypatch.setattr(target, "truncation_chain", chain)
    goal = 2.0 if kind == "radius" else 1e6
    with pytest.raises(UnphysicalModelError) as caught:
        target.solve_target(
            type_ii_df,
            kind,
            goal,
            concentration=10.0 if kind == "mass" else None,
            probe=0.01,
        )
    assert calls and min(calls) > p_edge
    message = str(caught.value)
    assert "the gate Z_t_min_allowed binds" in message
    z_stated = float(message.split("Z_t = ")[1].split(",")[0])
    assert z_stated == pytest.approx(p_edge, rel=1e-7)


# The tests below drive the search with stand-in models on the isotropic
# Hernquist DF, whose gates set no lowest truncation value, so the search
# runs between 1e-12 and 0.9. With R_t = 1 / z, ln R_t is linear in ln z.
@pytest.fixture(scope="module")
def hernquist_df():
    return compute_df(Component(DoublePowerLaw.hernquist(), Anisotropy()))


def _search(monkeypatch, df, radius, kind="radius", goal=10.0, mass=None, **kwargs):
    """Run the search on stand-in models and return (``k_t``, record, calls)."""
    chain, calls = _fake_chain(radius, mass if mass is not None else radius)
    monkeypatch.setattr(target, "truncation_chain", chain)
    k_t, record = target.solve_target(df, kind, goal, **kwargs)
    return k_t, record, calls


@pytest.mark.parametrize(
    ("kind", "goal", "kwargs", "match"),
    [
        ("energy", 1.0, {}, "'mass' or 'radius'"),
        ("radius", 0.0, {}, "not a positive finite number"),
        ("radius", float("inf"), {}, "not a positive finite number"),
        ("radius", 1.0, {"precision": 0.5}, "precision"),
        ("mass", 1.0, {}, "needs the concentration"),
    ],
)
def test_an_input_outside_its_range_is_refused(hernquist_df, kind, goal, kwargs, match):
    from pianistpy.exceptions import InputError

    with pytest.raises(InputError, match=match):
        target.solve_target(hernquist_df, kind, goal, **kwargs)


def test_a_df_without_rows_is_refused(hernquist_df):
    from types import SimpleNamespace

    from pianistpy.exceptions import InputError

    bare = SimpleNamespace(components=hernquist_df.components, rows=None)
    with pytest.raises(InputError, match="carries no rows"):
        target.solve_target(bare, "radius", 10.0)


def test_a_target_beyond_the_bound_is_refused_before_any_solve(
    hernquist_df, type_ii_df, monkeypatch
):
    # The Hernquist mass inside r_0 is a quarter of the total mass, so with
    # the concentration 1 every truncated mass lies below M_0 = 4.
    chain, calls = _fake_chain(lambda z: 1.0 / z, lambda z: 1.0 / z)
    monkeypatch.setattr(target, "truncation_chain", chain)
    with pytest.raises(target.TargetRefusal, match=r"binding limit: M_0") as caught:
        target.solve_target(hernquist_df, "mass", 4.0, concentration=1.0)
    assert caught.value.result is hernquist_df
    with pytest.raises(target.TargetRefusal, match=r"beyond the R_t cap 20, "):
        target.solve_target(hernquist_df, "radius", 21.0, rt_cap=20.0)
    with pytest.raises(target.TargetRefusal, match=r"beyond R_a = 3, "):
        target.solve_target(type_ii_df, "radius", R_A)
    assert calls == []


def test_a_probe_that_meets_the_target_is_returned(hernquist_df, monkeypatch):
    k_t, record, calls = _search(
        monkeypatch, hernquist_df, lambda z: 1.0 / z, goal=4.0, probe=0.25
    )
    assert k_t == 0.25 and calls == [0.25]
    assert record["residual"] == 0.0 and record["n_solves"] == 1


@pytest.mark.parametrize("goal", [10.0, 2.0, 1.2, 1.0 / 0.6])
def test_the_search_finds_the_root_from_either_side(hernquist_df, monkeypatch, goal):
    # From the probe 0.3 (R_t = 3.33) the target 10 lies shallower and the
    # targets 2, 1.2 and 1 / 0.6 deeper; 1 / 0.6 is met by the first step.
    k_t, record, calls = _search(
        monkeypatch, hernquist_df, lambda z: 1.0 / z, goal=goal
    )
    assert k_t == pytest.approx(1.0 / goal, rel=1e-6)
    assert abs(record["residual"]) <= 1e-6
    assert record["Z_t"] == k_t and record["n_solves"] == len(calls)
    assert math.isnan(record["M_t"])


@pytest.mark.parametrize("power", [0.5, 2.0])
def test_a_curved_relation_converges_within_the_precision(
    hernquist_df, monkeypatch, power
):
    # ln R_t is not linear in ln z, so step 4 takes several Illinois steps.
    def radius(z):
        return 1.0 / z + 0.2 / z**power

    k_t, record, _ = _search(monkeypatch, hernquist_df, radius, goal=10.0)
    assert abs(radius(k_t) / 10.0 - 1.0) <= 1e-6
    assert record["achieved"] == radius(k_t)


def test_a_target_mass_is_found_in_units_of_m_0(hernquist_df, monkeypatch):
    # The stand-in's internal mass is 1 / z, and M_0 = 4 pi M(<1) = pi in
    # internal units, so the mass 2 M_0 is met at z = 1 / (2 pi).
    k_t, record, _ = _search(
        monkeypatch,
        hernquist_df,
        lambda z: 1.0 / z,
        kind="mass",
        goal=2.0,
        concentration=1.0,
    )
    assert k_t == pytest.approx(1.0 / (2.0 * math.pi), rel=1e-6)
    assert record["M_t"] == pytest.approx(2.0, rel=1e-6)
    assert record["R_t"] == pytest.approx(2.0 * math.pi, rel=1e-6)


def test_a_target_below_the_deepest_truncation_is_refused(hernquist_df, monkeypatch):
    # The deepest truncation searched, 0.9, gives R_t = 1.11.
    with pytest.raises(target.TargetRefusal, match="below the reachable range"):
        _search(monkeypatch, hernquist_df, lambda z: 1.0 / z, goal=1.0)


def test_a_failed_solve_deeper_than_an_admissible_one_is_refused(
    hernquist_df, monkeypatch
):
    from pianistpy.exceptions import AccuracyError

    def chain(df, z):
        if z > 0.5:
            raise AccuracyError("the solve   did not\nconverge")
        return _fake_chain(lambda z: 1.0 / z, lambda z: 1.0)[0](df, z)

    monkeypatch.setattr(target, "truncation_chain", chain)
    with pytest.raises(target.TargetRefusal) as caught:
        target.solve_target(hernquist_df, "radius", 1.5)
    message = str(caught.value)
    assert "(AccuracyError: the solve did not converge), deeper than" in message


def test_step_1_deepens_past_models_that_are_not_admissible(hernquist_df, monkeypatch):
    # Below z = 0.05 the stand-in has no edge (a factor of 16 per step), and
    # with the cap 5 on R_t the model at 0.16 is beyond the cap (a factor of 2).
    from types import SimpleNamespace

    import numpy as np

    def chain(df, z):
        solve = SimpleNamespace(event_hit=z >= 0.05, r_event=1.0 / z)
        return {"solve": solve, "rows": SimpleNamespace(mass=np.array([1.0]))}

    monkeypatch.setattr(target, "truncation_chain", chain)
    k_t, record = target.solve_target(
        hernquist_df, "radius", 2.0, probe=0.01, rt_cap=5.0
    )
    assert k_t == pytest.approx(0.5, rel=1e-6)
    evals = record["evals"]
    assert [e["Z_t"] for e in evals[:3]] == [0.01, 0.16, 0.32]
    assert evals[0]["why"] == "no edge: the model is not spatially finite"
    assert evals[1]["why"] == "R_t = 6.25 beyond the R_t cap 5"
    assert evals[2]["admissible"]


def test_a_search_with_no_admissible_model_is_refused(hernquist_df, monkeypatch):
    from types import SimpleNamespace

    def chain(df, z):
        return {"solve": SimpleNamespace(event_hit=False, r_event=math.nan)}

    monkeypatch.setattr(target, "truncation_chain", chain)
    with pytest.raises(target.TargetRefusal, match=r"Z_t = 0.9 \(no edge"):
        target.solve_target(hernquist_df, "radius", 2.0)


def test_a_search_of_too_many_solves_stops(hernquist_df, monkeypatch):
    monkeypatch.setattr(target, "MAX_EVAL", 2)
    with pytest.raises(RuntimeError, match="more than 2 truncated solves"):
        _search(monkeypatch, hernquist_df, lambda z: 1.0 / z + 0.2 / z**2)


def test_a_type_ii_search_narrows_to_the_root_inside_r_a(type_ii_df, monkeypatch):
    # With R_t = 2 / z the model at the domain edge (z = 0.462) has
    # R_t = 4.33, outside R_a = 3, and the model at 0.9 has R_t = 2.22. The
    # target 2.5 lies between them, and 1 / R_t is linear in z, so step 3's
    # regula falsi lands on the root.
    k_t, record, calls = _search(
        monkeypatch, type_ii_df, lambda z: 2.0 / z, goal=2.5, probe=0.01
    )
    assert k_t == pytest.approx(0.8, rel=1e-6)
    assert "not inside R_a = 3" in record["evals"][0]["why"]
    # The step back to the domain edge reads the first solve again.
    assert len(calls) == len(set(calls)) == record["n_solves"]


def test_a_target_between_the_last_model_and_the_edge_is_refused(
    hernquist_df, monkeypatch
):
    # The stand-in has no finite model below z = 0.05, where R_t = 20, so the
    # target 30 lies above every admissible model and inside the cap.
    from types import SimpleNamespace

    import numpy as np

    def chain(df, z):
        solve = SimpleNamespace(event_hit=z >= 0.05, r_event=1.0 / z)
        return {"solve": solve, "rows": SimpleNamespace(mass=np.array([1.0]))}

    monkeypatch.setattr(target, "truncation_chain", chain)
    with pytest.raises(target.TargetRefusal) as caught:
        target.solve_target(hernquist_df, "radius", 30.0)
    message = str(caught.value)
    assert "radius 30 is above the reachable range: admissible models" in message
    assert "where the edge (no finite model below) binds" in message


@pytest.mark.parametrize("power", [1.0, 2.0])
def test_a_target_mass_beyond_the_cap_on_r_t_is_refused(
    hernquist_df, monkeypatch, power
):
    # With the cap 20 on R_t = z^(-power), the admissible masses end at the
    # cap, below the target mass 3 M_0 (the stand-in's mass is 0.1 M_0 / z).
    with pytest.raises(target.TargetRefusal) as caught:
        _search(
            monkeypatch,
            hernquist_df,
            lambda z: z**-power,
            kind="mass",
            goal=3.0,
            mass=lambda z: 0.1 * math.pi / z,
            concentration=1.0,
            rt_cap=20.0,
        )
    message = str(caught.value)
    assert "mass 3 is above the reachable range, which ends where" in message
    assert "already beyond the R_t cap 20" in message


def test_a_jump_across_the_target_returns_the_nearest_trial(hernquist_df, monkeypatch):
    # R_t jumps across the target at z = 0.1, so no trial meets the target
    # and step 4 ends at the bracket's smallest width.
    def radius(z):
        return (1.1 if z < 0.1 else 0.9) / z

    k_t, record, _ = _search(monkeypatch, hernquist_df, radius, goal=10.0)
    assert k_t == pytest.approx(0.1, rel=1e-12)
    assert abs(record["residual"]) == pytest.approx(0.1, rel=1e-9)


def test_a_failed_solve_inside_the_bracket_is_refused(hernquist_df, monkeypatch):
    # Admissible models lie on each side of the target 10 (z = 0.15 and
    # z = 0.082), and the solve fails between 0.09 and 0.11.
    from pianistpy.exceptions import AccuracyError

    def chain(df, z):
        if 0.09 < z < 0.11:
            raise AccuracyError("the center did not converge")
        return _fake_chain(lambda z: 1.0 / z, lambda z: 1.0)[0](df, z)

    monkeypatch.setattr(target, "truncation_chain", chain)
    with pytest.raises(target.TargetRefusal) as caught:
        target.solve_target(hernquist_df, "radius", 10.0)
    message = str(caught.value)
    assert "inside the bracket [" in message
    assert "(AccuracyError: the center did not converge); no fallback" in message
