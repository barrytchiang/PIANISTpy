"""Tests that the runtime options leave every result identical bit for bit.

One model runs through `solve` (`compute_df` and `truncate`), `sigma_los`,
a `LosTable` and `losvd`, each run in a fresh Python process in the CPU-only
mode. The first run has the verbosity "quiet", the timing off, one core and
the compilation cache on in a new folder, which the run fills. Each later
run changes one runtime option, through the option's environment variable,
which the package reads at import with the option's setter: the cache read
back from the filled folder, the cache off, the verbosity "debug", the
timing on, and two cores. Every array of the model's DF table and profile,
the errors of the model's checks, the dispersions and the distributions of
each later run equal the first run's, byte for byte.
"""

import os
import subprocess
import sys
import time

import numpy as np
import pytest

pytestmark = pytest.mark.slow

RUN = r"""
import dataclasses
import sys

import numpy as np

import pianistpy as pp

model = pp.solve(
    pp.Component(pp.DoublePowerLaw.plummer(), pp.Anisotropy(beta_c=0.0)),
    pp.Truncation(k_t=0.05),
    settings=pp.Settings(quick=True),
)
out = {}
for part in ("table", "profile"):
    record = getattr(model, part)
    for field in dataclasses.fields(record):
        value = getattr(record, field.name)
        if isinstance(value, np.ndarray) or type(value).__module__.startswith("jax"):
            out[f"{part}.{field.name}"] = np.asarray(value)
checks = model.validation.checks
out["checks"] = np.array([checks[key].error for key in sorted(checks)])
radii = np.array([0.1, 1.0, 10.0])
out["sigma_los_model"] = np.asarray(pp.sigma_los(model, radii))
table = pp.LosTable(model)
out["sigma_los_table"] = np.asarray(pp.sigma_los(table, radii))
out["losvd"] = np.asarray(pp.losvd(table, radii[:, None], np.linspace(-1.5, 1.5, 301)))
np.savez(sys.argv[1], **out)
"""


def _run(path, cache, **options):
    """Run RUN in a fresh process with the compilation cache `cache` and the
    environment variables `options`, print the process's wall time against
    its timeout, and return the arrays it saved."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("PIANISTPY_")
    }
    env.update(
        PIANISTPY_PLATFORM="cpu",
        JAX_PLATFORMS="cpu",
        PIANISTPY_COMPILATION_CACHE=cache,
        PIANISTPY_VERBOSITY="quiet",
        PIANISTPY_TIMING="0",
        PIANISTPY_CORES="1",
    )
    env.update(options)
    start = time.perf_counter()
    subprocess.run(
        [sys.executable, "-c", RUN, str(path)],
        env=env,
        check=True,
        stdin=subprocess.DEVNULL,
        timeout=1800,
    )
    print(f"arm {path.stem}: {time.perf_counter() - start:.1f} s of 1800 s", flush=True)
    with np.load(path) as saved:
        return {key: saved[key] for key in saved.files}


def test_every_runtime_option_but_the_platform_leaves_the_results_bit_identical(
    tmp_path,
):
    cache = str(tmp_path / "cache" / "jax")
    first = _run(tmp_path / "first.npz", cache)
    assert first["losvd"].shape == (3, 301)
    assert any(key.startswith("profile.") for key in first)
    arms = {
        "cache read back": (cache, {}),
        "cache off": ("off", {}),
        "verbosity debug": (cache, {"PIANISTPY_VERBOSITY": "debug"}),
        "timing on": (cache, {"PIANISTPY_TIMING": "1"}),
        "two cores": (cache, {"PIANISTPY_CORES": "2"}),
    }
    for name, (arm_cache, options) in arms.items():
        later = _run(tmp_path / f"{name.replace(' ', '_')}.npz", arm_cache, **options)
        assert later.keys() == first.keys(), name
        for key, value in first.items():
            assert later[key].dtype == value.dtype, (name, key)
            assert later[key].shape == value.shape, (name, key)
            assert later[key].tobytes() == value.tobytes(), (name, key)
