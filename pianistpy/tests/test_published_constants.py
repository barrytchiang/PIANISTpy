"""The published constants and every default of Settings equal their ver. 1.0.1
values (the validation reviewer's executable criterion
for ver. 1.0.2, list (i) line 2: "TIER_BOUNDS, T_TOL, ROW_TOL_PW, ROW_TOL_M2,
ANGLE_TOL, VRAD_KEEP and every default of Settings equal their ver. 1.0.1
values, asserted by a test. A change: FAIL unless the owner has ruled it.").

The ver. 1.0.1 values are recorded in published_101.json, read from the tree
of the ver. 1.0.1 release with `repr` of each value: the six constants,
and every entry of `Settings.resolved()` at the default and the quick level. A
ruled change updates that file in the same commit and names the ruling.
"""

import json
from pathlib import Path

import pytest

from pianistpy import Settings, validation
from pianistpy.observables import _ellipse_rules as rules

RECORD = json.loads((Path(__file__).parent / "published_101.json").read_text())


def test_the_published_constants_are_those_of_ver_1_0_1():
    now = {
        k: repr(getattr(rules, k))
        for k in ("T_TOL", "ROW_TOL_PW", "ROW_TOL_M2", "ANGLE_TOL", "VRAD_KEEP")
    }
    now["TIER_BOUNDS"] = repr(validation.TIER_BOUNDS)
    assert now == RECORD["constants"]


@pytest.mark.parametrize("level", ["default", "quick"])
def test_every_default_of_settings_is_that_of_ver_1_0_1(level):
    resolved = Settings(quick=(level == "quick")).resolved()
    now = {f"{sec}.{k}": repr(v) for sec, d in resolved.items() for k, v in d.items()}
    assert now == RECORD[level]
