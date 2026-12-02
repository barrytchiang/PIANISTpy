"""Test that the termination of a `_RoutePool` returns when the lock of the
result pipe is never released and a process of the pool has ended.

The test body runs in a child process, because a wait inside a C call cannot be
interrupted from Python. In the child, `faulthandler` ends the process with a
stack dump when the termination runs longer than STEP_BOUND seconds.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import pianistpy

# The longest time, in seconds, of the termination.
STEP_BOUND = 60
# The longest time, in seconds, of a whole child process, the start of its pool
# included.
CHILD_BOUND = 900

CHILD = f"""
import faulthandler
from pianistpy.observables import _losvd_table as table

pool = table.new_pool(2, None)
assert pool.map(abs, [-1, -2]) == [1, 2]
if held:
    assert pool._outqueue._wlock.acquire(timeout=30)
    pool.workers_started[0].kill()
faulthandler.dump_traceback_later({STEP_BOUND}, exit=True)
pool.terminate()
faulthandler.cancel_dump_traceback_later()
assert pool._outqueue._writer.closed is held
print("returned")
"""


@pytest.mark.parametrize(
    "held",
    [
        pytest.param(
            True,
            id="lock_held",
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="the result pipe of a pool has no write lock on Windows",
            ),
        ),
        pytest.param(False, id="lock_free"),
    ],
)
def test_the_termination_returns_with_the_result_lock_held(tmp_path, held):
    """Assert that the termination returns within the bound, that it closes
    the pool's end of the result pipe where the lock is never released, and
    that it leaves that end open where the lock is free."""
    env = dict(os.environ)
    root = str(Path(pianistpy.__file__).parents[1])
    env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
    log = tmp_path / "child.txt"
    with open(log, "w") as out:
        done = subprocess.run(
            [sys.executable, "-c", f"held = {held}\n" + CHILD],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
            timeout=CHILD_BOUND,
            check=False,
        )
    text = log.read_text()
    assert done.returncode == 0, text
    assert "returned" in text, text
