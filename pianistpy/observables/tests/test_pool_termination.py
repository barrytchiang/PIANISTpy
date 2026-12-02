"""Tests that the termination of a `_RoutePool` returns after a process ends.

Each test body runs in a child process. A wait inside a single C call cannot be
interrupted from Python, so a test body that hangs in the test's own process
would hang the suite. In the child process, `faulthandler` ends the process
with a stack dump when the step under test runs longer than STEP_BOUND seconds.
The start of the pool's processes is outside that bound, since the start can
take minutes on a loaded node.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import pianistpy

# The longest time, in seconds, of the step under test.
STEP_BOUND = 60
# The longest time, in seconds, of a whole child process, the start of its pool
# included. It ends a child process that hangs outside the step under test.
CHILD_BOUND = 900

# The first replacement ends the pool's worker handler. With `in_hook` true, the
# pool's `Process` hook raises and the record holds no replacement. With
# `in_hook` false, the replacement raises in `start`, as an `os.getcwd` that
# fails inside the standard library's spawn does, and stays on the record
# unstarted.
DEAD_WORKER_HANDLER = f"""
import faulthandler, threading, time
from pianistpy.observables import _losvd_table as table

threading.excepthook = lambda args: None
record = table._RoutePool.Process

def refuse():
    raise FileNotFoundError("the replacement process does not start")

def process(self, ctx, *args, **kwds):
    if in_hook and len(self.workers_started) >= 2:
        refuse()
    started = record(self, ctx, *args, **kwds)
    if len(self.workers_started) > 2:
        started.start = refuse
    return started

table._RoutePool.Process = process
pool = table.new_pool(2, None)
assert pool.map(abs, [-1, -2]) == [1, 2]
pool.workers_started[0].kill()
while pool._worker_handler.is_alive():
    time.sleep(0.01)
assert len(pool.workers_started) == (2 if in_hook else 3)
assert in_hook or pool.workers_started[2].pid is None
faulthandler.dump_traceback_later({STEP_BOUND}, exit=True)
pool.terminate()
faulthandler.cancel_dump_traceback_later()
print("returned")
"""

# The task pipe's lock is never free. The record holds one ended process and one
# process that never started, and the thread that starts processes is alive
# until the event is set.
UNSTARTED_PROCESS = f"""
import faulthandler, multiprocessing as mp, threading
from types import SimpleNamespace
from pianistpy.observables import _losvd_table as table

ctx = mp.get_context("spawn")
ended = ctx.Process(target=int)
ended.start()
ended.join()
unstarted = ctx.Process(target=int)
lock = ctx.Lock()
assert lock.acquire(timeout=1)
reader, _writer = ctx.Pipe(False)
release = threading.Event()
starter = threading.Thread(target=release.wait, daemon=True)
starter.start()
inqueue = SimpleNamespace(
    _rlock=lock,
    _reader=reader,
    workers_started=[ended, unstarted],
    worker_handler=starter,
)
task_handler = SimpleNamespace(is_alive=lambda: True)
errors = []

def call():
    try:
        table._RoutePool._help_stuff_finish(inqueue, task_handler, 2)
    except BaseException as error:
        errors.append(error)

faulthandler.dump_traceback_later({STEP_BOUND}, exit=True)
helper = threading.Thread(target=call, daemon=True)
helper.start()
helper.join(5 * table.WORKER_POLL)
assert helper.is_alive() and not errors, errors
release.set()
helper.join({STEP_BOUND} / 2)
faulthandler.cancel_dump_traceback_later()
assert not helper.is_alive() and not errors, errors
print("returned")
"""


def _run_child(source, tmp_path):
    # The child's output goes to a file: a worker left by a child that ended
    # would hold a pipe open and keep `subprocess.run` waiting.
    env = dict(os.environ)
    root = str(Path(pianistpy.__file__).parents[1])
    env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
    log = tmp_path / "child.txt"
    with open(log, "w") as out:
        try:
            done = subprocess.run(
                [sys.executable, "-c", source],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=CHILD_BOUND,
                check=False,
            )
        except subprocess.TimeoutExpired:
            pytest.fail(
                f"The child process ran past {CHILD_BOUND} s:\n{log.read_text()}"
            )
    text = log.read_text()
    assert done.returncode == 0, text
    assert "returned" in text


@pytest.mark.parametrize("in_hook", [True, False], ids=["hook", "start"])
def test_a_pool_whose_worker_handler_died_terminates(in_hook, tmp_path):
    """Assert that `terminate` returns after the pool's worker handler has died.

    One process of a `new_pool` pool is killed, and making its replacement
    raises, so the worker handler ends and never sends the task handler its
    sentinel. With ``in_hook=True`` the pool's `Process` hook raises and the
    record holds only started processes. With ``in_hook=False`` the replacement
    raises in `start` and stays on the record with no process id. In both cases
    `terminate` returns within STEP_BOUND seconds.
    """
    _run_child(f"in_hook = {in_hook}\n{DEAD_WORKER_HANDLER}", tmp_path)


def test_the_lock_wait_counts_an_unstarted_process_once_starting_has_ended(tmp_path):
    """Assert how `_RoutePool._help_stuff_finish` treats a process that never
    started, with a task-pipe lock that is never free.

    The record holds one ended process and one unstarted process. The method
    raises nothing. It keeps waiting while the thread that starts processes is
    alive, since that thread may still start the process, and returns once
    that thread has ended.
    """
    _run_child(UNSTARTED_PROCESS, tmp_path)
