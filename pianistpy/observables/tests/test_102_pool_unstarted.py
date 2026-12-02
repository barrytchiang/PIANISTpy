"""Test of the pool's termination helper (`_RoutePool._help_stuff_finish`)
with a recorded process that the pool has not started yet."""

import multiprocessing

from pianistpy.observables._losvd_table import _RoutePool


class _HeldLock:
    """A read lock that another process holds: no try acquires it."""

    def acquire(self, timeout=None):
        return False


class _Queue:
    """A task queue whose read lock is held, with the processes recorded."""

    def __init__(self, workers):
        self._rlock = _HeldLock()
        self.workers_started = workers


class _Handler:
    """A task handler alive for the first `n - 1` checks, then ended."""

    def __init__(self, n):
        self.n = n

    def is_alive(self):
        self.n -= 1
        return self.n > 0


class _Ended:
    """A started process that has ended."""

    exitcode = 0
    _popen = object()


class _Alive:
    """A started process that is alive, recording its kill."""

    exitcode = None
    _popen = object()

    def __init__(self):
        self.killed = 0

    def kill(self):
        self.killed += 1


def test_the_termination_skips_a_process_not_yet_started():
    """Assert that with one recorded process ended, the termination helper
    kills the started process still alive at each try and passes over a
    recorded process that the pool has not started, without error; the
    unstarted process counts as not ended, so the tries go on until the task
    handler ends."""
    alive = _Alive()
    unstarted = multiprocessing.get_context("spawn").Process(target=abs, args=(1,))
    assert unstarted.exitcode is None
    queue = _Queue([_Ended(), alive, unstarted])
    _RoutePool._help_stuff_finish(queue, _Handler(3), 3)
    assert alive.killed == 2
    assert unstarted.exitcode is None
