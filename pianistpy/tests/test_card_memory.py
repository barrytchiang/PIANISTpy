"""Tests of `runtime.card_memory` against a stand-in for the CUDA driver.

`card_memory` reads the free and the total memory of the GPU from the CUDA
driver library. The tests replace the library by a stand-in that answers each
driver call with a chosen status, so that every return of `card_memory` is
reached on a machine without a GPU.
"""

import ctypes

import pytest

from pianistpy import runtime


class _Driver:
    """A stand-in for the CUDA driver library.

    Each driver call returns 0, the driver's code of success, except the
    call named by `fails`, which returns 1. The memory query writes
    3 GiB free of 12 GiB.
    """

    def __init__(self, fails=None):
        self.fails = fails
        self.released = 0

    def _status(self, name):
        return 1 if self.fails == name else 0

    def cuInit(self, flags):
        return self._status("cuInit")

    def cuDeviceGet(self, device, ordinal):
        return self._status("cuDeviceGet")

    def cuDevicePrimaryCtxRetain(self, context, device):
        return self._status("cuDevicePrimaryCtxRetain")

    def cuCtxPushCurrent_v2(self, context):
        return self._status("cuCtxPushCurrent_v2")

    def cuMemGetInfo_v2(self, free, total):
        # ctypes.byref keeps the referenced object in _obj.
        free._obj.value, total._obj.value = 3 * 2**30, 12 * 2**30
        return self._status("cuMemGetInfo_v2")

    def cuCtxPopCurrent_v2(self, context):
        return 0

    def cuDevicePrimaryCtxRelease_v2(self, device):
        self.released += 1
        return 0


def _on_a_gpu(monkeypatch, driver):
    monkeypatch.setattr(runtime, "platform", lambda: "gpu")
    monkeypatch.setattr(ctypes, "CDLL", lambda name: driver)


def test_the_memory_is_the_driver_s_free_and_total(monkeypatch):
    driver = _Driver()
    _on_a_gpu(monkeypatch, driver)
    assert runtime.card_memory() == (3 * 2**30, 12 * 2**30)
    assert driver.released == 1


def test_no_memory_without_the_driver_library(monkeypatch):
    def missing(name):
        raise OSError(f"{name}: cannot open shared object file")

    monkeypatch.setattr(runtime, "platform", lambda: "gpu")
    monkeypatch.setattr(ctypes, "CDLL", missing)
    assert runtime.card_memory() is None


@pytest.mark.parametrize(
    ("fails", "released"),
    [
        ("cuInit", 0),
        ("cuDeviceGet", 0),
        ("cuDevicePrimaryCtxRetain", 0),
        ("cuCtxPushCurrent_v2", 1),
        ("cuMemGetInfo_v2", 1),
    ],
)
def test_no_memory_where_a_driver_call_fails(monkeypatch, fails, released):
    # The primary context, once retained, is released whichever call fails.
    driver = _Driver(fails)
    _on_a_gpu(monkeypatch, driver)
    assert runtime.card_memory() is None
    assert driver.released == released
