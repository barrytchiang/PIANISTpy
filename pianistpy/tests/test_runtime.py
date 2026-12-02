"""Tests of the switches of the session."""

import logging
import pickle

import pytest

from pianistpy import InputError, runtime


@pytest.fixture(autouse=True)
def _restore_switches():
    yield
    runtime.set_verbosity("quiet")
    runtime.set_timing(False)
    runtime.set_cores("auto")


def test_quiet_by_default_and_messages_are_still_remembered(capsys):
    runtime.log.debug("A detail with the value %s.", 3)
    runtime.log.info("A stage message.")
    assert capsys.readouterr().err == ""
    recent = runtime.recent_messages()
    assert recent[-2].endswith("A detail with the value 3.")
    assert recent[-1].endswith("A stage message.")
    assert len(recent) <= runtime.RECENT_MESSAGES_MAX


def test_verbosity_levels(capsys):
    runtime.set_verbosity("info")
    assert runtime._screen.level == logging.INFO
    runtime.set_verbosity("debug")
    assert runtime._screen.level == logging.DEBUG
    with pytest.raises(InputError):
        runtime.set_verbosity("loud")


def test_log_to_file(tmp_path):
    path = tmp_path / "run.log"
    with runtime.log_to_file(path):
        runtime.log.debug("Written to the file.")
    runtime.log.debug("Not written to the file.")
    text = path.read_text(encoding="utf-8")
    assert "Written to the file." in text
    assert "Not written" not in text


def test_timing_enabled_reports_the_switch():
    assert runtime.timing_enabled() is False
    runtime.set_timing(True)
    assert runtime.timing_enabled() is True
    runtime.set_timing(0)
    assert runtime.timing_enabled() is False


def test_stages_are_timed_whether_or_not_timing_is_printed(capsys):
    with runtime.timing_record() as timing:
        with runtime.timed("k_grid"):
            pass
        with runtime.timed("invert_rows"):
            pass
        with runtime.timed("k_grid"):
            pass
    assert list(timing.stages) == ["k_grid", "invert_rows"]
    assert all(seconds >= 0.0 for seconds in timing.stages.values())
    assert timing.total == sum(timing.to_dict().values())
    assert capsys.readouterr().out == ""
    runtime.set_timing(True)
    with runtime.timing_record(), runtime.timed("solve_poisson"):
        pass
    printed = capsys.readouterr().out
    assert "solve_poisson" in printed
    assert "total" in printed


def test_peak_memory_is_recorded_with_each_stage(monkeypatch):
    # peak_memory returns the largest memory of the whole process, so the
    # change an allocation in this test makes to peak_memory depends on the
    # tests that ran before. The test therefore checks one reading of
    # peak_memory on its own and checks the recording with fixed readings.
    before = runtime.peak_memory()
    assert before is not None and before > 2**20
    readings = iter([before + 64 * 2**20, before + 96 * 2**20])
    monkeypatch.setattr(runtime, "peak_memory", lambda: next(readings))
    with runtime.timing_record() as timing:
        with runtime.timed("first"):
            pass
        with runtime.timed("second"):
            pass
    assert timing.memory == {
        "first": before + 64 * 2**20,
        "second": before + 96 * 2**20,
    }
    assert list(timing.memory) == ["first", "second"]
    assert timing.to_dict() == timing.stages


def test_peak_memory_never_decreases():
    first = runtime.peak_memory()
    block = bytearray(8 * 2**20)
    block[::4096] = b"\x01" * len(block[::4096])
    assert runtime.peak_memory() >= first
    del block


def test_a_stage_outside_a_record_is_still_announced():
    with runtime.timed("lonely_stage"):
        pass
    assert any("lonely_stage" in message for message in runtime.recent_messages())


def test_workers(monkeypatch):
    for name in runtime.SCHEDULER_JOB_VARIABLES + runtime.SCHEDULER_CORE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(runtime, "allowed_cores", lambda: 16)
    runtime.set_cores("auto")
    assert runtime.get_cores() == 8
    runtime.set_cores("full")
    assert runtime.get_cores() == 16
    runtime.set_cores("half")
    assert runtime.get_cores() == 8
    runtime.set_cores(3)
    assert runtime.get_cores() == 3
    runtime.set_cores("5")
    assert runtime.get_cores() == 5
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    runtime.set_cores("auto")
    assert runtime.get_cores() == 16
    monkeypatch.setattr(runtime, "allowed_cores", lambda: 1)
    runtime.set_cores("half")
    assert runtime.get_cores() == 1
    for bad in (0, -2, "many", True, 1.5):
        with pytest.raises(InputError):
            runtime.set_cores(bad)


def test_allowed_cores_follows_the_scheduler(monkeypatch):
    for name in runtime.SCHEDULER_CORE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    assert runtime.allowed_cores() >= 1
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "6")
    assert runtime.allowed_cores() == 6


def test_an_error_of_the_package_carries_the_recent_messages():
    runtime.log.debug("The last thing done before the failure.")
    error = InputError("A parameter is out of range.")
    assert error.recent[-1].endswith("The last thing done before the failure.")
    assert str(error) == "A parameter is out of range."


def test_the_card_memory_is_none_off_a_gpu(monkeypatch):
    monkeypatch.setattr(runtime, "platform", lambda: "cpu")
    assert runtime.card_memory() is None


def test_the_cores_are_explicit_only_when_set_to_a_number():
    assert not runtime.cores_explicit()
    runtime.set_cores("3")
    assert runtime.cores_explicit()
    runtime.set_cores("half")
    assert not runtime.cores_explicit()


def test_the_environment_switches_read_one_set_of_words_in_any_case(monkeypatch):
    for value, expected in (
        ("", False),
        ("false", False),
        ("OFF", False),
        (" 0 ", False),
        ("1", True),
        ("True", True),
        ("yes", True),
    ):
        monkeypatch.setenv(runtime.TIMING_VARIABLE, value)
        assert runtime._env_flag(runtime.TIMING_VARIABLE) is expected, value
    monkeypatch.setenv(runtime.TIMING_VARIABLE, "sometimes")
    with pytest.raises(InputError, match=runtime.TIMING_VARIABLE):
        runtime._env_flag(runtime.TIMING_VARIABLE)
    monkeypatch.setenv(runtime.VERBOSITY_VARIABLE, " INFO ")
    runtime.set_verbosity(runtime._env_word(runtime.VERBOSITY_VARIABLE, "quiet"))
    monkeypatch.delenv(runtime.VERBOSITY_VARIABLE)
    assert runtime._env_word(runtime.VERBOSITY_VARIABLE, "quiet") == "quiet"


def test_the_workers_run_xla_on_one_thread(monkeypatch):
    # The XLA flags of a parallel process hold the one-thread flags in
    # addition to the main process's own flags, and only while the parallel
    # processes start.
    import os

    from pianistpy import runtime

    monkeypatch.setenv("XLA_FLAGS", "--xla_dump_to=/nowhere")
    with runtime.worker_environment():
        flags = os.environ["XLA_FLAGS"].split()
        assert flags[0] == "--xla_dump_to=/nowhere"
        assert set(runtime.WORKER_XLA_FLAGS) <= set(flags)
    assert os.environ["XLA_FLAGS"] == "--xla_dump_to=/nowhere"
    monkeypatch.delenv("XLA_FLAGS")
    with runtime.worker_environment():
        assert os.environ["XLA_FLAGS"].split() == list(runtime.WORKER_XLA_FLAGS)
    assert "XLA_FLAGS" not in os.environ


def test_a_log_file_at_an_unknown_verbosity_is_refused(tmp_path):
    with pytest.raises(InputError, match="verbosity must be one of"):
        with runtime.log_to_file(tmp_path / "run.log", "loud"):
            pass


def test_allowed_cores_without_an_affinity_call(monkeypatch):
    # macOS and Windows have no os.sched_getaffinity: the count is the
    # machine's, and 1 where the machine does not state its count.
    import os

    for name in runtime.SCHEDULER_CORE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 5)
    assert runtime.allowed_cores() == 5
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert runtime.allowed_cores() == 1


def test_a_spilled_object_reads_back_and_its_folder_drops():
    import os

    path, folder = runtime.spill({"rows": [1.0, 2.0]}, "rows")
    assert os.path.dirname(path) == folder
    assert runtime.unspill(path) == {"rows": [1.0, 2.0]}
    runtime.drop_spill(folder)
    assert not os.path.exists(folder)
    runtime.drop_spill(folder)  # A folder already gone is not an error.


def test_a_spill_that_fails_leaves_no_folder(monkeypatch, tmp_path):
    import tempfile

    folder = tmp_path / "spill"

    def made(prefix):
        folder.mkdir()
        return str(folder)

    monkeypatch.setattr(tempfile, "mkdtemp", made)
    # A function defined inside a function cannot be pickled. Python 3.11 to
    # 3.13 raise AttributeError, with a message whose words differ between
    # versions, and an object that pickle cannot find by name raises
    # PicklingError; the test reads the type alone.
    with pytest.raises((AttributeError, pickle.PicklingError)):
        runtime.spill(lambda: None, "unpicklable")
    assert not folder.exists()


def test_the_default_cache_folder_follows_the_variable(monkeypatch, tmp_path):
    monkeypatch.setenv(runtime.COMPILATION_CACHE_VARIABLE, str(tmp_path / "jax"))
    assert runtime.default_compilation_cache() == str(tmp_path / "jax")
    monkeypatch.delenv(runtime.COMPILATION_CACHE_VARIABLE)
    assert runtime.default_compilation_cache() == runtime._package_cache_folder()


def test_a_cached_text_that_cannot_be_written_is_skipped(monkeypatch, tmp_path):
    monkeypatch.setenv(runtime.COMPILATION_CACHE_VARIABLE, str(tmp_path / "jax"))
    runtime.write_cache("forms", "a.txt", "kept")
    assert runtime.read_cache("forms", "a.txt") == "kept"
    # A file stands where the folder of the texts would be: the text is not
    # kept, and neither the write nor the read raises.
    (tmp_path / "blocked").write_text("")
    runtime.write_cache("blocked", "a.txt", "lost")
    assert runtime.read_cache("blocked", "a.txt") is None
