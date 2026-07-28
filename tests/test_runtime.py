"""Runtime behaviour of the collect/detect loops - the parts that a 24h run depends on."""

import time
from unittest import mock

import pytest

from ueba import collector
from ueba.collector import Sampler, connect, wait_window


class FakeSampler:
    def __init__(self):
        self.ticks = 0

    def tick(self):
        self.ticks += 1


def test_wait_window_ticks_through_the_interval():
    """n_new_procs accumulates across ticks, so a window must poll, not just sleep."""
    sampler = FakeSampler()
    started = time.time()
    wait_window(sampler, interval=0.5, tick=0.1)
    assert sampler.ticks >= 3, f"окно почти не опрашивалось: {sampler.ticks} тиков"
    assert time.time() - started >= 0.5


def test_detect_uses_the_same_window_loop_as_collect():
    """Both loops must measure n_new_procs identically or the model scores a feature
    it was never trained on - measured skew was 2x on this host."""
    import inspect

    from ueba import detect as detect_module

    assert "wait_window" in inspect.getsource(detect_module.detect)
    assert "wait_window" in inspect.getsource(collector.collect)


def test_collect_survives_a_failing_window(tmp_path):
    """One transient sampling error must not end a multi-hour collection."""
    db_path = str(tmp_path / "ueba.db")
    calls = {"n": 0}

    def flaky(self):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("журнал временно недоступен")
        return int(time.time()) + calls["n"], {f: 0.0 for f in collector.FEATURES}

    with mock.patch.object(collector, "check_winlog", return_value=(True, "ok")), \
         mock.patch.object(Sampler, "sample", flaky), \
         mock.patch.object(collector, "keep_awake", return_value=True):
        written = collector.collect(db_path, interval=0.05, tick=0.01, limit=2, verbose=False)

    assert written == 2, "сбор не восстановился после сбойного окна"
    assert calls["n"] == 3, "сбойное окно не было пропущено и повторено"
    db = connect(db_path)
    assert db.execute("SELECT COUNT(*) FROM samples").fetchone()[0] == 2


def test_collect_refuses_to_start_without_the_event_log(tmp_path):
    """Silently collecting zeros for 24h would be worse than failing loudly."""
    with mock.patch.object(collector, "check_winlog", return_value=(False, "нет доступа")):
        with pytest.raises(SystemExit, match="4688"):
            collector.collect(str(tmp_path / "x.db"), interval=0.01, limit=1, verbose=False)
