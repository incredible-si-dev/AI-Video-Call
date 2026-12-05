import json

import numpy as np
import pytest

from standin_client import protocol
from standin_client.config import ConfigError, config_from_dict, load_config
from standin_client.protocol import ClockSync, LatencyMeter


def test_config_defaults():
    cfg = config_from_dict({})
    assert cfg.audio.output_device == "CABLE Input"
    assert cfg.video.fps == 25
    assert cfg.hotkeys.mute == "<ctrl>+<alt>+m"
    assert cfg.file_agent.port == 8765 and cfg.file_agent.host == "127.0.0.1"
    assert cfg.file_agent.max_file_mb == 2 and cfg.file_agent.enabled is False
    assert cfg.pc_sync.enabled is True and cfg.pc_sync.interval_minutes == 30 and cfg.pc_sync.roots == []


def test_config_loads_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "pc_sync:\n  interval_minutes: 5\n  max_file_mb: 3\n  roots:\n    - {name: a, path: 'C:/x', kind: code}\n"
        "file_agent: {enabled: true, port: 9000}\n",
        encoding="utf-8",
    )
    cfg = load_config(p)
    assert cfg.pc_sync.roots[0].kind == "code" and cfg.pc_sync.interval_minutes == 5
    # the optional pull-mode agent serves the same folders with the same size limit
    assert cfg.file_agent.roots[0].name == "a" and cfg.file_agent.max_file_mb == 3
    assert cfg.file_agent.enabled and cfg.file_agent.port == 9000


def test_old_server_section_gives_a_clear_error():
    with pytest.raises(ConfigError, match=r"\.env"):
        config_from_dict({"server": {"url": "http://100.64.0.10:8080"}})


@pytest.mark.parametrize("key", ["roots", "max_file_mb", "token"])
def test_moved_file_agent_keys_give_a_clear_error(key):
    value = [] if key == "roots" else 1
    with pytest.raises(ConfigError, match="no longer set here"):
        config_from_dict({"file_agent": {key: value}})


@pytest.mark.parametrize(
    "data",
    [{"bogus": 1}, {"pc_sync": {"nope": 1}}, {"pc_sync": {"roots": [{"name": "a", "extra": 1}]}},
     {"video": {"fps": "fast"}}],
)
def test_config_rejects_bad_keys_and_types(data):
    with pytest.raises(ConfigError):
        config_from_dict(data)


def test_example_config_loads():
    from pathlib import Path

    load_config(Path(__file__).resolve().parent.parent / "config.example.yaml")


def test_builders_and_parse():
    assert protocol.mute(True) == {"type": "mute", "on": True}
    assert protocol.takeover(False) == {"type": "takeover", "on": False}
    assert protocol.start() == {"type": "start"} and protocol.stop() == {"type": "stop"}
    assert protocol.redisclose() == {"type": "redisclose"}
    assert protocol.ping(5.0) == {"type": "ping", "t0": 5.0}
    assert protocol.client_latency(3, 812.34) == {"type": "client_latency", "turn": 3, "ms": 812.3}
    assert json.loads(protocol.dumps(protocol.mute(True)))["on"] is True
    assert protocol.parse_message('{"type":"pong","t0":1,"t1":2}')["t1"] == 2
    for bad in ("nope", "[1]", '{"x":1}', '{"type":3}', None, b"{}"):
        assert protocol.parse_message(bad) is None


def test_clock_offset_math():
    c = ClockSync()
    assert c.offset is None
    c.add_sample(t0=1000, t1=5060, t3=1100)  # server ahead by 4010
    assert c.offset == pytest.approx(5060 - 1050)
    assert c.best.rtt == 100


def test_clock_best_of_last_eight():
    c = ClockSync()
    c.add_sample(0, 1000, 10)    # rtt 10, offset 995 -- will fall out of the window
    for i in range(8):
        c.add_sample(0, 2000, 100 + i)  # rtt 100..107
    assert len(c) == 8
    assert c.best.rtt == 100  # the rtt-10 sample was evicted
    c.add_sample(0, 3000, 50)
    assert c.offset == pytest.approx(3000 - 25)


LOUD = (np.ones(960) * 8000).astype(np.int16)
QUIET = np.zeros(960, dtype=np.int16)


def make_meter(offset=0.0, now=10_000.0):
    c = ClockSync()
    if offset is not None:
        c.add_sample(0, offset, 0)  # rtt 0 -> offset exactly `offset`
    reports = []
    t = {"now": now}
    m = LatencyMeter(c, reports.append, now=lambda: t["now"])
    return m, reports, t


def test_meter_not_armed_ignores_audio():
    m, reports, _ = make_meter()
    assert m.feed(LOUD) is None and not reports


def test_meter_silence_ignored_then_first_loud_reports_once():
    m, reports, t = make_meter(offset=0.0, now=10_000.0)
    m.on_turn_eos(7, 9_000.0)
    assert m.armed
    assert m.feed(QUIET) is None and m.armed
    t["now"] = 10_500.0
    r = m.feed(LOUD)
    assert r.turn == 7 and r.ms == pytest.approx(1500.0)
    assert not m.armed
    assert m.feed(LOUD) is None
    assert len(reports) == 1
    m.on_turn_eos(8, 10_000.0)  # next turn reports again
    assert m.feed(LOUD).turn == 8


def test_meter_applies_offset():
    m, _, _ = make_meter(offset=2_000.0, now=10_000.0)  # server clock ahead by 2 s
    m.on_turn_eos(1, 11_000.0)
    assert m.feed(LOUD).ms == pytest.approx(10_000 + 2_000 - 11_000)


def test_meter_waits_for_clock_sync():
    m, reports, _ = make_meter(offset=None)
    m.on_turn_eos(1, 0.0)
    assert m.feed(LOUD) is None and m.armed and not reports
