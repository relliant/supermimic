"""Domain probe: candidate parsing, hit criteria, and process isolation."""

import json
import os
import sys
from types import SimpleNamespace

import pytest

from deployment import domain_probe


@pytest.mark.parametrize("specification,expected", [
    ("0-3", [0, 1, 2, 3]),
    ("7", [7]),
    ("0,42,7", [0, 7, 42]),
    ("0-1,5-6", [0, 1, 5, 6]),
    (" 3 , 3 ", [3]),
])
def test_candidate_domains_are_parsed_and_deduplicated(specification, expected):
    assert domain_probe.parse_domains(specification) == expected


@pytest.mark.parametrize("specification", ["", " , ", "5-2", "0-233", "-1", "abc"])
def test_invalid_candidate_specifications_are_refused(specification):
    with pytest.raises(ValueError):
        domain_probe.parse_domains(specification)


def report(**overrides):
    values = dict(domain=7, interface="eth1", seconds=1.5, accepted=750, messages=750,
                  crc_failures=0, non_pr_frames=0, last_mode_machine=5,
                  rate_hz=500.0, monotonic_tick=True)
    values.update(overrides)
    return values


def test_a_plausible_stream_is_a_hit():
    assert domain_probe.is_hit(report()) is True


@pytest.mark.parametrize("overrides", [
    {"accepted": 0, "rate_hz": 0.0},
    {"accepted": 10, "rate_hz": 20.0},          # too slow to be rt/lowstate
    {"crc_failures": 3},                        # wrong domain or wrong type
    {"monotonic_tick": False},                  # repeated/regressing ticks
])
def test_implausible_reports_are_not_hits(overrides):
    assert domain_probe.is_hit(report(**overrides)) is False


def test_ticks_must_strictly_increase():
    assert domain_probe._is_monotonic([1, 2, 3]) is True
    assert domain_probe._is_monotonic([1, 1, 3]) is False
    assert domain_probe._is_monotonic([3, 2]) is False
    assert domain_probe._is_monotonic([]) is True


def test_each_candidate_is_probed_in_a_separate_process(monkeypatch):
    """`ChannelFactory` caches its participant, so a shared process is a false positive."""
    commands = []

    def fake_run(command, **kwargs):
        commands.append((command, kwargs))
        domain = command[command.index("--child-domain") + 1]
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(report(domain=int(domain))) + "\n",
            stderr="",
        )

    monkeypatch.setattr(domain_probe.subprocess, "run", fake_run)
    assert domain_probe.main(["--interface", "eth1", "--domains", "5-6",
                              "--seconds", "0.01"]) == 0
    assert len(commands) == 2
    for command, options in commands:
        assert "-m" in command and "deployment.domain_probe" in command
        assert options["check"] is False
        assert "CYCLONEDDS_URI" not in options["env"]


def test_no_hit_exits_non_zero_with_a_troubleshooting_hint(monkeypatch, capsys):
    monkeypatch.setattr(domain_probe.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        returncode=0, stdout=json.dumps(report(accepted=0, rate_hz=0.0)) + "\n", stderr=""))
    assert domain_probe.main(["--domains", "9", "--seconds", "0.01"]) == 1
    assert "tcpdump" in capsys.readouterr().err


def test_a_cylonedds_override_is_refused_before_any_attempt(monkeypatch):
    monkeypatch.setenv("CYCLONEDDS_URI", "file:///tmp/override.xml")
    called = []
    monkeypatch.setattr(domain_probe.subprocess, "run",
                        lambda *args, **kwargs: called.append(args))
    assert domain_probe.main(["--domains", "7", "--seconds", "0.01"]) == 2
    assert called == []


def test_attach_rejects_a_cyclonedds_override(monkeypatch):
    """The monitor itself must refuse to run against a hijacked DDS configuration."""
    from deployment.robot.lowstate import LowStateMonitor

    monkeypatch.setenv("CYCLONEDDS_URI", "file:///tmp/override.xml")
    with pytest.raises(RuntimeError, match="CYCLONEDDS_URI"):
        LowStateMonitor().attach(0, "eth1")


@pytest.mark.parametrize("domain,interface", [(-1, "eth1"), (233, "eth1"), (0, ""),
                                             (True, "eth1")])
def test_attach_requires_an_explicit_valid_binding(monkeypatch, domain, interface):
    from deployment.robot.lowstate import LowStateMonitor

    monkeypatch.delenv("CYCLONEDDS_URI", raising=False)
    with pytest.raises(ValueError):
        LowStateMonitor().attach(domain, interface)
