"""Read-only DDS domain probe for the onboard G1 deployment.

``rt/lowstate`` is only visible on the DDS domain the stock controller uses, and
that value is not exposed in any SDK API. This tool subscribes and counts what it
receives, on one candidate domain per **child process**: the SDK's
``ChannelFactory`` caches its participant, so a second ``ChannelFactoryInitialize``
in the same process silently keeps the first domain and every later candidate
would be reported as a false positive.

The probe never creates a publisher, never sends a command and never requests
control ownership. It still runs against a live robot, so supervise it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

DEFAULT_INTERFACE = "eth1"
SETTLE_SECONDS = 1.5


def parse_domains(specification: str) -> list[int]:
    """Accept ``0-32``, ``7`` or a comma-separated mixture of both."""
    domains: list[int] = []
    for item in specification.split(","):
        token = item.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start, end = int(start_text), int(end_text)
            if end < start:
                raise ValueError(f"Invalid domain range: {token}")
            domains.extend(range(start, end + 1))
        else:
            domains.append(int(token))
    unique = sorted(set(domains))
    if not unique:
        raise ValueError("No candidate domains given")
    if unique[0] < 0 or unique[-1] > 232:
        raise ValueError("DDS domains must be within 0..232")
    return unique


def probe_process(interface: str, domain: int, seconds: float) -> dict:
    """Run inside one child process: subscribe, count, and report."""
    from deployment.robot.lowstate import LowStateMonitor

    monitor = LowStateMonitor()
    monitor.attach(domain, interface)
    started = time.monotonic()
    ticks: list[int] = []
    try:
        while time.monotonic() - started < seconds:
            snapshot = monitor.snapshot()
            if snapshot is not None and (not ticks or ticks[-1] != snapshot.tick):
                ticks.append(snapshot.tick)
            time.sleep(0.005)
    finally:
        monitor.close()
    counters = monitor.counters()
    span = max(1e-6, time.monotonic() - started)
    return {
        "domain": domain,
        "interface": interface,
        "seconds": span,
        "accepted": counters["accepted"],
        "messages": counters["messages"],
        "crc_failures": counters["crc_failures"],
        "non_pr_frames": counters["non_pr_frames"],
        "last_mode_machine": counters["last_mode_machine"],
        "rate_hz": counters["accepted"] / span,
        "monotonic_tick": _is_monotonic(ticks),
    }


def _is_monotonic(ticks: list[int]) -> bool:
    return all(later > earlier for earlier, later in zip(ticks, ticks[1:]))


def is_hit(report: dict) -> bool:
    """A hit needs a plausible stream rate and a non-decreasing tick counter."""
    return (report["accepted"] >= 50 and report["rate_hz"] >= 100.0
            and report["crc_failures"] == 0 and report["monotonic_tick"])


def run_child(interface: str, domain: int, seconds: float) -> dict:
    command = [sys.executable, "-m", "deployment.domain_probe",
               "--interface", interface, "--child-domain", str(domain),
               "--child-seconds", str(seconds)]
    environment = dict(os.environ)
    environment.pop("CYCLONEDDS_URI", None)  # an override would defeat explicit binding
    completed = subprocess.run(command, capture_output=True, text=True, env=environment,
                               timeout=seconds + 30, check=False)
    if completed.returncode != 0:
        return {"domain": domain, "error": (completed.stderr or completed.stdout).strip()[-2000:]}
    try:
        return json.loads(completed.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as error:
        return {"domain": domain, "error": f"Unparsable probe output: {error}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default=DEFAULT_INTERFACE,
                        help="Robot network interface carrying the stock controller traffic")
    parser.add_argument("--domains", default="0-32",
                        help="Candidate domains, e.g. '0-32' or '0,7,42'")
    parser.add_argument("--child-domain", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--child-seconds", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--seconds", type=float, default=SETTLE_SECONDS,
                        help="Observation window per candidate domain")
    parser.add_argument("--timeout", type=float, default=120.0)
    arguments = parser.parse_args(argv)

    if arguments.child_domain is not None:
        report = probe_process(arguments.interface, arguments.child_domain,
                               arguments.child_seconds or SETTLE_SECONDS)
        print(json.dumps(report))
        return 0

    if not math.isfinite(arguments.seconds) or arguments.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    try:
        candidates = parse_domains(arguments.domains)
    except ValueError as error:
        parser.error(str(error))

    if os.environ.get("CYCLONEDDS_URI"):
        print("Refusing to run: unset CYCLONEDDS_URI first", file=sys.stderr)
        return 2
    print(f"Probing {len(candidates)} domain(s) on {arguments.interface} "
          f"({arguments.seconds:.1f} s each). Read-only: subscriptions only.", flush=True)
    started = time.monotonic()
    hits: list[dict] = []
    try:
        for domain in candidates:
            if time.monotonic() - started > arguments.timeout:
                print(f"Stopping after {arguments.timeout:.0f} s; "
                      f"{len(candidates)} candidates were not all probed", flush=True)
                break
            report = run_child(arguments.interface, domain, arguments.seconds)
            if "error" in report:
                print(f"domain {domain}: error {report['error']}", flush=True)
                continue
            state = "HIT" if is_hit(report) else "no"
            print(f"domain {domain}: {state} accepted={report['accepted']} "
                  f"rate={report['rate_hz']:.1f}Hz crc_fail={report['crc_failures']} "
                  f"mode_machine={report['last_mode_machine']}", flush=True)
            if is_hit(report):
                hits.append(report)
    except KeyboardInterrupt:
        print("Probe interrupted", file=sys.stderr)
        return 130

    if not hits:
        print("No candidate domain produced a plausible rt/lowstate stream. "
              "Check that the robot is powered, the controller is running, and the "
              "interface is correct; cross-check with tcpdump for "
              "239.255.0.(domain+1) or discovery port 7400 + 250*domain.",
              file=sys.stderr)
        return 1
    print(json.dumps({"hits": hits}, indent=2))
    print(f"Verified candidates: {[hit['domain'] for hit in hits]}. "
          "Run the twin for 30 s on the chosen domain before teleoperation.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
