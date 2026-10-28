"""Cross-host freshness checks that never compare two machines' wall clocks.

The Pico producer runs on the operator PC and the controller runs on the robot's
onboard computer. Their wall clocks are not assumed to agree, so both helpers
below only compare timestamps that originate from a single host.

``ClockOffsetBaseline`` anchors the remote clock domain on the first packet of a
session. A later verdict of "stale" then means "no newer remote sample arrived
while local time moved", which is exactly the condition that must be detected,
and the unknown constant difference between the two clocks cancels out.

``HeartbeatFreshness`` requires a remote heartbeat counter to advance while the
local monotonic clock moves. The absolute value of the remote timestamp is never
compared against local time.
"""

from __future__ import annotations

import math
import time


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


class ClockOffsetBaseline:
    """Map local wall time into a remote host's clock domain, anchored per session.

    ``offset = local_time - remote_time`` is measured once, on the session's first
    packet, and reused for the rest of that session. Re-anchoring on every packet
    would hide a stalled source, so callers must anchor only on a new session.
    """

    def __init__(self) -> None:
        self._offset: float | None = None
        self.anchor_remote: float | None = None
        self.anchor_local: float | None = None
        self.anchors = 0

    @property
    def established(self) -> bool:
        return self._offset is not None

    @property
    def offset(self) -> float | None:
        return self._offset

    def observe(self, remote_time: float, *, local_time: float) -> float:
        """Anchor or re-anchor on a session's first packet; return the new offset."""
        remote = _finite(remote_time, "remote_time")
        local = _finite(local_time, "local_time")
        offset = local - remote
        self._offset = offset
        self.anchor_remote = remote
        self.anchor_local = local
        self.anchors += 1
        return offset

    def translate(self, local_time: float) -> float:
        """Return ``local_time`` expressed in the anchored remote clock domain.

        Total by design: callers use the result inside timeouts, where raising
        would turn a diagnostic edge case into a control interruption. Before the
        first anchor the value is returned unchanged.
        """
        if self._offset is None:
            return float(local_time)
        return float(local_time) - self._offset

    def reset(self) -> None:
        self._offset = None
        self.anchor_remote = None
        self.anchor_local = None

    def describe(self) -> dict:
        return {
            "established": self.established,
            "offset_seconds": self._offset,
            "anchors": self.anchors,
        }


class HeartbeatFreshness:
    """Accept a remote heartbeat only while its counter keeps advancing.

    Local progress is measured with ``time.monotonic()`` so a wall-clock step on
    either machine cannot make a frozen remote status look either fresh or stale.
    """

    def __init__(self, timeout: float = 2.0) -> None:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError("timeout must be a finite positive number of seconds")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number of seconds")
        self.timeout = float(timeout)
        self.last_value: float | None = None
        self.last_progress: float | None = None
        self.progresses = 0

    def observe(self, remote_value: float) -> bool:
        """Record one reading and report whether the heartbeat is still alive."""
        try:
            value = float(remote_value)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(value):
            return False
        now = time.monotonic()
        if self.last_value is None or value != self.last_value:
            self.last_value = value
            self.last_progress = now
            self.progresses += 1
            return True
        if self.last_progress is None:
            return False
        return now - self.last_progress <= self.timeout

    def reset(self) -> None:
        self.last_value = None
        self.last_progress = None

    def describe(self) -> dict:
        return {
            "timeout_seconds": self.timeout,
            "last_value": self.last_value,
            "progresses": self.progresses,
        }
