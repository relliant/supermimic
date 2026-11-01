#!/usr/bin/env python3
"""Launch the PC Pico producer against the current robot deployment."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys


REPOSITORY = Path(__file__).resolve().parents[2]


def positive_height(value):
    try:
        height = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Height must be in metres") from error
    if not math.isfinite(height) or height <= 0:
        raise argparse.ArgumentTypeError("Height must be finite and positive")
    return height


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human-height", type=positive_height,
                        help="Actual height in metres; prompt if omitted")
    parser.add_argument("--python", type=Path, default=REPOSITORY / ".venv/bin/python")
    parser.add_argument("--wbc-root", type=Path,
                        default=REPOSITORY.parent / "WholeBodyControl-PolicyTraining")
    parser.add_argument("--redis-host", default="192.168.103.74")
    parser.add_argument("--redis-port", type=int, default=6379)
    parser.add_argument("--channel", default="supermimic:pico")
    parser.add_argument("--dry-run", action="store_true", help="Print command only; no SDK or connections")
    arguments = parser.parse_args(argv)
    if not 1 <= arguments.redis_port <= 65535:
        parser.error("--redis-port must be in 1..65535")
    return arguments


def build_command(arguments, height):
    return [str(arguments.python), "-u", "-m", "deployment.teleop_pico",
            "--wbc-root", str(arguments.wbc_root), "--human-height", str(height),
            "--channel", arguments.channel, "--redis-host", arguments.redis_host,
            "--redis-port", str(arguments.redis_port), "--allow-remote-redis", "--run"]


def run(arguments):
    for name in ("python", "wbc_root"):
        path = getattr(arguments, name).expanduser()
        setattr(arguments, name, path if path.is_absolute() else REPOSITORY / path)
    height = arguments.human_height
    if height is None:
        height = positive_height(input("Measured human height in metres: ").strip())
    command = build_command(arguments, height)
    if arguments.dry_run:
        print(shlex.join(command))
        return 0
    if not arguments.python.is_file() or not arguments.wbc_root.is_dir():
        raise RuntimeError("Python interpreter or external WBC checkout is missing")
    environment = dict(os.environ)
    library_directory = str(REPOSITORY / "XRoboToolkit-PC-Service-Pybind/lib")
    existing_libraries = environment.get("LD_LIBRARY_PATH", "")
    environment["LD_LIBRARY_PATH"] = library_directory + (
        os.pathsep + existing_libraries if existing_libraries else "")
    check = """import sys
from deployment.streaming.protocol import connect_redis
client = connect_redis(sys.argv[1], int(sys.argv[2]), allow_remote=True)
try:
    if not client.ping():
        raise RuntimeError('Redis PING failed')
    if client.exists(sys.argv[3] + ':publisher'):
        raise RuntimeError('Another producer owns channel; inspect old process')
finally:
    client.close()
"""
    subprocess.run([str(arguments.python), "-c", check, arguments.redis_host,
                    str(arguments.redis_port), arguments.channel], cwd=REPOSITORY,
                   env=environment, check=True, timeout=10)
    print("PC Service and Pico body tracking must already be running.", flush=True)
    print("Wait for the robot controller's STANDING/input_ready; right A starts/pauses, left X exits.",
          flush=True)
    os.chdir(REPOSITORY)
    # Replace the wrapper: signals and SDK cleanup belong to the producer itself.
    os.execvpe(command[0], command, environment)


def main(argv=None):
    try:
        return run(parse_arguments(argv))
    except (OSError, RuntimeError, ValueError, argparse.ArgumentTypeError,
            EOFError, subprocess.SubprocessError) as error:
        print("Pico launcher failed:", error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
