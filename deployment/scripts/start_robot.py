#!/usr/bin/env python3
"""Start a read-only twin and an interactive foreground G1 controller."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request


REPOSITORY = Path(__file__).resolve().parents[2]


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("shadow", "teleop"), default="shadow")
    parser.add_argument("--interface", default="eth1")
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--policy", type=Path,
                        default=Path("checkpoints/1026_baseline_lafan/ckpt_020000.onnx"))
    parser.add_argument("--mjcf", type=Path, default=Path("data/g1_description/g1_29dof.xml"))
    parser.add_argument("--gains", type=Path, default=Path("deployment/config/g1_gains.json"))
    parser.add_argument("--python", type=Path, default=REPOSITORY / ".venv/bin/python")
    parser.add_argument("--channel", default="supermimic:pico")
    parser.add_argument("--redis-port", type=int, default=6379)
    parser.add_argument("--http-host", default="192.168.103.74")
    parser.add_argument("--http-port", type=int, default=8080)
    parser.add_argument("--output-root", type=Path, default=REPOSITORY.parent / "supermimic-runs")
    twin_options = parser.add_mutually_exclusive_group()
    twin_options.add_argument("--no-twin", action="store_true")
    twin_options.add_argument("--reuse-twin", action="store_true",
                              help="Explicitly reuse an existing twin at the HTTP address")
    parser.add_argument("--dry-run", action="store_true", help="Print commands only; no connections or files")
    arguments = parser.parse_args(argv)
    if not 0 <= arguments.domain <= 232:
        parser.error("--domain must be in 0..232")
    if not all(1 <= port <= 65535 for port in (arguments.redis_port, arguments.http_port)):
        parser.error("Redis and HTTP ports must be in 1..65535")
    return arguments


def repository_path(path):
    path = path.expanduser()
    return path if path.is_absolute() else REPOSITORY / path


def build_commands(arguments, output_directory):
    common = ["--interface", arguments.interface, "--domain", str(arguments.domain),
              "--mjcf", str(repository_path(arguments.mjcf)),
              "--gains", str(repository_path(arguments.gains)),
              "--channel", arguments.channel, "--redis-host", "127.0.0.1",
              "--redis-port", str(arguments.redis_port)]
    controller = [str(arguments.python), "-u", "-m", "deployment.teleop_g1",
                  "--mode", arguments.mode, "--policy", str(repository_path(arguments.policy)),
                  *common, "--record", str(output_directory / "session.npz"),
                  "--metrics", str(output_directory / "session.json")]
    twin = [str(arguments.python), "-u", "-m", "deployment.twin", *common,
            "--show-command", "--http-host", arguments.http_host,
            "--http-port", str(arguments.http_port), "--render-fps", "15",
            "--metrics", str(output_directory / "twin.json")]
    return controller, twin


def check_redis(arguments, environment):
    # Use the same interpreter/client as the controller, before any ownership request.
    check = """import sys
from deployment.streaming.protocol import connect_redis
client = connect_redis(port=int(sys.argv[1]))
try:
    if not client.ping():
        raise RuntimeError('Redis PING failed')
    if client.exists(sys.argv[2] + ':controller', sys.argv[2] + ':publisher'):
        raise RuntimeError('Channel already owned; inspect old processes, do not delete locks blindly')
finally:
    client.close()
"""
    subprocess.run([str(arguments.python), "-c", check, str(arguments.redis_port), arguments.channel],
                   cwd=REPOSITORY, env=environment, check=True, timeout=10)


def twin_url(arguments):
    host = "127.0.0.1" if arguments.http_host == "0.0.0.0" else arguments.http_host
    return "http://{}:{}/".format(host, arguments.http_port)


def wait_for_twin(arguments, process=None, timeout=30, cancelled=lambda: False):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cancelled():
            raise RuntimeError("Twin startup cancelled; controller was not started")
        if process is not None and process.poll() is not None:
            raise RuntimeError("Twin exited during startup; inspect twin.log")
        try:
            with opener.open(twin_url(arguments) + "status.json", timeout=1) as response:
                status = json.load(response)
            if (isinstance(status, dict) and status.get("schema") == "supermimic.twin"
                    and status.get("render_fps", 0) > 0):
                return
        except (OSError, ValueError, urllib.error.URLError):
            pass
        time.sleep(0.2)
    raise RuntimeError("Twin HTTP/render readiness failed; controller was not started")


def stop_owned_twin(process):
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        # Only this launcher's read-only twin may be forcibly terminated.
        process.kill()
        process.wait()


def run(arguments):
    arguments.python = repository_path(arguments.python)
    output_root = repository_path(arguments.output_root)
    preview_directory = output_root / "RUN_DIRECTORY"
    controller_command, twin_command = build_commands(arguments, preview_directory)
    if arguments.dry_run:
        print("Controller:", shlex.join(controller_command))
        print("Twin:", "disabled" if arguments.no_twin else
              "reuse existing" if arguments.reuse_twin else shlex.join(twin_command))
        print("Output root:", output_root)
        return 0

    if not sys.stdin.isatty():
        raise RuntimeError("Use an interactive terminal: controller requires s/q + Enter")
    for filename in (arguments.python, repository_path(arguments.policy),
                     repository_path(arguments.mjcf), repository_path(arguments.gains)):
        if not filename.is_file():
            raise RuntimeError("Required runtime file missing: " + str(filename))
    environment = dict(os.environ)
    environment.pop("CYCLONEDDS_URI", None)
    environment["MUJOCO_GL"] = "egl"
    check_redis(arguments, environment)
    if not arguments.no_twin:
        if arguments.reuse_twin:
            wait_for_twin(arguments, timeout=3)
        else:
            with socket.socket() as reservation:
                reservation.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    reservation.bind((arguments.http_host, arguments.http_port))
                except OSError as error:
                    raise RuntimeError("Twin address unavailable; inspect port/interface. "
                                       "Use --reuse-twin only for a known existing twin, "
                                       "or --no-twin to disable it") from error
    if not output_root.parent.is_dir():
        raise RuntimeError("Output root parent must exist: " + str(output_root.parent))
    output_root.mkdir(exist_ok=True)
    output_directory = Path(tempfile.mkdtemp(prefix=arguments.mode + "-", dir=str(output_root)))
    controller_command, twin_command = build_commands(arguments, output_directory)
    metadata = {"mode": arguments.mode, "repository": str(REPOSITORY),
                "controller_command": controller_command,
                "twin_command": None if arguments.no_twin or arguments.reuse_twin else twin_command,
                "reused_twin": arguments.reuse_twin, "started_at_unix": time.time()}
    metadata["sha256"] = {}
    for source in (repository_path(arguments.policy), repository_path(arguments.mjcf),
                   repository_path(arguments.gains), REPOSITORY / "deployment/robot/control.py",
                   REPOSITORY / "deployment/robot/lowcmd.py"):
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        metadata["sha256"][str(source)] = digest.hexdigest()
    (output_directory / "launch.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Output directory:", output_directory, flush=True)
    print("PREPARING -> STAND_HOLD: inspect support/pose, then s + Enter. q + Enter stops.", flush=True)
    if arguments.mode == "teleop":
        print("TELEOP: launching authorizes motor enable and fixed-pose motion BEFORE s/Pico A.", flush=True)

    twin_process = controller_process = None
    interrupt_requested = False
    forwarded = False

    def request_stop(signum, frame):
        nonlocal interrupt_requested, forwarded
        interrupt_requested = True
        # Children retain the terminal process group and stdin. Terminal Ctrl-C
        # also reaches the controller; forward at most once for direct signals.
        if controller_process is not None and controller_process.poll() is None and not forwarded:
            forwarded = True
            try:
                controller_process.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass

    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)}
    for signum in handlers:
        signal.signal(signum, request_stop)
    try:
        with (output_directory / "twin.log").open("xb") as twin_log:
            if not arguments.no_twin and not arguments.reuse_twin:
                twin_process = subprocess.Popen(twin_command, cwd=REPOSITORY, env=environment,
                                                stdin=subprocess.DEVNULL, stdout=twin_log,
                                                stderr=subprocess.STDOUT, start_new_session=True)
                wait_for_twin(arguments, twin_process, cancelled=lambda: interrupt_requested)
            if interrupt_requested:
                return 130
            if not arguments.no_twin:
                print("Twin:", twin_url(arguments), flush=True)
            with (output_directory / "controller.log").open("xb") as controller_log:
                controller_process = subprocess.Popen(controller_command, cwd=REPOSITORY,
                                                       env=environment, stdin=None,
                                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if interrupt_requested:
                    request_stop(signal.SIGINT, None)

                logging_errors = []

                def copy_output():
                    for line in iter(controller_process.stdout.readline, b""):
                        try:
                            controller_log.write(line)
                            controller_log.flush()
                        except OSError as error:
                            if not logging_errors:
                                logging_errors.append(str(error))
                                request_stop(signal.SIGTERM, None)
                        try:
                            sys.stdout.buffer.write(line)
                            sys.stdout.buffer.flush()
                        except (BrokenPipeError, OSError):
                            pass  # Preserve logging and wait for safe controller cleanup.

                log_thread = threading.Thread(target=copy_output, name="controller-log")
                try:
                    log_thread.start()
                except RuntimeError:
                    request_stop(signal.SIGINT, None)
                    # A pipe must still be drained if the logging thread failed to start.
                    controller_process.communicate()
                    raise
                try:
                    returncode = controller_process.wait()
                finally:
                    if controller_process.poll() is None:
                        request_stop(signal.SIGINT, None)
                        controller_process.wait()
                    log_thread.join()
                    controller_process.stdout.close()
                if logging_errors:
                    raise RuntimeError("Controller log failed: " + logging_errors[0])
                return returncode if returncode >= 0 else 128 - returncode
    finally:
        # Never close or kill the motor controller on a launcher timeout.
        if controller_process is not None and controller_process.poll() is None:
            request_stop(signal.SIGINT, None)
            controller_process.wait()
        try:
            stop_owned_twin(twin_process)
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)


def main(argv=None):
    try:
        return run(parse_arguments(argv))
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print("Robot launcher failed:", error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
