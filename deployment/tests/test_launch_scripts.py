"""Launcher tests use fake runtimes and loopback HTTP, never DDS or a robot."""

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import pytest

from deployment.scripts import start_pico, start_robot


def test_dry_runs_do_not_connect_or_create_outputs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(start_robot, "check_redis", lambda *arguments: pytest.fail("Network access"))
    output_root = tmp_path / "not-created"
    assert start_robot.main(["--dry-run", "--output-root", str(output_root)]) == 0
    output = capsys.readouterr().out
    assert "--mode shadow" in output and "deployment.twin" in output
    assert not output_root.exists()
    assert start_pico.main(["--dry-run", "--human-height", "1.7"]) == 0
    output = capsys.readouterr().out
    assert "--human-height 1.7" in output and "--allow-remote-redis" in output
    assert "--ignore-sdk-timestamps" not in output


@pytest.mark.parametrize("height", ["0", "-1", "nan", "inf", "invalid"])
def test_invalid_height_cannot_launch_producer(height):
    with pytest.raises(SystemExit):
        start_pico.parse_arguments(["--human-height", height])


def test_pc_prompt_sets_library_path_and_replaces_wrapper(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("builtins.input", lambda prompt: "1.6")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/libraries")
    monkeypatch.setattr(start_pico.subprocess, "run", lambda *arguments, **keywords: calls.append(keywords))
    monkeypatch.setattr(start_pico.os, "chdir", lambda path: None)
    monkeypatch.setattr(start_pico.os, "execvpe", lambda executable, command, environment:
                        calls.append((command, environment)))
    arguments = start_pico.parse_arguments(["--python", sys.executable, "--wbc-root", str(tmp_path)])
    start_pico.run(arguments)
    command, environment = calls[-1]
    assert command[command.index("--human-height") + 1] == "1.6"
    assert calls[0]["timeout"] == 10
    assert environment["LD_LIBRARY_PATH"].endswith(":/existing/libraries")


@pytest.fixture
def fake_runtime(tmp_path):
    runtime = tmp_path / "fake python"
    runtime.write_text("#!" + sys.executable + "\n" + '''
import http.server
import json
from pathlib import Path
import signal
import sys
import time

if '-c' in sys.argv:
    raise SystemExit(0)  # Fake Redis precheck, no Redis started.

def argument(name):
    return sys.argv[sys.argv.index(name) + 1]

if argument('-m') == 'deployment.twin':
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            payload = json.dumps({'schema': 'supermimic.twin', 'render_fps': 15}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        def log_message(self, *arguments):
            pass
    server = http.server.HTTPServer(('127.0.0.1', int(argument('--http-port'))), Handler)
    try:
        server.serve_forever(poll_interval=0.05)
    except KeyboardInterrupt:
        print('FAKE_TWIN_CLEANUP', flush=True)
    finally:
        server.server_close()
else:
    print('FAKE_CONTROLLER_READY tty=' + str(sys.stdin.isatty()), flush=True)
    try:
        for line in sys.stdin:
            if line.strip() == 's':
                print('FAKE_STANDING_CONFIRMED', flush=True)
            if line.strip() == 'q':
                break
    except KeyboardInterrupt:
        print('FAKE_CONTROLLER_INTERRUPTED', flush=True)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        time.sleep(0.1)
        Path(argument('--metrics')).write_text(json.dumps({'fake': True}))
        print('FAKE_CONTROLLER_CLEANUP_DONE', flush=True)
''')
    runtime.chmod(0o755)
    return runtime


def wait_for_text(path, expected, process):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        if path.exists() and expected in path.read_text():
            return
        assert process.poll() is None, "Fake launcher exited early"
        time.sleep(0.02)
    pytest.fail("Fake runtime did not produce expected output: " + expected)


@pytest.mark.parametrize("stop_method", ["q", "SIGTERM", "SIGINT"])
def test_robot_launcher_preserves_terminal_logs_and_waits_for_cleanup(tmp_path, fake_runtime, stop_method):
    output_root = tmp_path / "run outputs"
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    master, terminal_input = os.openpty()
    launcher_log = tmp_path / "launcher.log"
    with launcher_log.open("wb") as output:
        process = subprocess.Popen(
            [sys.executable, str(Path(start_robot.__file__)), "--python", str(fake_runtime),
             "--http-host", "127.0.0.1", "--http-port", str(port),
             "--output-root", str(output_root)],
            cwd=tmp_path, stdin=terminal_input, stdout=output, stderr=subprocess.STDOUT,
        )
        os.close(terminal_input)
        try:
            wait_for_text(launcher_log, "FAKE_CONTROLLER_READY tty=True", process)
            os.write(master, b"s\n")
            wait_for_text(launcher_log, "FAKE_STANDING_CONFIRMED", process)
            if stop_method == "q":
                os.write(master, b"q\n")
            else:
                process.send_signal(getattr(signal, stop_method))
            assert process.wait(timeout=8) == 0
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                process.wait(timeout=8)
            os.close(master)
    run_directory, = output_root.iterdir()
    metadata = json.loads((run_directory / "launch.json").read_text())
    assert metadata["mode"] == "shadow" and not metadata["reused_twin"]
    assert metadata["sha256"]
    assert "FAKE_CONTROLLER_CLEANUP_DONE" in (run_directory / "controller.log").read_text()
    assert "FAKE_TWIN_CLEANUP" in (run_directory / "twin.log").read_text()
    assert json.loads((run_directory / "session.json").read_text()) == {"fake": True}
    with socket.socket() as listener:
        listener.settimeout(0.5)
        assert listener.connect_ex(("127.0.0.1", port)) != 0  # No listener; TIME_WAIT may remain.


def test_busy_http_port_does_not_start_controller_or_create_run(tmp_path, monkeypatch):
    monkeypatch.setattr(start_robot.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(start_robot, "check_redis", lambda *arguments: None)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        arguments = start_robot.parse_arguments([
            "--python", sys.executable, "--http-host", "127.0.0.1",
            "--http-port", str(listener.getsockname()[1]), "--output-root", str(tmp_path / "runs"),
        ])
        with pytest.raises(RuntimeError, match="reuse-twin"):
            start_robot.run(arguments)
    assert not (tmp_path / "runs").exists()


def test_failed_twin_startup_never_launches_controller(tmp_path, monkeypatch):
    from types import SimpleNamespace

    commands = []
    monkeypatch.setattr(start_robot.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(start_robot, "check_redis", lambda *arguments: None)

    def start_process(command, **keywords):
        commands.append(command)
        return SimpleNamespace(poll=lambda: 1)

    monkeypatch.setattr(start_robot.subprocess, "Popen", start_process)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    arguments = start_robot.parse_arguments([
        "--python", sys.executable, "--http-host", "127.0.0.1",
        "--http-port", str(port), "--output-root", str(tmp_path / "runs"),
    ])
    with pytest.raises(RuntimeError, match="Twin exited"):
        start_robot.run(arguments)
    assert len(commands) == 1 and "deployment.twin" in commands[0]
