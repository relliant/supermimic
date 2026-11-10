"""Preflight reporting, early exits, and the --check CLI wiring."""

import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

from deployment.robot import preflight
from deployment.robot import lowstate
from deployment.robot import twin as twin_module
from deployment.robot import control as control_module

MJCF = "data/g1_description/g1_29dof.xml"
POLICY = "checkpoints/1026_baseline_lafan/ckpt_020000.onnx"


def test_format_report_aligns_statuses_and_reports_a_verdict():
    checks = [
        preflight.Check("alpha", preflight.OK, "fine"),
        preflight.Check("beta-longer", preflight.WARN, "meh"),
        preflight.Check("gamma", preflight.FAIL, "broken"),
    ]
    text = preflight.format_report(checks)
    text.encode("ascii")  # the report must survive any terminal
    lines = text.splitlines()
    assert lines[0].startswith("[OK  ]")
    assert lines[1].startswith("[WARN]")
    assert lines[2].startswith("[FAIL]")
    assert "broken" in lines[2]
    assert lines[-1] == "NOT READY (1 failure(s)); 1 warning(s)"


def test_warnings_do_not_block_and_failures_do():
    assert preflight.all_passed([preflight.Check("a", preflight.OK, "")]) is True
    assert preflight.all_passed([preflight.Check("a", preflight.WARN, "")]) is True
    assert preflight.all_passed([preflight.Check("a", preflight.FAIL, "")]) is False
    assert preflight.format_report([preflight.Check("a", preflight.OK, "")]).endswith(
        "READY; 0 warning(s)")


def test_missing_mjcf_returns_early_with_one_clear_failure():
    checks = preflight.run_preflight(mjcf="does/not/exist.xml", render=False)
    names = [check.name for check in checks]
    assert "mjcf" in names
    assert checks[names.index("mjcf")].status == preflight.FAIL
    # Nothing downstream of the model is worth reporting when the model is absent.
    assert "model" not in names
    assert preflight.all_passed(checks) is False


def test_missing_policy_is_a_failure_but_not_an_early_exit():
    assets = preflight._check_assets(
        __import__("pathlib").Path(MJCF), __import__("pathlib").Path("nope.onnx"))
    statuses = {check.name: check.status for check in assets}
    assert statuses["policy"] == preflight.FAIL
    assert statuses["mjcf"] == preflight.OK


def test_real_assets_pass_the_model_checks_without_rendering():
    checks = preflight.run_preflight(mjcf=MJCF, render=False)
    by_name = {check.name: check for check in checks}
    for name in ("platform", "mjcf", "meshes", "numpy", "torch", "mujoco",
                 "contract", "model", "PIL", "onnxruntime"):
        assert name in by_name, f"{name} check missing from the report"
        assert by_name[name].status == preflight.OK, by_name[name]
    assert by_name["render"].status == preflight.WARN
    assert "29 named joints" in by_name["contract"].detail


def test_a_black_frame_is_a_failure_not_a_pass(monkeypatch):
    monkeypatch.setattr(twin_module.KinematicTwin, "render",
                        lambda self, show_ghosts=True: np.zeros((24, 32, 3), np.uint8))
    checks = preflight._check_model_and_render(
        __import__("pathlib").Path(MJCF), render=True, width=32, height=24)
    by_name = {check.name: check for check in checks}
    assert by_name["render"].status == preflight.FAIL
    assert "black" in by_name["render"].detail


def test_a_render_exception_is_reported_verbatim(monkeypatch):
    def explode(self, show_ghosts=True):
        raise RuntimeError("Offscreen rendering is unavailable: no EGL device")

    monkeypatch.setattr(twin_module.KinematicTwin, "render", explode)
    checks = preflight._check_model_and_render(
        __import__("pathlib").Path(MJCF), render=True, width=32, height=24)
    by_name = {check.name: check for check in checks}
    assert by_name["render"].status == preflight.FAIL
    # The verbatim message is what the operator needs to pick a fallback.
    assert "no EGL device" in by_name["render"].detail
    assert by_name["model"].status == preflight.OK


def install_fake_dds(monkeypatch):
    """Make the DDS imports succeed so the CRC branch can be exercised."""
    cyclonedds = types.ModuleType("cyclonedds")
    domain = types.ModuleType("cyclonedds.domain")
    domain.DomainParticipant = object
    cyclonedds.domain = domain
    sdk = types.ModuleType("unitree_sdk2py")
    core = types.ModuleType("unitree_sdk2py.core")
    channel = types.ModuleType("unitree_sdk2py.core.channel")
    core.channel = channel
    sdk.core = core
    for name, module in (("cyclonedds", cyclonedds), ("cyclonedds.domain", domain),
                         ("unitree_sdk2py", sdk), ("unitree_sdk2py.core", core),
                         ("unitree_sdk2py.core.channel", channel)):
        monkeypatch.setitem(sys.modules, name, module)


def test_native_crc_is_ok_and_the_python_fallback_is_only_a_warning(monkeypatch):
    install_fake_dds(monkeypatch)
    monkeypatch.setattr(lowstate, "crc_backend", lambda: "unitree_sdk2py")
    native = {check.name: check for check in preflight._check_dds()}
    assert native["unitree_sdk2py"].status == preflight.OK
    assert "native" in native["unitree_sdk2py"].detail

    monkeypatch.setattr(lowstate, "crc_backend", lambda: "python")
    fallback = {check.name: check for check in preflight._check_dds()}
    assert fallback["unitree_sdk2py"].status == preflight.WARN
    assert "pip install -e" in fallback["unitree_sdk2py"].detail


def test_policy_check_reports_the_exported_shape():
    pytest.importorskip("onnxruntime")
    from pathlib import Path

    if not Path(POLICY).is_file():
        pytest.skip("exported ONNX policy is not present")
    checks = preflight._check_policy(Path(POLICY))
    assert checks[0].status == preflight.OK
    assert "H=" in checks[0].detail and "K=" in checks[0].detail
    assert "finite action" in checks[0].detail


def test_paper93_policy_preflight_is_transport_free(monkeypatch):
    from deployment.simulation import sim2sim
    from deployment.streaming import protocol

    class FakePaperPolicy:
        history_length = 5
        goal_frames = 3
        observation_schema = "paper93"
        observation_dim = 93

        def __init__(self, path, **kwargs):
            assert set(kwargs["allowed_schemas"]) == {"paper93", "legacy99"}

        def infer(self, history, goal):
            assert history.shape == (5, 93)
            assert goal.shape == (3 * 73,)
            return np.zeros(29, dtype=np.float32)

    def forbid_transport(*args, **kwargs):
        pytest.fail("paper93 preflight attempted transport access")

    monkeypatch.setattr(sim2sim, "OnnxPolicy", FakePaperPolicy)
    monkeypatch.setattr(protocol, "connect_redis", forbid_transport)
    monkeypatch.setattr(lowstate.LowStateMonitor, "attach", forbid_transport)
    monkeypatch.setattr(control_module, "take_ownership", forbid_transport)
    checks = preflight._check_policy(Path(POLICY))
    assert checks[0].status == preflight.OK
    assert "schema=paper93 obs=93 H=5 K=3" in checks[0].detail


@pytest.mark.parametrize("failure", ["runtime", "nonfinite", "shape"])
def test_policy_check_exercises_inference_and_rejects_bad_results(monkeypatch, failure):
    from deployment.simulation import sim2sim

    class FakePolicy:
        history_length = 2
        goal_frames = 4
        observation_schema = "legacy99"
        observation_dim = 99

        def __init__(self, path, **kwargs):
            pass

        def infer(self, history, goal):
            assert history.shape == (2, 99) and history.dtype == np.float32
            assert goal.shape == (4 * 73,) and goal.dtype == np.float32
            if failure == "runtime":
                raise RuntimeError("inference kernel unavailable")
            if failure == "nonfinite":
                return np.full(29, np.nan, dtype=np.float32)
            return np.zeros(28, dtype=np.float32)

    monkeypatch.setattr(sim2sim, "OnnxPolicy", FakePolicy)
    checks = preflight._check_policy(Path(POLICY))
    assert checks[0].status == preflight.FAIL
    expected = "inference kernel unavailable" if failure == "runtime" else "finite action values"
    assert expected in checks[0].detail


@pytest.mark.parametrize("profile, error", [
    ({"imu_frame": "pelvis"}, "lowstate_base_imu"),
    ({"kp": [1.0]}, "exactly 29"),
    ({"policy_sha256": "0" * 64}, "policy_sha256 mismatch"),
])
def test_gains_check_reports_invalid_profile_and_policy_pin(tmp_path, profile, error):
    profile_path = tmp_path / "gains.json"
    profile_path.write_text(json.dumps(profile))
    policy_path = tmp_path / "policy.onnx"
    policy_path.write_bytes(b"policy checksum fixture")
    check = preflight._check_gains(Path(MJCF), profile_path, policy_path)
    assert check.status == preflight.FAIL
    assert error in check.detail


@pytest.mark.parametrize("module", [twin_module, control_module])
def test_check_forwards_gains_without_connecting_transports(monkeypatch, module):
    def check_arguments(**arguments):
        assert Path(arguments["gains"]) == Path("deployment/config/g1_gains.json")
        assert Path(arguments["policy"]) == Path(POLICY)
        if module is twin_module:
            assert arguments["width"] == 960
            assert arguments["height"] == 540
        return [preflight.Check("stub", preflight.OK, "stub")]

    def forbid_connection(*arguments, **keywords):
        pytest.fail("Offline preflight attempted to connect a transport")

    from deployment.streaming import protocol

    monkeypatch.setattr(preflight, "run_preflight", check_arguments)
    monkeypatch.setattr(lowstate.LowStateMonitor, "attach", forbid_connection)
    monkeypatch.setattr(protocol, "connect_redis", forbid_connection)
    monkeypatch.setattr(control_module, "take_ownership", forbid_connection)
    assert module.main(["--check", "--policy", POLICY,
                        "--gains", "deployment/config/g1_gains.json"]) == 0


def test_twin_check_needs_no_interface_and_returns_success(monkeypatch):
    monkeypatch.setattr(preflight, "run_preflight",
                        lambda **kwargs: [preflight.Check("stub", preflight.OK, "stub")])
    # --check must not require --interface/--domain, which is what makes it usable
    # before the DDS domain is known.
    assert twin_module.main(["--check"]) == 0
    assert control_module.main(["--check"]) == 0


def test_check_exits_nonzero_when_a_check_fails(monkeypatch):
    monkeypatch.setattr(preflight, "run_preflight",
                        lambda **kwargs: [preflight.Check("stub", preflight.FAIL, "stub")])
    assert twin_module.main(["--check"]) == 1
    assert control_module.main(["--check"]) == 1


def test_the_running_twin_still_requires_an_explicit_binding(monkeypatch, capsys):
    monkeypatch.setattr(preflight, "run_preflight", lambda **kwargs: [])
    with pytest.raises(SystemExit) as failure:
        twin_module.main([])
    assert failure.value.code != 0
    assert "--interface and --domain are required" in capsys.readouterr().err


def test_the_running_controller_still_requires_binding_and_policy(monkeypatch, capsys):
    monkeypatch.setattr(preflight, "run_preflight", lambda **kwargs: [])
    with pytest.raises(SystemExit) as failure:
        control_module.main(["--interface", "eth1", "--domain", "7"])
    assert failure.value.code != 0
    assert "--policy are required" in capsys.readouterr().err
