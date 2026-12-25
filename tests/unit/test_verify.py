from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from envdoctor.config import EnvDoctorConfig
from envdoctor.domain.enums import CheckpointState
from envdoctor.domain.models import Dependency, Interpreter
from envdoctor.paths import RunLayout, WorkLayout
from envdoctor.scan.scanner import scan_target
from envdoctor.subproc import CommandResult
from envdoctor.verify.planner import (
    VerifyOptions,
    build_plan,
    choose_interpreter,
    requirement_lines_from_deps,
)
from envdoctor.verify.runner import (
    VerifyRunner,
    check_reachability,
    user_env_fingerprint,
    venv_python_path,
)
from support import make_profile

UV = "C:/fake/uv.exe"


def _scan_fixture(projects_dir: Path, tmp_path: Path, name: str):
    work = WorkLayout(tmp_path / ".envdoctor")
    return scan_target(str(projects_dir / name), work=work)


# --- planner ------------------------------------------------------------------


def test_choose_interpreter_requested() -> None:
    from support import make_scan

    scan = make_scan([])
    profile = make_profile(interpreters=("3.11.9", "3.12.4"))
    chosen, reason = choose_interpreter(scan, profile, "3.12")
    assert chosen is not None
    assert chosen.version == "3.12.4"
    assert "命中" in reason

    missing, reason = choose_interpreter(scan, profile, "3.10")
    assert missing is None
    assert "未找到版本为 3.10" in reason


def test_choose_interpreter_respects_requires_python() -> None:
    from support import make_scan

    scan = make_scan([], python_requires=">=3.12")
    profile = make_profile(interpreters=("3.11.9", "3.12.4"))
    chosen, reason = choose_interpreter(scan, profile, None)
    assert chosen is not None
    assert chosen.version == "3.12.4"

    unsatisfiable, reason = choose_interpreter(make_scan([], python_requires="==3.10.*"), profile, None)
    assert unsatisfiable is None
    assert "--python" in reason


def test_requirement_lines_merge_and_filter() -> None:
    deps = [
        Dependency(name="torch", specifier=None, source="a", group="default"),
        Dependency(name="torch", specifier="==2.4.1", source="b", group="default"),
        Dependency(name="numpy", specifier=">=1.26", source="a", group="default"),
        Dependency(name="pytorch-cuda", specifier="==12.1", source="c", group="conda"),
        Dependency(name="pytest", specifier=">=8", source="d", group="dev"),
        Dependency(name="requests", specifier=None, extras=["socks"], marker="python_version >= '3.10'", source="a"),
    ]
    lines, skipped = requirement_lines_from_deps(deps)
    assert "torch==2.4.1" in lines  # pinned variant wins
    assert "numpy>=1.26" in lines
    assert all("pytorch-cuda" not in line for line in lines)
    assert "requests[socks] ; python_version >= '3.10'" in lines
    assert skipped == ["dev"]


def test_build_plan_index_priority(projects_dir: Path, tmp_path: Path) -> None:
    scan = _scan_fixture(projects_dir, tmp_path, "torch-cu121")
    config = EnvDoctorConfig()
    config.defaults.index_url = "https://config.example/simple"
    options = VerifyOptions(index_url="https://flag.example/simple", extra_index_urls=["https://extra.example/simple"])
    plan = build_plan(scan, make_profile(), options, config)
    assert plan.primary_index == "https://flag.example/simple"
    assert "https://download.pytorch.org/whl/cu121" in plan.extra_indexes
    assert "https://config.example/simple" in plan.extra_indexes
    assert "https://extra.example/simple" in plan.extra_indexes
    assert plan.installable
    assert [name for name, _module in plan.ml_modules] == ["torch", "torchvision"]


def test_build_plan_without_flags_uses_project_index(projects_dir: Path, tmp_path: Path) -> None:
    scan = _scan_fixture(projects_dir, tmp_path, "torch-cu121")
    plan = build_plan(scan, make_profile(), VerifyOptions(), EnvDoctorConfig())
    assert plan.primary_index == "https://download.pytorch.org/whl/cu121"
    assert plan.extra_indexes == []


# --- runner -------------------------------------------------------------------


class FakeChild:
    """A fake subprocess layer for VerifyRunner: patterns, not real processes."""

    def __init__(
        self,
        *,
        fail_install: bool = False,
        fail_venv: bool = False,
        cuda_available: bool = True,
        minimal_device: str = "cuda",
    ) -> None:
        self.calls: list[list[str]] = []
        self.smoke_cwds: list[str | None] = []
        self.fail_install = fail_install
        self.fail_venv = fail_venv
        self.cuda_available = cuda_available
        self.minimal_device = minimal_device
        self.venv_dirs: list[str] = []

    def __call__(self, argv, *, timeout_s=30.0, cwd=None, env_extra=None, stdin_data=None):
        if isinstance(argv, str):
            self.calls.append([argv])
            self.smoke_cwds.append(cwd)
            return CommandResult(argv=[argv], returncode=0, stdout="ok", seconds=0.01)
        self.calls.append(list(argv))
        if len(argv) >= 2 and argv[1] == "venv":
            env_dir = argv[-1]
            self.venv_dirs.append(env_dir)
            if self.fail_venv:
                return CommandResult(argv=argv, returncode=1, stderr="venv creation failed", seconds=0.01)
            scripts = Path(env_dir) / "Scripts"
            scripts.mkdir(parents=True, exist_ok=True)
            (scripts / "python.exe").write_text("", encoding="utf-8")
            return CommandResult(argv=argv, returncode=0, seconds=0.01)
        if len(argv) >= 2 and argv[1] == "pip":
            if self.fail_install:
                return CommandResult(
                    argv=argv, returncode=1, stderr="ERROR: No matching distribution found", seconds=0.02
                )
            return CommandResult(argv=argv, returncode=0, stderr="Installed 3 packages", seconds=0.02)
        if len(argv) >= 2 and argv[1] == "-c":
            return CommandResult(argv=argv, returncode=0, stdout="1.2.3\n", seconds=0.01)
        if argv and str(argv[-1]).endswith("-script.py"):
            if "device" in str(argv[-1]):
                payload = {
                    "python": "3.11.9",
                    "torch": "2.4.1+cu121",
                    "torch_cuda": "12.1",
                    "cuda_available": self.cuda_available,
                }
            else:
                payload = {"torch": {"ok": True, "device": self.minimal_device}}
            return CommandResult(argv=argv, returncode=0, stdout=json.dumps(payload), seconds=0.01)
        if argv and argv[0] in {"cmd", "sh"}:
            self.smoke_cwds.append(cwd)
            return CommandResult(argv=argv, returncode=0, stdout="ok", seconds=0.01)
        return CommandResult(argv=argv, returncode=0, seconds=0.01)


def _plan(projects_dir: Path, tmp_path: Path, name: str = "tiny-ml", **options_kwargs):
    scan = _scan_fixture(projects_dir, tmp_path, name)
    options = VerifyOptions(**options_kwargs)
    return build_plan(scan, make_profile(), options, EnvDoctorConfig())


def _runner(tmp_path: Path, plan, child: FakeChild, **kwargs) -> VerifyRunner:
    return VerifyRunner(
        run=RunLayout(tmp_path / "run"),
        plan=plan,
        uv_path=kwargs.pop("uv_path", UV),
        runner=child,
        reachability=kwargs.pop("reachability", lambda url, **kw: True),
        echo=kwargs.pop("echo", None),
    )


def test_runner_happy_path_cleans_up(projects_dir: Path, tmp_path: Path) -> None:
    plan = _plan(projects_dir, tmp_path, smoke_cmds=["echo hello"])
    child = FakeChild()
    result = _runner(tmp_path, plan, child).run_checks()
    states = {checkpoint.id: checkpoint.state for checkpoint in result.checkpoints}
    assert states["venv"] == CheckpointState.PASS
    assert states["install"] == CheckpointState.PASS
    assert states["imports"] == CheckpointState.PASS
    assert states["device"] == CheckpointState.PASS
    assert states["minimal-model"] == CheckpointState.SKIP  # no torch/tf/jax in tiny-ml
    assert states["smoke-1"] == CheckpointState.PASS
    assert states["user-env-unchanged"] == CheckpointState.PASS
    assert result.env_dir is None  # cleaned up by default
    assert child.venv_dirs and not Path(child.venv_dirs[0]).exists()
    requirements = Path(result.requirements_path or "").read_text(encoding="utf-8")
    assert "scikit-learn" in requirements


def test_runner_keep_env_preserves_directory(projects_dir: Path, tmp_path: Path) -> None:
    plan = _plan(projects_dir, tmp_path, keep_env=True)
    child = FakeChild()
    result = _runner(tmp_path, plan, child).run_checks()
    assert result.env_dir is not None
    assert Path(result.env_dir).exists()
    shutil.rmtree(result.env_dir, ignore_errors=True)


def test_runner_uv_missing(projects_dir: Path, tmp_path: Path) -> None:
    plan = _plan(projects_dir, tmp_path)
    result = _runner(tmp_path, plan, FakeChild(), uv_path=None).run_checks()
    assert result.note is not None and "uv" in result.note
    assert [checkpoint.state for checkpoint in result.checkpoints] == [CheckpointState.SKIP]


def test_runner_no_interpreter_note(projects_dir: Path, tmp_path: Path) -> None:
    scan = _scan_fixture(projects_dir, tmp_path, "tiny-ml")
    plan = build_plan(scan, make_profile(interpreters=()), VerifyOptions(), EnvDoctorConfig())
    result = _runner(tmp_path, plan, FakeChild()).run_checks()
    assert result.note is not None
    assert result.checkpoints == []


def test_runner_unreachable_index_skips_install(projects_dir: Path, tmp_path: Path) -> None:
    plan = _plan(projects_dir, tmp_path, index_url="https://blocked.example/simple")
    result = _runner(tmp_path, plan, FakeChild(), reachability=lambda url, **kw: False).run_checks()
    states = {checkpoint.id: checkpoint.state for checkpoint in result.checkpoints}
    assert states["venv"] == CheckpointState.PASS
    assert states["install"] == CheckpointState.SKIP
    assert states["user-env-unchanged"] == CheckpointState.PASS


def test_runner_install_failure_stops_chain(projects_dir: Path, tmp_path: Path) -> None:
    plan = _plan(projects_dir, tmp_path)
    result = _runner(tmp_path, plan, FakeChild(fail_install=True)).run_checks()
    states = {checkpoint.id: checkpoint.state for checkpoint in result.checkpoints}
    assert states["install"] == CheckpointState.FAIL
    assert "imports" not in states
    assert "device" not in states
    assert states["user-env-unchanged"] == CheckpointState.PASS


def test_runner_venv_failure(projects_dir: Path, tmp_path: Path) -> None:
    plan = _plan(projects_dir, tmp_path)
    result = _runner(tmp_path, plan, FakeChild(fail_venv=True)).run_checks()
    states = {checkpoint.id: checkpoint.state for checkpoint in result.checkpoints}
    assert states["venv"] == CheckpointState.FAIL
    assert "install" not in states


def test_runner_no_installable_deps(tmp_path: Path) -> None:
    from support import make_scan

    scan = make_scan([])
    plan = build_plan(scan, make_profile(), VerifyOptions(), EnvDoctorConfig())
    result = _runner(tmp_path, plan, FakeChild()).run_checks()
    assert result.note is not None
    assert plan.installable is False


def test_cuda_hard_plan_rejects_cpu_fallback(projects_dir: Path, tmp_path: Path) -> None:
    from envdoctor.compat.engine import decide_overall

    plan = _plan(projects_dir, tmp_path, "torch-cu121")
    assert plan.require_cuda is True
    assert plan.gpu_strength.value == "hard"
    assert plan.project_root == str((projects_dir / "torch-cu121").resolve())

    # Simulate CUDA_VISIBLE_DEVICES=-1: torch imports, CUDA reports False, model runs on CPU.
    child = FakeChild(cuda_available=False, minimal_device="cpu")
    result = _runner(tmp_path, plan, child).run_checks()
    states = {checkpoint.id: checkpoint.state for checkpoint in result.checkpoints}
    assert states["install"] == CheckpointState.PASS
    assert states["device"] == CheckpointState.FAIL
    assert states["minimal-model"] == CheckpointState.FAIL
    overall, reason = decide_overall([], result.checkpoints)
    assert overall.value == "cannot_run"
    assert "设备检查" in reason


def test_cuda_hard_plan_accepts_real_cuda(projects_dir: Path, tmp_path: Path) -> None:
    from envdoctor.compat.engine import decide_overall

    plan = _plan(projects_dir, tmp_path, "torch-cu121")
    result = _runner(tmp_path, plan, FakeChild(cuda_available=True, minimal_device="cuda")).run_checks()
    overall, _ = decide_overall([], result.checkpoints)
    assert overall.value == "runs"


def test_soft_gpu_plan_allows_cpu_fallback(tmp_path: Path) -> None:
    from envdoctor.domain.enums import RequirementStrength
    from support import make_scan

    scan = make_scan(
        [Dependency(name="torch", specifier=None, source="requirements.txt")],
        strength=RequirementStrength.SOFT,
    )
    plan = build_plan(scan, make_profile(), VerifyOptions(), EnvDoctorConfig())
    assert plan.require_cuda is False
    plan.ml_modules.append(("torch", "torch"))
    runner = _runner(tmp_path, plan, FakeChild(cuda_available=False, minimal_device="cpu"))
    device_result = runner._run_device(str(tmp_path))
    model_result = runner._run_minimal_model(str(tmp_path))
    assert device_result.state == CheckpointState.PASS
    assert model_result.state == CheckpointState.PASS


def test_smoke_runs_in_project_root_and_preserves_quotes(projects_dir: Path, tmp_path: Path) -> None:
    import os

    if os.name != "nt":
        import pytest

        pytest.skip("Windows cmd quoting test")
    from envdoctor.subproc import run_command

    target_dir = projects_dir / "torch-cu121"
    plan = _plan(projects_dir, tmp_path, "torch-cu121", smoke_cmds=['python -c "import os; print(os.getcwd())"'])
    runner = VerifyRunner(
        run=RunLayout(tmp_path / "run-smoke"),
        plan=plan,
        uv_path=UV,
        runner=run_command,
    )
    cp1 = runner._run_smoke(str(tmp_path), 1, 'python -c "import os; print(os.getcwd())"')
    assert cp1.state == CheckpointState.PASS, cp1.detail
    assert str(target_dir.resolve()).lower() in (cp1.detail or "").lower()

    cp2 = runner._run_smoke(str(tmp_path), 2, 'python -c "import sys; print(sys.argv[1])" "hello world" && echo done')
    assert cp2.state == CheckpointState.PASS, cp2.detail

    marker = tmp_path / "smoke-redirect.txt"
    cp3 = runner._run_smoke(str(tmp_path), 3, f'python -c "print(123)" > "{marker}"')
    assert cp3.state == CheckpointState.PASS, cp3.detail
    assert marker.read_text(encoding="utf-8").strip() == "123"


def test_smoke_uses_target_cwd_with_fake_runner(projects_dir: Path, tmp_path: Path) -> None:
    plan = _plan(projects_dir, tmp_path, "torch-cu121", smoke_cmds=["python train.py"])
    child = FakeChild()
    result = _runner(tmp_path, plan, child).run_checks()
    assert child.smoke_cwds == [str((projects_dir / "torch-cu121").resolve())]
    assert {c.id: c.state for c in result.checkpoints}["smoke-1"] == CheckpointState.PASS


# --- helpers ------------------------------------------------------------------


def test_user_env_fingerprint_stable() -> None:
    first = user_env_fingerprint()
    assert first == user_env_fingerprint()
    assert len(first) == 16


def test_venv_python_path(tmp_path: Path) -> None:
    env = tmp_path / "env"
    (env / "Scripts").mkdir(parents=True)
    (env / "Scripts" / "python.exe").write_text("", encoding="utf-8")
    assert venv_python_path(str(env)).endswith("python.exe")
    other = tmp_path / "other"
    (other / "bin").mkdir(parents=True)
    assert venv_python_path(str(other)).endswith(str(Path("bin") / "python"))


def test_check_reachability_refused_port() -> None:
    assert check_reachability("http://127.0.0.1:1/simple", timeout_s=1.0) is False


def test_interpreter_dataclass_roundtrip() -> None:
    interpreter = Interpreter(version="3.11.9", path=sys.executable, source="current")
    assert interpreter.version == "3.11.9"
