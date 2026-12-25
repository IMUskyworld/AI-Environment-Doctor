"""Real-GPU integration tests (DEVELOPMENT.md §19, `pytest -m gpu`).

Every test auto-skips when the host has no usable NVIDIA GPU / driver. Tests that
install PyTorch also require `uv` and a reachable PyTorch wheel index.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from envdoctor.compat.engine import analyze, decide_overall
from envdoctor.config import EnvDoctorConfig
from envdoctor.domain.enums import CheckpointState, Overall, VerdictState
from envdoctor.paths import RunLayout, WorkLayout
from envdoctor.probe.machine import probe_machine
from envdoctor.probe.nvidia import assess_smi_outputs, find_smi, parse_smi_header, parse_smi_query_csv
from envdoctor.scan.scanner import scan_target
from envdoctor.subproc import run_command
from envdoctor.verify.planner import VerifyOptions, build_plan
from envdoctor.verify.runner import VerifyRunner, check_reachability

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


@pytest.fixture(scope="module")
def gpu_machine():
    profile = probe_machine()
    if not profile.gpu.present:
        pytest.skip(f"本机未检测到可用 NVIDIA GPU：{profile.gpu.reason}")
    return profile


@pytest.fixture(scope="module")
def uv_exe() -> str:
    uv = shutil.which("uv")
    if not uv:
        pytest.skip("未找到 uv（真实验证依赖 uv）")
    return uv


def test_real_smi_banner_and_query_parse(gpu_machine) -> None:
    smi = find_smi()
    assert smi is not None, "probe 找到了 GPU，但未能定位 nvidia-smi"
    header_res = run_command([smi], timeout_s=10.0)
    query_res = run_command(
        [smi, "--query-gpu=index,name,driver_version,memory.total,compute_cap", "--format=csv,noheader,nounits"],
        timeout_s=10.0,
    )
    assert header_res.ok and query_res.ok

    driver, max_cuda = parse_smi_header(header_res.stdout)
    assert driver is not None, f"未能从真实 banner 解析驱动版本：\n{header_res.stdout[:300]}"
    devices = parse_smi_query_csv(query_res.stdout)
    assert devices and devices[0].name

    info = assess_smi_outputs(query_res, header_res)
    assert info is not None and info.present
    assert info.driver_version == driver
    assert max_cuda is None or info.driver_max_cuda == max_cuda


def test_real_gpu_probe_reports_driver_and_matrix_verdict(gpu_machine, projects_dir: Path, tmp_path: Path) -> None:
    assert gpu_machine.gpu.driver_version, "真实 probe 未取到驱动版本（CSV / banner 均应提供）"
    assert gpu_machine.gpu.driver_max_cuda, "真实 probe 未取到驱动上报的 CUDA 版本上限"

    work = WorkLayout(tmp_path / ".envdoctor")
    scan = scan_target(str(projects_dir / "torch-cu121"), work=work)
    verdicts = analyze(scan, gpu_machine)
    by_id = {v.id: v for v in verdicts}
    if "driver_vs_cuda" in by_id:
        driver_verdict = by_id["driver_vs_cuda"]
        assert driver_verdict.state != VerdictState.UNKNOWN, driver_verdict.summary
        assert "未取到当前驱动版本" not in driver_verdict.summary


def test_torch_cu121_verifies_on_cuda_and_smoke_uses_target_cwd(
    gpu_machine, projects_dir: Path, tmp_path: Path, uv_exe: str
) -> None:
    target_dir = (projects_dir / "torch-cu121").resolve()
    work = WorkLayout(tmp_path / ".envdoctor")
    scan = scan_target(str(target_dir), work=work)
    plan = build_plan(
        scan,
        gpu_machine,
        VerifyOptions(timeout_s=1800.0),
        EnvDoctorConfig(),
    )
    assert plan.require_cuda is True
    primary_index = plan.primary_index or "https://download.pytorch.org/whl/cu121"
    if not check_reachability(primary_index, timeout_s=10.0):
        pytest.skip(f"安装源不可达：{primary_index}")

    # 冒烟命令同时验证：1) 在目标项目 cwd 下能找到 train.py；2) 内层双引号不被 cmd 拆坏。
    smoke_cmds = [
        'python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"',
        "python train.py",
    ]
    from dataclasses import replace

    plan = replace(plan, smoke_cmds=smoke_cmds)
    runner = VerifyRunner(run=RunLayout(tmp_path / "run-cuda-ok"), plan=plan, uv_path=uv_exe)
    result = runner.run_checks()
    states = {c.id: c.state for c in result.checkpoints}
    assert states["install"] == CheckpointState.PASS
    assert states["device"] == CheckpointState.PASS
    assert states["minimal-model"] == CheckpointState.PASS
    assert states["smoke-1"] == CheckpointState.PASS
    assert states["smoke-2"] == CheckpointState.PASS
    assert "device=cuda" in next(c.detail for c in result.checkpoints if c.id == "minimal-model")  # type: ignore[operator]
    assert "ok cuda" in (next(c.detail for c in result.checkpoints if c.id == "smoke-2") or "")
    assert result.env_dir is None  # cleaned up
    assert states["cleanup"] == CheckpointState.PASS

    overall, _ = decide_overall([], result.checkpoints)
    assert overall == Overall.RUNS


def test_cuda_masked_from_torch_hard_gpu_never_reports_runs(
    gpu_machine, projects_dir: Path, tmp_path: Path, uv_exe: str, monkeypatch
) -> None:
    """P0-1 regression on real hardware: probe sees GPU, but CUDA_VISIBLE_DEVICES=-1 hides it from torch."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    target_dir = (projects_dir / "torch-cu121").resolve()
    work = WorkLayout(tmp_path / ".envdoctor")
    scan = scan_target(str(target_dir), work=work)
    plan = build_plan(scan, gpu_machine, VerifyOptions(timeout_s=1800.0), EnvDoctorConfig())
    primary_index = plan.primary_index or "https://download.pytorch.org/whl/cu121"
    if not check_reachability(primary_index, timeout_s=10.0):
        pytest.skip(f"安装源不可达：{primary_index}")

    runner = VerifyRunner(run=RunLayout(tmp_path / "run-cuda-masked"), plan=plan, uv_path=uv_exe)
    result = runner.run_checks()
    states = {c.id: c.state for c in result.checkpoints}
    assert states["install"] == CheckpointState.PASS
    assert states["device"] == CheckpointState.FAIL
    overall, _ = decide_overall(analyze(scan, gpu_machine), result.checkpoints)
    assert overall != Overall.RUNS
