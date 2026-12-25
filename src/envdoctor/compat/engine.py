"""Compatibility analysis engine (DEVELOPMENT.md §11).

Deterministic, evidence-backed verdicts: built-in checks for the facts every
project has (Python / GPU / driver), plus a small source-backed rule library for
ecosystem pitfalls. Missing data yields ``unknown``, never a guess.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from envdoctor.compat.knowledge import (
    CudaMatrix,
    load_matrix,
    load_package_cuda_requirements,
    load_rules,
    platform_family,
)
from envdoctor.domain.enums import (
    Aspect,
    CheckpointState,
    Confidence,
    Overall,
    RequirementStrength,
    Severity,
    VerdictState,
)
from envdoctor.domain.models import Checkpoint, Dependency, Evidence, Fix, MachineProfile, ScanResult, Verdict
from envdoctor.i18n import L, is_english

REQUIRED_CHECKPOINTS = {"venv", "install"}

SEVERITY_TO_STATE: dict[Severity, VerdictState] = {
    Severity.BLOCKER: VerdictState.BLOCKED,
    Severity.WARNING: VerdictState.WARN,
    Severity.INFO: VerdictState.WARN,
}

_PY_VERSION_RE = re.compile(r"(\d+\.\d+)")


@dataclass
class AnalysisContext:
    dependencies: list[Dependency]
    platform: str
    gpu_present: bool
    driver_version: str | None
    requested_cuda: str | None
    interpreter_versions: list[str]
    file_names: set[str]

    def has_lib(self, name: str) -> bool:
        lowered = name.lower()
        return any(dep.name.lower() == lowered for dep in self.dependencies)

    def specifiers_for(self, name: str) -> list[str]:
        lowered = name.lower()
        return [dep.specifier for dep in self.dependencies if dep.name.lower() == lowered and dep.specifier]

    def may_install_at_or_above(self, name: str, version: str) -> bool:
        """Could the resolver pick a version >= ``version``? Unpinned ⇒ yes."""
        return _may_install_at_or_above(self.specifiers_for(name), version)

    def requires_at_least(self, name: str, version: str) -> bool:
        """Is a version >= ``version`` guaranteed by the declared specifiers?"""
        return _requires_at_least(self.specifiers_for(name), version)

    def pinned_below(self, name: str, version: str) -> bool:
        """Is a version < ``version`` guaranteed by the declared specifiers?"""
        return _pinned_below(self.specifiers_for(name), version)


def build_context(scan: ScanResult, probe: MachineProfile) -> AnalysisContext:
    versions: list[str] = []
    for item in probe.interpreters:
        if item.version not in versions:
            versions.append(item.version)
    if probe.python.version not in versions:
        versions.append(probe.python.version)
    return AnalysisContext(
        dependencies=scan.dependencies,
        platform=probe.os.name,
        gpu_present=probe.gpu.present,
        driver_version=probe.gpu.driver_version,
        requested_cuda=scan.cuda.requested_runtime,
        interpreter_versions=versions,
        file_names={item.path for item in scan.dependency_files},
    )


# --- version helpers ----------------------------------------------------------


def _version_ge(left: str, right: str) -> bool:
    try:
        return Version(left) >= Version(right)
    except InvalidVersion:
        return False


def _cuda_tuple(value: str) -> tuple[int, int]:
    parts = value.split(".")
    major = int(parts[0]) if parts and parts[0].isdigit() else 0
    minor = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    return major, minor


def _cuda_ge(left: str, right: str) -> bool:
    return _cuda_tuple(left) >= _cuda_tuple(right)


def _specifier_blocks_below(spec: Any, threshold: Version) -> bool:
    """True when this single specifier guarantees versions >= threshold."""
    if spec.operator in {">=", ">"}:
        try:
            return Version(spec.version) >= threshold
        except InvalidVersion:
            return False
    if spec.operator == "==" and ".*" not in spec.version:
        try:
            return Version(spec.version) >= threshold
        except InvalidVersion:
            return False
    return False


def _specifier_blocks_at_or_above(spec: Any, threshold: Version) -> bool:
    """True when this single specifier guarantees versions < threshold."""
    try:
        version = Version(spec.version.rstrip(".*"))
    except InvalidVersion:
        return False
    if spec.operator == "<":
        return version <= threshold
    if spec.operator == "<=":
        return version < threshold
    if spec.operator == "==" and ".*" not in spec.version:
        return version < threshold
    return False


def _may_install_below(specifiers: list[str], threshold: str) -> bool:
    if not specifiers:
        return True
    threshold_version = Version(threshold)
    for specifier in specifiers:
        try:
            spec_set = SpecifierSet(specifier)
        except InvalidSpecifier:
            return True
        if not any(_specifier_blocks_below(spec, threshold_version) for spec in spec_set):
            return True
    return False


def _may_install_at_or_above(specifiers: list[str], threshold: str) -> bool:
    if not specifiers:
        return True
    threshold_version = Version(threshold)
    for specifier in specifiers:
        try:
            spec_set = SpecifierSet(specifier)
        except InvalidSpecifier:
            return True
        if not any(_specifier_blocks_at_or_above(spec, threshold_version) for spec in spec_set):
            return True
    return False


def _pinned_below(specifiers: list[str], threshold: str) -> bool:
    """True when the specifiers *guarantee* a version strictly below the threshold.

    An unpinned dependency is **not** pinned below anything: it may resolve to
    any version, so this stays ``False`` (the opposite of
    :func:`_may_install_below`, which is the "unknown → assume risky" reading).
    """
    if not specifiers:
        return False
    threshold_version = Version(threshold)
    for specifier in specifiers:
        try:
            spec_set = SpecifierSet(specifier)
        except InvalidSpecifier:
            return False
        if not any(_specifier_blocks_at_or_above(spec, threshold_version) for spec in spec_set):
            return False
    return True


def _requires_at_least(specifiers: list[str], threshold: str) -> bool:
    """True when the specifiers *guarantee* a version at or above the threshold."""
    if not specifiers:
        return False
    threshold_version = Version(threshold)
    for specifier in specifiers:
        try:
            spec_set = SpecifierSet(specifier)
        except InvalidSpecifier:
            return False
        if not any(_specifier_blocks_below(spec, threshold_version) for spec in spec_set):
            return False
    return True


def _suggest_python(requires: str) -> str:
    if match := _PY_VERSION_RE.search(requires):
        return match.group(1)
    return "3.12"


def _platform_matches(actual: str, expected: str) -> bool:
    return platform_family(actual) == platform_family(expected)


# --- condition DSL ------------------------------------------------------------


def evaluate_condition(condition: dict[str, Any], ctx: AnalysisContext) -> bool:
    if "all" in condition:
        return all(evaluate_condition(item, ctx) for item in condition["all"])
    if "any" in condition:
        return any(evaluate_condition(item, ctx) for item in condition["any"])
    if "not" in condition:
        return not evaluate_condition(condition["not"], ctx)
    kind = condition.get("kind")
    if kind == "lib_present":
        return ctx.has_lib(str(condition["name"]))
    if kind == "lib_may_install_below":
        return _may_install_below(ctx.specifiers_for(str(condition["name"])), str(condition["version"]))
    if kind == "lib_may_install_at_or_above":
        return _may_install_at_or_above(ctx.specifiers_for(str(condition["name"])), str(condition["version"]))
    if kind == "lib_pinned_below":
        return _pinned_below(ctx.specifiers_for(str(condition["name"])), str(condition["version"]))
    if kind == "lib_requires_at_least":
        return _requires_at_least(ctx.specifiers_for(str(condition["name"])), str(condition["version"]))
    if kind == "os":
        return _platform_matches(ctx.platform, str(condition["name"]))
    if kind == "gpu_present":
        return ctx.gpu_present is bool(condition["value"])
    if kind == "driver_lt":
        return not _version_ge(ctx.driver_version or "0", str(condition["version"]))
    if kind == "cuda_runtime_ge":
        return ctx.requested_cuda is not None and _cuda_ge(ctx.requested_cuda, str(condition["version"]))
    if kind == "python_available_lt":
        threshold = Version(str(condition["version"]))
        return all(Version(v) < threshold for v in ctx.interpreter_versions)
    if kind == "file_present":
        return str(condition["name"]) in ctx.file_names
    return False  # unknown condition kinds never fire (fail closed)


# --- built-in verdicts --------------------------------------------------------


def python_verdict(scan: ScanResult, probe: MachineProfile, ctx: AnalysisContext, matrix: CudaMatrix) -> list[Verdict]:
    del probe, matrix
    requires = scan.python.requires
    if not requires:
        return [
            Verdict(
                id="python_available",
                aspect=Aspect.PYTHON,
                state=VerdictState.NOT_APPLICABLE,
                title=L("未声明 Python 版本要求", "No Python version requirement declared"),
                summary=L(
                    "项目未声明 requires-python，跳过 Python 版本匹配",
                    "Project declares no requires-python; skipping Python version matching",
                ),
                evidence=[
                    Evidence(
                        kind="scan",
                        detail=L(
                            "未发现 requires-python / python_requires / environment.yml python 等约束",
                            "No requires-python / python_requires / environment.yml python constraint found",
                        ),
                    )
                ],
            )
        ]
    try:
        spec = SpecifierSet(requires)
    except InvalidSpecifier:
        return [
            Verdict(
                id="python_available",
                aspect=Aspect.PYTHON,
                state=VerdictState.UNKNOWN,
                title=L("无法解析 Python 约束", "Cannot parse Python constraint"),
                summary=L(
                    f"requires-python「{requires}」不是有效的 PEP 440 说明符",
                    f'requires-python "{requires}" is not a valid PEP 440 specifier',
                ),
                evidence=[Evidence(kind="scan", detail=f"{scan.python.source}: {requires}")],
                confidence=Confidence.MEDIUM,
            )
        ]
    matching = [version for version in ctx.interpreter_versions if spec.contains(version, prereleases=True)]
    evidence = [
        Evidence(kind="scan", detail=f"{scan.python.source}: {requires}"),
        Evidence(
            kind="probe",
            detail=L(
                f"已发现解释器：{', '.join(ctx.interpreter_versions) or '（无）'}",
                f"Interpreters found: {', '.join(ctx.interpreter_versions) or '(none)'}",
            ),
        ),
    ]
    if matching:
        return [
            Verdict(
                id="python_available",
                aspect=Aspect.PYTHON,
                state=VerdictState.OK,
                title=L("Python 版本满足要求", "Python version satisfies the requirement"),
                summary=L(
                    f"要求 {requires}，可用：{', '.join(matching)}",
                    f"Requires {requires}; available: {', '.join(matching)}",
                ),
                evidence=evidence,
            )
        ]
    suggestion = _suggest_python(requires)
    return [
        Verdict(
            id="python_available",
            aspect=Aspect.PYTHON,
            state=VerdictState.BLOCKED,
            title=L("没有满足要求的 Python 解释器", "No Python interpreter satisfies the requirement"),
            summary=L(
                f"要求 {requires}，已发现：{', '.join(ctx.interpreter_versions)}",
                f"Requires {requires}; found: {', '.join(ctx.interpreter_versions)}",
            ),
            evidence=evidence,
            fix=Fix(
                kind="command",
                text=L(
                    f"安装满足要求的解释器（例如 Python {suggestion}）后重跑",
                    f"Install a matching interpreter (e.g. Python {suggestion}) and rerun",
                ),
                command=f"uv python install {suggestion}",
            ),
        )
    ]


def gpu_presence_verdict(
    scan: ScanResult, probe: MachineProfile, ctx: AnalysisContext, matrix: CudaMatrix
) -> list[Verdict]:
    del ctx, matrix
    strength = scan.cuda.gpu_required_strength
    if strength == RequirementStrength.NONE:
        return []
    evidence = [
        Evidence(
            kind="scan",
            detail=L(f"GPU 需求强度：{strength.value}", f"GPU requirement strength: {strength.value}"),
        )
    ]
    evidence.extend(Evidence(kind="scan", detail=item) for item in scan.cuda.evidence[:3])
    gpu = probe.gpu
    if gpu.present:
        names = ", ".join(device.name for device in gpu.devices) or L("（设备信息缺失）", "(device info missing)")
        evidence.append(
            Evidence(
                kind="probe",
                detail=L(
                    f"来源：{gpu.source.value}；驱动 {gpu.driver_version or '未知'}",
                    f"Source: {gpu.source.value}; driver {gpu.driver_version or 'unknown'}",
                ),
            )
        )
        return [
            Verdict(
                id="gpu_presence",
                aspect=Aspect.GPU,
                state=VerdictState.OK,
                title=L("检测到 NVIDIA GPU", "NVIDIA GPU detected"),
                summary=names,
                evidence=evidence,
            )
        ]
    evidence.append(
        Evidence(
            kind="probe",
            detail=L(
                f"未检测到 GPU：{gpu.reason or '原因未知'}",
                f"No GPU detected: {gpu.reason or 'reason unknown'}",
            ),
        )
    )
    if strength == RequirementStrength.HARD:
        return [
            Verdict(
                id="gpu_presence",
                aspect=Aspect.GPU,
                state=VerdictState.BLOCKED,
                title=L(
                    "项目需要 GPU，但本机未检测到 NVIDIA GPU",
                    "Project requires a GPU, but no NVIDIA GPU was detected on this machine",
                ),
                summary=L(
                    "依赖包含 GPU 专属组件（如 xformers/flash-attn/nvidia-*/+cuXXX），CPU 无法替代",
                    "Dependencies include GPU-only components (e.g. xformers/flash-attn/nvidia-*/+cuXXX); "
                    "CPU is not a substitute",
                ),
                evidence=evidence,
                fix=Fix(
                    kind="instruction",
                    text=L(
                        "改用带 NVIDIA GPU 与驱动的机器；或移除 GPU 专属依赖后重试",
                        "Use a machine with an NVIDIA GPU and driver, or remove the GPU-only dependencies and retry",
                    ),
                ),
            )
        ]
    return [
        Verdict(
            id="gpu_presence",
            aspect=Aspect.GPU,
            state=VerdictState.WARN,
            title=L("未检测到 NVIDIA GPU，将回退 CPU", "No NVIDIA GPU detected; will fall back to CPU"),
            summary=L(
                "框架可以在 CPU 上运行，但显存加速不可用",
                "The framework can run on CPU, but GPU acceleration is unavailable",
            ),
            evidence=evidence,
            fix=Fix(
                kind="instruction",
                text=L(
                    "如需 GPU 加速：安装 NVIDIA 驱动并确认 nvidia-smi 可用",
                    "For GPU acceleration: install an NVIDIA driver and confirm nvidia-smi works",
                ),
            ),
        )
    ]


def driver_vs_cuda_verdict(
    scan: ScanResult, probe: MachineProfile, ctx: AnalysisContext, matrix: CudaMatrix
) -> list[Verdict]:
    del ctx
    runtime = scan.cuda.requested_runtime
    if not (probe.gpu.present and runtime):
        return []
    platform = probe.os.name
    major_only = "." not in runtime
    evidence = [
        Evidence(
            kind="scan",
            detail=L(f"所需 CUDA runtime：{runtime}", f"Required CUDA runtime: {runtime}"),
        )
    ]
    evidence.extend(Evidence(kind="scan", detail=item) for item in scan.cuda.evidence[:3])
    min_driver = matrix.min_driver(runtime, platform)
    if min_driver is None:
        evidence.append(
            Evidence(
                kind="matrix",
                detail=L(
                    f"矩阵覆盖版本：{'、'.join(matrix.covered_versions())}",
                    f"Matrix covers versions: {', '.join(matrix.covered_versions())}",
                ),
                source="compat/data/cuda_driver_matrix.json",
            )
        )
        return [
            Verdict(
                id="driver_vs_cuda",
                aspect=Aspect.CUDA,
                state=VerdictState.UNKNOWN,
                title=L(
                    f"知识库暂无 CUDA {runtime} 的驱动要求",
                    f"Knowledge base has no driver requirement for CUDA {runtime}",
                ),
                summary=L(
                    "无法静态判定驱动是否满足该 CUDA 版本；实测阶段会实际安装验证",
                    "Cannot statically decide whether the driver satisfies this CUDA version; "
                    "real verification will install and test",
                ),
                evidence=evidence,
                fix=Fix(
                    kind="instruction",
                    text=L(
                        "查阅 NVIDIA 官方最低驱动表，或直接运行实测验证",
                        "Check NVIDIA's official minimum driver table, or run real verification",
                    ),
                ),
                confidence=Confidence.MEDIUM,
            )
        ]
    evidence.append(
        Evidence(
            kind="matrix",
            detail=L(
                f"CUDA {runtime}（{platform_family(platform)}）最低驱动 {min_driver}",
                f"CUDA {runtime} ({platform_family(platform)}) minimum driver {min_driver}",
            ),
            source="compat/data/cuda_driver_matrix.json",
        )
    )
    driver = probe.gpu.driver_version
    if not driver:
        return [
            Verdict(
                id="driver_vs_cuda",
                aspect=Aspect.CUDA,
                state=VerdictState.UNKNOWN,
                title=L("无法读取驱动版本", "Cannot read driver version"),
                summary=L(
                    f"CUDA {runtime} 需要驱动 ≥ {min_driver}，但未取到当前驱动版本",
                    f"CUDA {runtime} requires driver ≥ {min_driver}, but the current driver version could not be read",
                ),
                evidence=evidence,
                confidence=Confidence.MEDIUM,
            )
        ]
    driver_max_cuda = probe.gpu.driver_max_cuda
    evidence.append(
        Evidence(
            kind="probe",
            detail=L(
                f"当前驱动 {driver}；驱动上报的 CUDA 上限 {driver_max_cuda or '未知'}",
                f"Current driver {driver}; driver-reported CUDA ceiling {driver_max_cuda or 'unknown'}",
            ),
        )
    )
    driver_ok = _version_ge(driver, min_driver)
    runtime_ok = driver_max_cuda is None or _cuda_ge(driver_max_cuda, runtime)
    note = L(
        "（项目仅声明主版本，按该系列最低要求保守比较）",
        " (project declares only the major version; conservatively compared against the series minimum)",
    )
    confidence = Confidence.LOW if major_only else Confidence.HIGH
    if driver_ok and runtime_ok:
        return [
            Verdict(
                id="driver_vs_cuda",
                aspect=Aspect.CUDA,
                state=VerdictState.OK,
                title=L(
                    f"驱动满足 CUDA {runtime} 要求",
                    f"Driver satisfies CUDA {runtime} requirement",
                ),
                summary=L(
                    f"驱动 {driver} ≥ 最低要求 {min_driver}{note}",
                    f"Driver {driver} ≥ minimum required {min_driver}{note}",
                ),
                evidence=evidence,
                confidence=confidence,
            )
        ]
    return [
        Verdict(
            id="driver_vs_cuda",
            aspect=Aspect.CUDA,
            state=VerdictState.BLOCKED,
            title=L(
                f"驱动版本过低，无法支持 CUDA {runtime}",
                f"Driver too old to support CUDA {runtime}",
            ),
            summary=L(f"需要 ≥ {min_driver}，当前 {driver}", f"Requires ≥ {min_driver}, current {driver}")
            + L(
                f"（驱动上报上限 CUDA {driver_max_cuda}）" if driver_max_cuda else "",
                f" (driver-reported ceiling CUDA {driver_max_cuda})" if driver_max_cuda else "",
            )
            + note,
            evidence=evidence,
            fix=Fix(
                kind="instruction",
                text=L(
                    f"升级 NVIDIA 驱动到 ≥ {min_driver}（CUDA {runtime} 最低要求），然后重跑",
                    f"Upgrade the NVIDIA driver to ≥ {min_driver} (minimum for CUDA {runtime}), then rerun",
                ),
            ),
            confidence=confidence,
        )
    ]


def cuda_index_verdict(
    scan: ScanResult, probe: MachineProfile, ctx: AnalysisContext, matrix: CudaMatrix
) -> list[Verdict]:
    del probe, ctx, matrix
    local_versions = [dep for dep in scan.dependencies if dep.specifier and "+cu" in dep.specifier]
    if not local_versions:
        return []
    torch_indexes = [
        url
        for dependency_file in scan.dependency_files
        for url in dependency_file.index_urls
        if "download.pytorch.org" in url
    ]
    names = ", ".join(f"{dep.name}{dep.specifier}" for dep in local_versions[:3])
    if torch_indexes:
        return [
            Verdict(
                id="cuda_index_configured",
                aspect=Aspect.DEPS,
                state=VerdictState.OK,
                title=L("CUDA wheel 源已配置", "CUDA wheel index configured"),
                summary=L(
                    f"已声明 PyTorch 官方源：{torch_indexes[0]}",
                    f"PyTorch official index declared: {torch_indexes[0]}",
                ),
                evidence=[
                    Evidence(
                        kind="scan",
                        detail=L(
                            f"{names} 需要 PyTorch 官方源；已发现 {torch_indexes[0]}",
                            f"{names} needs the PyTorch official index; found {torch_indexes[0]}",
                        ),
                    )
                ],
            )
        ]
    match = re.search(r"\+cu(\d+)", local_versions[0].specifier or "")
    token = f"cu{match.group(1)}" if match else "cu121"
    return [
        Verdict(
            id="cuda_index_missing",
            aspect=Aspect.DEPS,
            state=VerdictState.WARN,
            title=L(
                "使用 +cuXXX 本地版本但未配置 PyTorch wheel 源",
                "Using +cuXXX local versions without a PyTorch wheel index",
            ),
            summary=L(
                f"{names}：PyPI 不提供 +cuXXX wheel，直接安装会解析失败",
                f"{names}: PyPI does not host +cuXXX wheels; a plain install will fail to resolve",
            ),
            evidence=[
                Evidence(
                    kind="scan",
                    detail=L(
                        "本地版本号（+cuXXX）只在 download.pytorch.org 的 wheel 索引中存在",
                        "Local version tags (+cuXXX) only exist in the download.pytorch.org wheel index",
                    ),
                    source=L("PyTorch 官方安装说明", "PyTorch official install guide"),
                )
            ],
            fix=Fix(
                kind="command",
                text=L(
                    "给安装命令或 requirements 增加 PyTorch 官方源",
                    "Add the PyTorch official index to the install command or requirements",
                ),
                command=f"pip install --index-url https://download.pytorch.org/whl/{token} ...",
            ),
        )
    ]


def torch_cpu_wheel_verdict(
    scan: ScanResult, probe: MachineProfile, ctx: AnalysisContext, matrix: CudaMatrix
) -> list[Verdict]:
    del matrix
    if not probe.gpu.present or not ctx.has_lib("torch") or scan.cuda.requested_runtime:
        return []
    return [
        Verdict(
            id="torch_cpu_wheel_risk",
            aspect=Aspect.DEPS,
            state=VerdictState.WARN,
            title=L(
                "未声明 CUDA 版本，torch wheel 变体未知",
                "No CUDA version declared; torch wheel variant unknown",
            ),
            summary=L(
                "解析出的 wheel 可能是 CPU 版（取决于安装源）；实测阶段会打印 torch.version.cuda 确认",
                "The resolved wheel may be the CPU build (depends on the index); "
                "real verification prints torch.version.cuda to confirm",
            ),
            evidence=[
                Evidence(
                    kind="scan",
                    detail=L(
                        "依赖含 torch 但没有任何 CUDA 线索（+cuXXX / torch 官方源 / nvidia-* 包）",
                        "Dependencies include torch but no CUDA hints "
                        "(+cuXXX / torch official index / nvidia-* packages)",
                    ),
                )
            ],
            fix=Fix(
                kind="instruction",
                text=L(
                    "如需确保 CUDA 版：显式使用 PyTorch 官方 cuXXX 源或固定 +cuXXX 版本",
                    "To ensure the CUDA build: explicitly use the PyTorch official cuXXX index or pin a +cuXXX version",
                ),
            ),
            confidence=Confidence.MEDIUM,
        )
    ]


def conda_env_verdict(
    scan: ScanResult, probe: MachineProfile, ctx: AnalysisContext, matrix: CudaMatrix
) -> list[Verdict]:
    del probe, matrix
    if not ({"environment.yml", "environment.yaml"} & ctx.file_names):
        return []
    return [
        Verdict(
            id="conda_env_present",
            aspect=Aspect.PLATFORM,
            state=VerdictState.WARN,
            title=L("检测到 conda environment.yml", "conda environment.yml detected"),
            summary=L(
                "envdoctor 只解析它；验证走 pip/uv 子集，不是 conda 精确复现",
                "envdoctor only parses it; verification uses the pip/uv subset, not an exact conda reproduction",
            ),
            evidence=[
                Evidence(
                    kind="scan",
                    detail=L(
                        "environment.yml 的 conda 依赖与 pip 子段已并入依赖列表",
                        "environment.yml conda dependencies and the pip subsection "
                        "were merged into the dependency list",
                    ),
                )
            ],
            fix=Fix(
                kind="instruction",
                text=L(
                    "需要 conda 精确复现时请手动执行 conda env create；envdoctor 的结论基于 pip 安装路径",
                    "For an exact conda reproduction run conda env create manually; "
                    "envdoctor's conclusion is based on the pip install path",
                ),
            ),
            confidence=Confidence.HIGH,
        )
    ]


def _rule_text(rule: dict[str, Any], key: str) -> str:
    """Pick the localized rule field (English falls back to Chinese)."""
    if is_english():
        english = rule.get(f"{key}_en")
        if english:
            return str(english)
    return str(rule.get(key, ""))


def rule_verdicts(ctx: AnalysisContext) -> list[Verdict]:
    verdicts: list[Verdict] = []
    for rule in load_rules():
        platforms = [str(item) for item in rule.get("platforms", [])]
        if platforms and not any(_platform_matches(ctx.platform, item) for item in platforms):
            continue
        if not evaluate_condition(rule["when"], ctx):
            continue
        source = rule.get("source") or {}
        severity = Severity(str(rule.get("severity", "warning")))
        verdicts.append(
            Verdict(
                id=str(rule["id"]),
                aspect=Aspect(str(rule.get("aspect", "ecosystem"))),
                state=SEVERITY_TO_STATE[severity],
                title=_rule_text(rule, "title"),
                summary=_rule_text(rule, "message"),
                evidence=[
                    Evidence(
                        kind="rule",
                        detail=L(f"规则 {rule['id']} 命中", f"Rule {rule['id']} matched"),
                        source=str(source.get("url") or source.get("name") or ""),
                    )
                ],
                fix=Fix(kind="instruction", text=_rule_text(rule, "fix")) if rule.get("fix") else None,
                rule_id=str(rule["id"]),
                confidence=Confidence(str(rule.get("confidence", "medium"))),
            )
        )
    return verdicts


def package_cuda_requirement_verdict(
    scan: ScanResult, probe: MachineProfile, ctx: AnalysisContext, matrix: CudaMatrix
) -> list[Verdict]:
    """Packages whose own build pins a CUDA runtime (onnxruntime-gpu & friends).

    The project's requirements rarely mention CUDA for these packages, so the
    real driver requirement is invisible to a plain scan. The knowledge base
    (``package_cuda_requirements.json``) carries the upstream version → CUDA
    mapping, and the verdict cross-checks it against the probed driver.
    """
    del scan
    verdicts: list[Verdict] = []
    platform = probe.os.name
    entries = load_package_cuda_requirements()
    for name in dict.fromkeys(entry.name for entry in entries):
        if not ctx.has_lib(name):
            continue
        candidates = [entry for entry in entries if entry.name == name]
        applicable = [entry for entry in candidates if ctx.may_install_at_or_above(name, entry.min_version)]
        if not applicable:
            continue
        # 同一包的多个条目取最高版本：pip 会解析到最新版（要求只会更高，不会更低）
        entry = max(applicable, key=lambda item: Version(item.min_version))
        certain = ctx.requires_at_least(name, entry.min_version)
        min_driver = matrix.min_driver(entry.cuda, platform)
        zh_note = entry.note or "上游文档"
        en_note = entry.note_en or entry.note or "upstream docs"
        evidence = [
            Evidence(
                kind="scan",
                detail=L(
                    f"{entry.name} {'≥' if certain else '可能'} {entry.min_version}"
                    f"（{zh_note}）→ 需要 CUDA {entry.cuda}",
                    f"{entry.name} {'≥' if certain else 'may resolve to'} {entry.min_version}"
                    f" ({en_note}) → requires CUDA {entry.cuda}",
                ),
                source=entry.source_url or None,
            )
        ]
        if min_driver is None:
            evidence.append(
                Evidence(
                    kind="matrix",
                    detail=L(
                        f"知识库暂无 CUDA {entry.cuda} 的驱动要求",
                        f"Knowledge base has no driver requirement for CUDA {entry.cuda}",
                    ),
                    source="compat/data/cuda_driver_matrix.json",
                )
            )
            verdicts.append(
                Verdict(
                    id=f"package_cuda_{entry.name}",
                    aspect=Aspect.CUDA,
                    state=VerdictState.UNKNOWN,
                    title=L(
                        f"{entry.name} 需要 CUDA {entry.cuda}，但矩阵未覆盖该版本",
                        f"{entry.name} needs CUDA {entry.cuda}, but the matrix does not cover that version",
                    ),
                    summary=L(
                        "无法静态判定驱动是否满足；实测阶段会实际安装验证",
                        "Cannot statically decide whether the driver satisfies it; "
                        "real verification will install and test",
                    ),
                    evidence=evidence,
                    confidence=Confidence.MEDIUM,
                )
            )
            continue
        evidence.append(
            Evidence(
                kind="matrix",
                detail=L(
                    f"CUDA {entry.cuda}（{platform_family(platform)}）最低驱动 {min_driver}",
                    f"CUDA {entry.cuda} ({platform_family(platform)}) minimum driver {min_driver}",
                ),
                source="compat/data/cuda_driver_matrix.json",
            )
        )
        driver = probe.gpu.driver_version
        if not driver:
            verdicts.append(
                Verdict(
                    id=f"package_cuda_{entry.name}",
                    aspect=Aspect.CUDA,
                    state=VerdictState.UNKNOWN,
                    title=L(
                        f"无法确认 {entry.name} 的驱动要求是否满足",
                        f"Cannot confirm whether the driver requirement of {entry.name} is met",
                    ),
                    summary=L(
                        f"{entry.name} 需要 CUDA {entry.cuda}（驱动 ≥ {min_driver}），但未取到当前驱动版本",
                        f"{entry.name} needs CUDA {entry.cuda} (driver ≥ {min_driver}), "
                        "but the current driver version could not be read",
                    ),
                    evidence=evidence,
                    confidence=Confidence.MEDIUM,
                )
            )
            continue
        driver_ok = _version_ge(driver, min_driver)
        if driver_ok:
            verdicts.append(
                Verdict(
                    id=f"package_cuda_{entry.name}",
                    aspect=Aspect.CUDA,
                    state=VerdictState.OK,
                    title=L(
                        f"{entry.name} 的 CUDA {entry.cuda} 要求已满足",
                        f"CUDA {entry.cuda} requirement of {entry.name} is satisfied",
                    ),
                    summary=L(
                        f"驱动 {driver} ≥ 最低要求 {min_driver}",
                        f"Driver {driver} ≥ minimum required {min_driver}",
                    ),
                    evidence=evidence,
                )
            )
            continue
        detail = L(
            f"{entry.name} {'必须' if certain else '可能'}解析到 ≥{entry.min_version} 的版本"
            f"（用 CUDA {entry.cuda} 构建），需要驱动 ≥ {min_driver}，当前驱动 {driver}",
            f"{entry.name} {'must' if certain else 'may'} resolve to ≥{entry.min_version} "
            f"(built for CUDA {entry.cuda}), which needs driver ≥ {min_driver}; current driver {driver}",
        )
        if certain:
            verdicts.append(
                Verdict(
                    id=f"package_cuda_{entry.name}",
                    aspect=Aspect.CUDA,
                    state=VerdictState.BLOCKED,
                    title=L(
                        f"{entry.name} 要求的 CUDA {entry.cuda} 超出当前驱动能力",
                        f"{entry.name} requires CUDA {entry.cuda}, beyond the current driver's capability",
                    ),
                    summary=detail,
                    evidence=evidence,
                    fix=Fix(
                        kind="instruction",
                        text=L(
                            f"升级 NVIDIA 驱动到 ≥ {min_driver}（CUDA {entry.cuda} 最低要求），"
                            f"或固定 {entry.name} 到更低版本",
                            f"Upgrade the NVIDIA driver to ≥ {min_driver} (minimum for CUDA {entry.cuda}), "
                            f"or pin {entry.name} to an older version",
                        ),
                    ),
                )
            )
        else:
            verdicts.append(
                Verdict(
                    id=f"package_cuda_{entry.name}",
                    aspect=Aspect.CUDA,
                    state=VerdictState.WARN,
                    title=L(
                        f"{entry.name} 可能解析到需要 CUDA {entry.cuda} 的版本",
                        f"{entry.name} may resolve to a version that needs CUDA {entry.cuda}",
                    ),
                    summary=detail
                    + L("（未固定版本时按最新版估算）", " (estimated from the latest release when unpinned)"),
                    evidence=evidence,
                    fix=Fix(
                        kind="instruction",
                        text=L(
                            f"固定 {entry.name} 到与当前驱动匹配的版本，"
                            f"或升级 NVIDIA 驱动到 ≥ {min_driver}（CUDA {entry.cuda} 最低要求）",
                            f"Pin {entry.name} to a version matching the current driver, "
                            f"or upgrade the NVIDIA driver to ≥ {min_driver} (minimum for CUDA {entry.cuda})",
                        ),
                    ),
                    confidence=Confidence.MEDIUM,
                )
            )
    return verdicts


BUILTIN_CHECKS = (
    python_verdict,
    gpu_presence_verdict,
    driver_vs_cuda_verdict,
    cuda_index_verdict,
    torch_cpu_wheel_verdict,
    conda_env_verdict,
    package_cuda_requirement_verdict,
)


def analyze(scan: ScanResult, probe: MachineProfile) -> list[Verdict]:
    matrix = load_matrix()
    ctx = build_context(scan, probe)
    verdicts: list[Verdict] = []
    for check in BUILTIN_CHECKS:
        verdicts.extend(check(scan, probe, ctx, matrix))
    verdicts.extend(rule_verdicts(ctx))
    return verdicts


def decide_overall(
    verdicts: list[Verdict],
    checkpoints: list[Checkpoint],
    *,
    verify_note: str | None = None,
) -> tuple[Overall, str]:
    blocked = [verdict for verdict in verdicts if verdict.state == VerdictState.BLOCKED]
    if blocked:
        return Overall.CANNOT_RUN, L(
            f"存在阻断性判定：{blocked[0].title}",
            f"Blocking verdict: {blocked[0].title}",
        )
    warn_count = sum(1 for verdict in verdicts if verdict.state == VerdictState.WARN)
    if checkpoints:
        failed = [checkpoint for checkpoint in checkpoints if checkpoint.state == CheckpointState.FAIL]
        if failed:
            return Overall.CANNOT_RUN, L(
                f"实测检查点失败：{failed[0].title}",
                f"Verification checkpoint failed: {failed[0].title}",
            )
        blocking = [
            checkpoint
            for checkpoint in checkpoints
            if checkpoint.id in REQUIRED_CHECKPOINTS
            and checkpoint.state in {CheckpointState.SKIP, CheckpointState.ERROR}
        ]
        if blocking:
            return Overall.UNKNOWN, L(
                f"关键检查点未完成：{blocking[0].title}",
                f"Required checkpoint did not complete: {blocking[0].title}",
            )
        errored = [
            checkpoint
            for checkpoint in checkpoints
            if checkpoint.state == CheckpointState.ERROR and checkpoint.id != "cleanup"
        ]
        if errored:
            return Overall.UNKNOWN, L(
                f"检查点执行超时或异常，无法确认可运行：{errored[0].title}",
                f"Checkpoint timed out or errored; cannot confirm it runs: {errored[0].title}",
            )
        reason = L("全部必需检查点通过", "All required checkpoints passed")
        if warn_count:
            reason += L(f"；{warn_count} 条注意事项", f"; {warn_count} warning(s)")
        return Overall.RUNS, reason
    if verify_note:
        return Overall.UNKNOWN, verify_note
    return Overall.UNKNOWN, L(
        "未执行真实验证；静态分析只能给出可能性，不能证明可运行",
        "Real verification was not performed; static analysis can only show likelihood, not prove it runs",
    )
