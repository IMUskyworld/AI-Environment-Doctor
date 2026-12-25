"""Optional LLM interpretation layer (DEVELOPMENT.md §14) — off by default.

The LLM never overrides verdicts: it receives a redacted digest of the evidence
chain and returns extra prose. Anything sensitive (home path, user, host, env
vars, file contents) is stripped before the request leaves the machine.
"""

from __future__ import annotations

import os
import re
import socket
from pathlib import Path

import httpx

from envdoctor.config import EnvDoctorConfig, llm_api_key, llm_ready
from envdoctor.domain.models import ExplainResult, Report
from envdoctor.i18n import L

LLM_TIMEOUT_S = 60.0

SYSTEM_PROMPT = (
    "你是 envdoctor 的环境诊断解释助手。用户会给你一份环境诊断证据链（判定、实测检查点、机器画像）。"
    "请用中文回答三点：1) 一句话总体结论；2) 最可能的原因（只引用给定证据）；3) 修复优先级（先做什么）。"
    "不要发明证据之外的事实；证据不足就直接说证据不足。控制在 300 字以内。"
)

SYSTEM_PROMPT_EN = (
    "You are the explanation assistant for envdoctor's environment diagnosis. The user gives you an evidence chain "
    "(verdicts, verification checkpoints, machine profile). Answer in English with three points: "
    "1) a one-sentence overall conclusion; 2) the most likely cause (citing only the given evidence); "
    "3) fix priority (what to do first). Do not invent facts beyond the evidence; if evidence is insufficient, "
    "say so directly. Keep it under 180 words."
)


def redact(text: str, *, home: str | None = None, user: str | None = None, host: str | None = None) -> str:
    """Replace home path, user name and host name; case-insensitive."""
    home_value = home or str(Path.home())
    user_value = user if user is not None else (os.environ.get("USERNAME") or os.environ.get("USER") or "")
    host_value = host if host is not None else socket.gethostname()
    patterns: list[tuple[str, str]] = []
    for variant in {home_value, home_value.replace("\\", "/")}:
        if variant:
            patterns.append((re.escape(variant), "<home>"))
    if user_value:
        patterns.append((re.escape(user_value), "<user>"))
    if host_value:
        patterns.append((re.escape(host_value), "<host>"))
    result = text
    for pattern, replacement in patterns:
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result


def build_digest(report: Report) -> str:
    lines: list[str] = []
    lines.append(
        L(
            f"总体结论：{report.overall.value}（{report.overall_reason}）",
            f"Overall: {report.overall.value} ({report.overall_reason})",
        )
    )
    lines.append(
        L(
            f"目标：{report.target.kind.value} {report.target.original}",
            f"Target: {report.target.kind.value} {report.target.original}",
        )
    )
    lines.append("")
    lines.append(L("判定：", "Verdicts:"))
    for verdict in report.verdicts:
        lines.append(
            L(
                f"- [{verdict.state.value}] {verdict.title}：{verdict.summary}",
                f"- [{verdict.state.value}] {verdict.title}: {verdict.summary}",
            )
        )
    if report.checkpoints:
        lines.append("")
        lines.append(L("实测检查点：", "Verification checkpoints:"))
        for checkpoint in report.checkpoints:
            note = checkpoint.skip_reason or checkpoint.detail or ""
            lines.append(
                L(
                    f"- [{checkpoint.state.value}] {checkpoint.title}：{note}",
                    f"- [{checkpoint.state.value}] {checkpoint.title}: {note}",
                )
            )
    probe = report.probe
    lines.append("")
    lines.append(L("机器：", "Machine:"))
    lines.append(
        L(
            f"- OS {probe.os.name} {probe.os.release}；Python {probe.python.version}；uv {probe.tooling.uv or '无'}",
            f"- OS {probe.os.name} {probe.os.release}; Python {probe.python.version}; uv {probe.tooling.uv or 'none'}",
        )
    )
    if probe.gpu.present:
        names = ", ".join(device.name for device in probe.gpu.devices) or L("未知", "unknown")
        lines.append(
            L(
                f"- GPU {names}；驱动 {probe.gpu.driver_version or '未知'}；"
                f"CUDA ≤ {probe.gpu.driver_max_cuda or '未知'}",
                f"- GPU {names}; driver {probe.gpu.driver_version or 'unknown'}; "
                f"CUDA ≤ {probe.gpu.driver_max_cuda or 'unknown'}",
            )
        )
    else:
        lines.append(
            L(
                f"- GPU 未检测到（{probe.gpu.reason or '原因未知'}）",
                f"- GPU not detected ({probe.gpu.reason or 'reason unknown'})",
            )
        )
    lines.append("")
    lines.append(L("项目：", "Project:"))
    lines.append(
        L(
            f"- Python 要求 {report.scan.python.requires or '未声明'}；"
            f"ML 栈 {', '.join(item.name for item in report.scan.ml_stack) or '无'}；"
            f"CUDA 诉求 {report.scan.cuda.requested_runtime or '未声明'}；"
            f"GPU 需求强度 {report.scan.cuda.gpu_required_strength.value}",
            f"- Python requirement {report.scan.python.requires or 'not declared'}; "
            f"ML stack {', '.join(item.name for item in report.scan.ml_stack) or 'none'}; "
            f"CUDA request {report.scan.cuda.requested_runtime or 'not declared'}; "
            f"GPU requirement strength {report.scan.cuda.gpu_required_strength.value}",
        )
    )
    return redact("\n".join(lines))


def explain_report(
    report: Report,
    config: EnvDoctorConfig,
    *,
    transport: httpx.BaseTransport | None = None,
    api_key: str | None = None,
    timeout_s: float = LLM_TIMEOUT_S,
) -> ExplainResult:
    ready, reason = llm_ready(config)
    if not ready:
        return ExplainResult(model=config.llm.model, error=reason)
    key = api_key or llm_api_key()
    if not key:  # pragma: no cover - llm_ready already guards this
        return ExplainResult(model=config.llm.model, error=L("缺少 API key", "Missing API key"))
    assert config.llm.base_url is not None
    assert config.llm.model is not None
    url = f"{config.llm.base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": config.llm.model,
        "messages": [
            {"role": "system", "content": L(SYSTEM_PROMPT, SYSTEM_PROMPT_EN)},
            {"role": "user", "content": build_digest(report)},
        ],
        "temperature": 0.2,
        "max_tokens": 700,
    }
    try:
        with httpx.Client(timeout=timeout_s, transport=transport) as client:
            response = client.post(url, json=payload, headers={"Authorization": f"Bearer {key}"})
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPError as exc:
        return ExplainResult(
            model=config.llm.model,
            error=L(
                f"LLM 请求失败：{type(exc).__name__}: {exc}",
                f"LLM request failed: {type(exc).__name__}: {exc}",
            ),
        )
    except ValueError as exc:
        return ExplainResult(
            model=config.llm.model,
            error=L(f"LLM 响应不是合法 JSON：{exc}", f"LLM response is not valid JSON: {exc}"),
        )
    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return ExplainResult(
            model=config.llm.model,
            error=L(
                "LLM 响应结构不符合 OpenAI 兼容格式",
                "LLM response does not match the OpenAI-compatible structure",
            ),
        )
    if not isinstance(text, str) or not text.strip():
        return ExplainResult(
            model=config.llm.model,
            error=L("LLM 返回空内容", "LLM returned empty content"),
        )
    return ExplainResult(model=config.llm.model, text=text.strip())
