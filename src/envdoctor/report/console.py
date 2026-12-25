"""Console rendering (DEVELOPMENT.md §13.1): banner, tables, fixes, artifacts."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from envdoctor.domain.enums import CheckpointState, Overall, VerdictState
from envdoctor.domain.models import Report, Verdict
from envdoctor.i18n import L, get_language, language

VERDICT_DISPLAY: dict[VerdictState, tuple[str, str, str]] = {
    VerdictState.OK: ("✓", "OK", "green"),
    VerdictState.WARN: ("⚠", "WARN", "yellow"),
    VerdictState.BLOCKED: ("✗", "BLOCKED", "bold red"),
    VerdictState.UNKNOWN: ("?", "UNKNOWN", "magenta"),
    VerdictState.NOT_APPLICABLE: ("–", "N/A", "dim"),
}

VERDICT_ASCII: dict[VerdictState, str] = {
    VerdictState.OK: "OK",
    VerdictState.WARN: "WARN",
    VerdictState.BLOCKED: "NO",
    VerdictState.UNKNOWN: "??",
    VerdictState.NOT_APPLICABLE: "--",
}

CHECKPOINT_DISPLAY: dict[CheckpointState, tuple[str, str]] = {
    CheckpointState.PASS: ("✓", "green"),
    CheckpointState.FAIL: ("✗", "bold red"),
    CheckpointState.SKIP: ("•", "yellow"),
    CheckpointState.ERROR: ("!", "bold red"),
}

CHECKPOINT_ASCII: dict[CheckpointState, str] = {
    CheckpointState.PASS: "PASS",
    CheckpointState.FAIL: "FAIL",
    CheckpointState.SKIP: "SKIP",
    CheckpointState.ERROR: "ERR",
}

OVERALL_DISPLAY: dict[Overall, tuple[str, str, str]] = {
    Overall.RUNS: ("✅", "RUNS", "bold green"),
    Overall.CANNOT_RUN: ("❌", "CANNOT RUN", "bold red"),
    Overall.UNKNOWN: ("❓", "UNKNOWN", "bold yellow"),
}

OVERALL_ASCII: dict[Overall, str] = {
    Overall.RUNS: "[OK]",
    Overall.CANNOT_RUN: "[NO]",
    Overall.UNKNOWN: "[??]",
}


def _unicode_ok(console: Console) -> bool:
    encoding = getattr(getattr(console, "file", None), "encoding", None) or "utf-8"
    try:
        "✓⚠✗✅".encode(encoding)
        return True
    except (LookupError, UnicodeEncodeError):
        return False


def _verdict_table(verdicts: list[Verdict], unicode_ok: bool) -> Table:
    table = Table(
        title=L("判定明细", "Verdicts"),
        title_justify="left",
        show_edge=False,
        pad_edge=False,
    )
    table.add_column(L("状态", "State"), width=10)
    table.add_column(L("方面", "Aspect"), width=10)
    table.add_column(L("结论", "Verdict"))
    for verdict in verdicts:
        glyph, text, verdict_style = VERDICT_DISPLAY[verdict.state]
        if not unicode_ok:
            glyph, text = VERDICT_ASCII[verdict.state], ""
        cell = f"[{verdict_style}]{glyph} {text}[/]" if text else f"[{verdict_style}]{glyph}[/]"
        table.add_row(cell, f"[dim]{verdict.aspect.value}[/]", f"{verdict.title}\n[dim]{verdict.summary}[/]")
    return table


def render_verdicts(console: Console, verdicts: list[Verdict]) -> None:
    console.print(_verdict_table(verdicts, _unicode_ok(console)))


def render_report(
    console: Console,
    report: Report,
    *,
    artifacts: dict[str, str] | None = None,
    verify_note: str | None = None,
) -> None:
    # 报告正文已经按生成时的语言写入；表格/标签等界面文案跟随报告语言。
    with language(report.language or get_language()):
        _render_report(console, report, artifacts=artifacts, verify_note=verify_note)


def _render_report(
    console: Console,
    report: Report,
    *,
    artifacts: dict[str, str] | None = None,
    verify_note: str | None = None,
) -> None:
    unicode_ok = _unicode_ok(console)

    icon, label, style = OVERALL_DISPLAY[report.overall]
    if not unicode_ok:
        icon = OVERALL_ASCII[report.overall]
    console.print()
    console.print(
        Panel(
            f"[{style}]{icon} {label}[/]\n{report.overall_reason}",
            title=f"envdoctor · {report.target.original}",
            expand=False,
        )
    )

    console.print(
        f"[dim]{L('目标', 'Target')}[/] {report.target.kind.value} {report.target.path}"
        + (f" [dim]commit[/] {report.target.commit[:12]}" if report.target.commit else "")
    )
    console.print(
        f"[dim]{L('项目', 'Project')}[/] Python {report.scan.python.requires or L('未声明', 'not declared')} · "
        f"ML {L('栈', 'stack')} {', '.join(item.name for item in report.scan.ml_stack) or L('无', 'none')} · "
        f"CUDA {report.scan.cuda.requested_runtime or L('未声明', 'not declared')} · "
        f"GPU {L('需求', 'requirement')} {report.scan.cuda.gpu_required_strength.value}"
    )
    probe = report.probe
    if probe.gpu.present:
        device_names = ", ".join(device.name for device in probe.gpu.devices) or L("未知设备", "unknown device")
        gpu_line = L(
            f"{device_names}（驱动 {probe.gpu.driver_version or '未知'}，"
            f"CUDA ≤ {probe.gpu.driver_max_cuda or '未知'}）",
            f"{device_names} (driver {probe.gpu.driver_version or 'unknown'}, "
            f"CUDA ≤ {probe.gpu.driver_max_cuda or 'unknown'})",
        )
    else:
        gpu_line = L(
            f"未检测到（{probe.gpu.reason or '原因未知'}）",
            f"not detected ({probe.gpu.reason or 'reason unknown'})",
        )
    console.print(
        f"[dim]{L('机器', 'Machine')}[/] {probe.os.name} {probe.os.release} · Python {probe.python.version} · "
        f"uv {probe.tooling.uv or L('无', 'none')} · GPU {gpu_line}"
    )

    if verify_note:
        console.print(f"[yellow]{L('真实验证未执行：', 'Real verification not performed: ')}[/]{verify_note}")

    console.print()
    console.print(_verdict_table(report.verdicts, unicode_ok))

    if report.checkpoints:
        checkpoints_table = Table(
            title=L("真实验证检查点", "Verification checkpoints"),
            title_justify="left",
            show_edge=False,
            pad_edge=False,
        )
        checkpoints_table.add_column(L("状态", "State"), width=10)
        checkpoints_table.add_column(L("步骤", "Step"))
        checkpoints_table.add_column(L("耗时", "Time"), width=8, justify="right")
        checkpoints_table.add_column(L("说明", "Notes"))
        for checkpoint in report.checkpoints:
            glyph, checkpoint_style = CHECKPOINT_DISPLAY[checkpoint.state]
            if not unicode_ok:
                glyph = CHECKPOINT_ASCII[checkpoint.state]
            seconds = f"{checkpoint.seconds:.1f}s" if checkpoint.seconds else "—"
            note = checkpoint.skip_reason or checkpoint.detail or "—"
            checkpoints_table.add_row(f"[{checkpoint_style}]{glyph}[/]", checkpoint.title, seconds, f"[dim]{note}[/]")
        console.print()
        console.print(checkpoints_table)

    fixes = [
        verdict
        for verdict in report.verdicts
        if verdict.fix and verdict.state in {VerdictState.BLOCKED, VerdictState.WARN}
    ]
    if fixes:
        console.print()
        console.print(f"[bold]{L('修复建议', 'Suggested fixes')}[/]")
        for index, verdict in enumerate(fixes, start=1):
            assert verdict.fix is not None
            console.print(f"  {index}. [bold]{verdict.title}[/] → {verdict.fix.text}")
            if verdict.fix.command:
                console.print(f"     [dim]{verdict.fix.command}[/]")

    if report.explain and report.explain.text:
        console.print()
        console.print(f"[bold]{L('AI 解释', 'AI explanation')}[/] [dim]({report.explain.model})[/]")
        console.print(f"  {report.explain.text}")

    if artifacts:
        console.print()
        for name, value in artifacts.items():
            console.print(f"[dim]{name}[/] {value}")
