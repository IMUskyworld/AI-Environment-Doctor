"""CLI wiring (DEVELOPMENT.md §4): commands, gate, exit codes, interrupt safety."""

from __future__ import annotations

import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console

from envdoctor import __version__
from envdoctor.compat.engine import analyze, decide_overall
from envdoctor.config import load_config
from envdoctor.domain.enums import CheckpointState, Overall, VerdictState
from envdoctor.domain.models import Checkpoint, Durations
from envdoctor.errors import EnvDoctorError, describe
from envdoctor.explain.llm import explain_report
from envdoctor.i18n import L, get_language, language, normalize_language, reset_language, resolve_language, set_language
from envdoctor.paths import WorkLayout, make_run_id, resolve_workdir
from envdoctor.probe.machine import probe_machine
from envdoctor.report.console import render_report, render_verdicts
from envdoctor.report.writer import build_report, dump_json, write_html_report, write_json_report
from envdoctor.scan.scanner import scan_target
from envdoctor.verify.planner import VerifyOptions, build_plan
from envdoctor.verify.runner import VerifyRunner

TARGET_HELP = L("本地路径或 git URL", "Local path or git URL")
JSON_HELP = L("另存 JSON 到指定路径", "Also write JSON to this path")
WORKDIR_HELP = L("运行目录根（默认 ./.envdoctor）", "Root of the run directory (default ./.envdoctor)")
LANG_HELP = L(
    "界面语言：zh（中文，默认）或 en（English）",
    "UI language: zh (Chinese, default) or en (English)",
)
CONFIG_HELP = L(
    "配置文件路径（默认 ./envdoctor.toml，其次用户级配置）",
    "Config file path (default ./envdoctor.toml, then user-level config)",
)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help=L(
        "envdoctor — 这个 AI 项目能不能在我的机器上跑？用证据回答。",
        "envdoctor — Can this AI project run on my machine? Answered with evidence.",
    ),
)
console = Console()
err_console = Console(stderr=True)

EXIT_RUNS = 0
EXIT_CANNOT_RUN = 1
EXIT_UNKNOWN = 2
EXIT_INTERNAL = 3
EXIT_INTERRUPTED = 130

OVERALL_EXIT = {
    Overall.RUNS: EXIT_RUNS,
    Overall.CANNOT_RUN: EXIT_CANNOT_RUN,
    Overall.UNKNOWN: EXIT_UNKNOWN,
}


def _reconfigure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def _normalize_cli_lang(value: str | None, *, param_hint: str = "--lang") -> str | None:
    if value is None:
        return None
    normalized = normalize_language(value)
    if normalized is None:
        raise typer.BadParameter(
            L("仅支持 zh 或 en", "only 'zh' or 'en' are supported"),
            param_hint=param_hint,
        )
    return normalized


def _command_lang(ctx: typer.Context, lang: str | None) -> str | None:
    """Per-command ``--lang`` wins over the global one; both beat env/config."""
    if lang is not None:
        return _normalize_cli_lang(lang)
    if isinstance(ctx.obj, dict):
        return ctx.obj.get("lang")
    return None


@app.callback()
def _bootstrap(
    ctx: typer.Context,
    lang: str | None = typer.Option(None, "--lang", help=LANG_HELP),
) -> None:
    # Runs for every entry point (console script, dev shim, tests) before any command:
    # cp936 consoles otherwise cannot encode the Chinese output (DEVELOPMENT.md §24).
    _reconfigure_console()
    ctx.obj = {"lang": _normalize_cli_lang(lang)}


def _fail(exc: BaseException) -> typer.Exit:
    payload = describe(exc)
    err_console.print(f"[red][{payload['code']}][/] {payload['message']}")
    if payload.get("details"):
        err_console.print(f"[dim]{payload['details']}[/]")
    return typer.Exit(EXIT_INTERNAL)


def _print_warnings(warnings) -> None:
    for note in warnings:
        console.print(f"[dim]{L(f'{note.code}：{note.message}', f'{note.code}: {note.message}')}[/]")


def _print_machine_summary(profile) -> None:
    gpu = profile.gpu
    if gpu.present:
        names = ", ".join(device.name for device in gpu.devices) or L("未知设备", "unknown device")
        gpu_line = L(
            f"{names}（驱动 {gpu.driver_version or '未知'}，CUDA ≤ {gpu.driver_max_cuda or '未知'}）",
            f"{names} (driver {gpu.driver_version or 'unknown'}, CUDA ≤ {gpu.driver_max_cuda or 'unknown'})",
        )
    else:
        gpu_line = L(
            f"未检测到（{gpu.reason or '原因未知'}）",
            f"not detected ({gpu.reason or 'reason unknown'})",
        )
    console.print(f"[bold]{L('系统', 'System')}[/] {profile.os.name} {profile.os.release} {profile.os.arch}")
    console.print(f"[bold]Python[/] {profile.python.version} [dim]{profile.python.executable}[/]")
    tooling = (
        f"uv {profile.tooling.uv or '—'} · git {profile.tooling.git or '—'} · conda {profile.tooling.conda or '—'}"
    )
    console.print(f"[bold]{L('工具链', 'Toolchain')}[/] {tooling}")
    console.print(f"[bold]GPU[/] {gpu_line}")


# --- commands ------------------------------------------------------------------


@app.command(help=L("打印版本信息。", "Print version information."))
def version(
    ctx: typer.Context,
    lang: str | None = typer.Option(None, "--lang", help=LANG_HELP),
) -> None:
    """打印版本信息。"""
    with language(resolve_language(explicit=_command_lang(ctx, lang))):
        console.print(f"envdoctor {__version__}")


@app.command(
    help=L(
        "只探查本机：GPU / 解释器 / 工具链 / 资源。",
        "Probe this machine only: GPU / interpreters / toolchain / resources.",
    )
)
def probe(
    ctx: typer.Context,
    json_out: Path | None = typer.Option(None, "--json", help=JSON_HELP),
    workdir: Path | None = typer.Option(None, "--workdir", help=WORKDIR_HELP),
    lang: str | None = typer.Option(None, "--lang", help=LANG_HELP),
) -> None:
    """只探查本机：GPU / 解释器 / 工具链 / 资源。"""
    with language(resolve_language(explicit=_command_lang(ctx, lang))):
        try:
            work = WorkLayout(resolve_workdir(str(workdir) if workdir else None))
            run = work.new_run(make_run_id())
            profile = probe_machine()
            dump_json(profile.model_dump(mode="json"), run.probe_path)
            if json_out:
                dump_json(profile.model_dump(mode="json"), json_out)
            _print_machine_summary(profile)
            _print_warnings(profile.warnings)
            console.print(f"[dim]{L('产物', 'Artifacts')}[/] {run.probe_path}")
        except typer.Exit:
            raise
        except EnvDoctorError as exc:
            raise _fail(exc) from None
        except Exception as exc:
            raise _fail(exc) from None
        raise typer.Exit(EXIT_RUNS)


@app.command(
    help=L(
        "只扫项目：依赖 / Python 约束 / ML 栈 / CUDA 线索。",
        "Scan the project only: dependencies / Python constraints / ML stack / CUDA hints.",
    )
)
def scan(
    ctx: typer.Context,
    target: str = typer.Argument(..., help=TARGET_HELP),
    json_out: Path | None = typer.Option(None, "--json", help=JSON_HELP),
    workdir: Path | None = typer.Option(None, "--workdir", help=WORKDIR_HELP),
    refresh: bool = typer.Option(False, "--refresh", help=L("重新克隆 URL 目标", "Re-clone URL targets")),
    verbose: bool = typer.Option(False, "-v", "--verbose", help=L("输出扫描提示", "Show scan notes")),
    lang: str | None = typer.Option(None, "--lang", help=LANG_HELP),
) -> None:
    """只扫项目：依赖 / Python 约束 / ML 栈 / CUDA 线索。"""
    with language(resolve_language(explicit=_command_lang(ctx, lang))):
        try:
            work = WorkLayout(resolve_workdir(str(workdir) if workdir else None))
            run = work.new_run(make_run_id())
            result = scan_target(target, work=work, refresh=refresh)
            dump_json(result.model_dump(mode="json"), run.scan_path)
            if json_out:
                dump_json(result.model_dump(mode="json"), json_out)
            console.print(f"[bold]{L('目标', 'Target')}[/] {result.target.kind.value} {result.target.path}")
            console.print(
                f"[bold]Python[/] {result.python.requires or L('未声明', 'not declared')}"
                + (f" [dim]({result.python.source})[/]" if result.python.source else "")
            )
            console.print(
                f"[bold]{L('包管理器', 'Package managers')}[/] "
                f"{', '.join(result.package_managers) or L('未检测到', 'not detected')}"
            )
            console.print(
                f"[bold]{L('ML 栈', 'ML stack')}[/] "
                + (
                    L("、", ", ").join(f"{item.name}{item.specifier or ''}" for item in result.ml_stack)
                    or L("未检测到", "not detected")
                )
            )
            console.print(
                f"[bold]CUDA[/] {result.cuda.requested_runtime or L('未显式声明', 'not explicitly declared')}"
                f" · {L('GPU 需求', 'GPU requirement')} {result.cuda.gpu_required_strength.value}"
            )
            console.print(
                f"[bold]{L('依赖', 'Dependencies')}[/] {len(result.dependencies)} {L('条', 'items')} · "
                f"[bold]{L('入口', 'Entrypoints')}[/] {', '.join(result.entrypoints) or '—'}"
            )
            if verbose:
                _print_warnings(result.warnings)
            else:
                hint = L(
                    f"提示 {len(result.warnings)} 条（-v 查看）",
                    f"{len(result.warnings)} note(s) (-v to view)",
                )
                console.print(f"[dim]{hint}[/]")
            console.print(f"[dim]{L('产物', 'Artifacts')}[/] {run.scan_path}")
        except typer.Exit:
            raise
        except EnvDoctorError as exc:
            raise _fail(exc) from None
        except Exception as exc:
            raise _fail(exc) from None
        raise typer.Exit(EXIT_RUNS)


@app.command(
    name="analyze",
    help=L(
        "scan + probe + 规则引擎：输出逐项判定（不安装任何东西）。",
        "scan + probe + rule engine: emit per-item verdicts (installs nothing).",
    ),
)
def analyze_command(
    ctx: typer.Context,
    target: str = typer.Argument(..., help=TARGET_HELP),
    json_out: Path | None = typer.Option(None, "--json", help=JSON_HELP),
    workdir: Path | None = typer.Option(None, "--workdir", help=WORKDIR_HELP),
    refresh: bool = typer.Option(False, "--refresh", help=L("重新克隆 URL 目标", "Re-clone URL targets")),
    lang: str | None = typer.Option(None, "--lang", help=LANG_HELP),
) -> None:
    """scan + probe + 规则引擎：输出逐项判定（不安装任何东西）。"""
    with language(resolve_language(explicit=_command_lang(ctx, lang))):
        try:
            work = WorkLayout(resolve_workdir(str(workdir) if workdir else None))
            run = work.new_run(make_run_id())
            result = scan_target(target, work=work, refresh=refresh)
            dump_json(result.model_dump(mode="json"), run.scan_path)
            profile = probe_machine()
            dump_json(profile.model_dump(mode="json"), run.probe_path)
            verdicts = analyze(result, profile)
            dump_json([verdict.model_dump(mode="json") for verdict in verdicts], run.verdicts_path)
            if json_out:
                dump_json([verdict.model_dump(mode="json") for verdict in verdicts], json_out)
            _print_machine_summary(profile)
            console.print()
            render_verdicts(console, verdicts)
            blocked = [verdict for verdict in verdicts if verdict.state == VerdictState.BLOCKED]
            console.print(
                L(
                    f"[dim]判定 {len(verdicts)} 条："
                    f"{sum(1 for v in verdicts if v.state == VerdictState.OK)} ok / "
                    f"{sum(1 for v in verdicts if v.state == VerdictState.WARN)} warn / "
                    f"{len(blocked)} blocked；完整证据见 {run.verdicts_path}[/]",
                    f"[dim]Verdicts: {len(verdicts)} total: "
                    f"{sum(1 for v in verdicts if v.state == VerdictState.OK)} ok / "
                    f"{sum(1 for v in verdicts if v.state == VerdictState.WARN)} warn / "
                    f"{len(blocked)} blocked; full evidence in {run.verdicts_path}[/]",
                )
            )
        except typer.Exit:
            raise
        except EnvDoctorError as exc:
            raise _fail(exc) from None
        except Exception as exc:
            raise _fail(exc) from None
        raise typer.Exit(EXIT_RUNS)


def _confirm_gate(plan, verdicts, yes: bool) -> tuple[bool, str]:
    if yes:
        return True, ""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False, L(
            "非交互终端且未提供 --yes，已跳过真实验证（补上 --yes 或在本机终端重跑）",
            "Non-interactive terminal without --yes; real verification skipped "
            "(add --yes or rerun in an interactive terminal)",
        )
    console.print()
    blocked = [verdict for verdict in verdicts if verdict.state == VerdictState.BLOCKED]
    if blocked:
        console.print(
            L(
                f"[yellow]注意：存在 {len(blocked)} 条阻断性判定（{blocked[0].title}）；"
                "实测大概率失败且可能消耗大量下载流量。[/]",
                f"[yellow]Warning: {len(blocked)} blocking verdict(s) ({blocked[0].title}); "
                "real verification will likely fail and may consume a lot of download traffic.[/]",
            )
        )
    console.print(f"[bold]{L('将要执行的真实验证计划', 'Real verification plan')}[/]")
    assert plan.interpreter is not None
    console.print(
        f"  {L('解释器', 'Interpreter')}    Python {plan.interpreter.version}  [dim]{plan.interpreter.path}[/]"
    )
    console.print(f"  {L('安装源', 'Package index')}    {plan.primary_index or L('PyPI 默认', 'PyPI default')}")
    console.print(
        L(
            f"  依赖      {len(plan.requirement_lines)} 个包（来自 {plan.requirements_source}）",
            f"  Dependencies  {len(plan.requirement_lines)} package(s) (from {plan.requirements_source})",
        )
    )
    console.print(f"  {L('步骤', 'Steps')}      venv → install → imports → device → minimal-model")
    console.print(
        L(
            "[yellow]⚠ 安装会执行第三方包的构建脚本，并消耗网络流量；环境为一次性临时目录，结束后删除。[/]",
            "[yellow]⚠ Installation runs third-party build scripts and uses network traffic; "
            "the environment is a throwaway temp directory deleted afterwards.[/]",
        )
    )
    answer = typer.prompt(L("继续？[y/N]", "Continue? [y/N]"), default="n", show_default=False)
    if answer.strip().lower() not in {"y", "yes"}:
        return False, L("已按你的选择跳过真实验证", "Real verification skipped as requested")
    return True, ""


@app.command(
    help=L(
        "完整流水线：scan → probe → analyze →（确认）→ verify → report。",
        "Full pipeline: scan → probe → analyze → (confirm) → verify → report.",
    )
)
def doctor(
    ctx: typer.Context,
    target: str = typer.Argument(..., help=TARGET_HELP),
    python_version: str | None = typer.Option(
        None, "--python", help=L("验证用解释器版本，例如 3.12", "Interpreter version to verify with, e.g. 3.12")
    ),
    no_verify: bool = typer.Option(
        False, "--no-verify", help=L("只做静态分析，跳过真实验证", "Static analysis only; skip real verification")
    ),
    yes: bool = typer.Option(
        False, "--yes", help=L("跳过交互确认（CI / 批处理）", "Skip interactive confirmation (CI / batch)")
    ),
    keep_env: bool = typer.Option(
        False, "--keep-env", help=L("保留临时验证环境", "Keep the throwaway verification env")
    ),
    explain: bool = typer.Option(
        False,
        "--explain",
        help=L("附加 AI 解释（需配置 LLM 端点）", "Append an AI explanation (needs an LLM endpoint)"),
    ),
    index_url: str | None = typer.Option(
        None,
        "--index-url",
        help=L("验证环境安装源（覆盖项目配置）", "Package index for the verification env (overrides config)"),
    ),
    extra_index_url: list[str] | None = typer.Option(
        None, "--extra-index-url", help=L("追加安装源，可重复", "Extra package index, repeatable")
    ),
    smoke_cmd: list[str] | None = typer.Option(
        None, "--smoke-cmd", help=L("额外冒烟命令，可重复", "Extra smoke command, repeatable")
    ),
    timeout_s: float | None = typer.Option(
        None,
        "--timeout",
        help=L(
            "安装步骤超时（秒；默认 600，CUDA/PyTorch 项目默认 1800）",
            "Install step timeout in seconds (default 600; 1800 for CUDA/PyTorch projects)",
        ),
    ),
    config_path: str | None = typer.Option(None, "--config", help=CONFIG_HELP),
    json_out: Path | None = typer.Option(
        None, "--json", help=L("另存 report.json 到指定路径", "Also write report.json to this path")
    ),
    html_out: Path | None = typer.Option(
        None, "--html", help=L("另存 report.html 到指定路径", "Also write report.html to this path")
    ),
    workdir: Path | None = typer.Option(None, "--workdir", help=WORKDIR_HELP),
    refresh: bool = typer.Option(False, "--refresh", help=L("重新克隆 URL 目标", "Re-clone URL targets")),
    verbose: bool = typer.Option(False, "-v", "--verbose", help=L("输出详细提示", "Show verbose notes")),
    quiet: bool = typer.Option(False, "-q", "--quiet", help=L("只输出结论", "Print only the conclusion")),
    lang: str | None = typer.Option(None, "--lang", help=LANG_HELP),
) -> None:
    """完整流水线：scan → probe → analyze →（确认）→ verify → report。"""
    started = time.perf_counter()
    cli_lang = _command_lang(ctx, lang)
    token = set_language(resolve_language(explicit=cli_lang))
    try:
        try:
            config = load_config(config_path)
        except typer.Exit:
            raise
        except EnvDoctorError as exc:
            raise _fail(exc) from None
        except Exception as exc:
            raise _fail(exc) from None
        reset_language(token)
        token = set_language(resolve_language(explicit=cli_lang, config=config.language))
        run = None
        try:
            work = WorkLayout(resolve_workdir(str(workdir) if workdir else None))
            run = work.new_run(make_run_id())
            durations = Durations()

            scan_started = time.perf_counter()
            scan_result = scan_target(target, work=work, refresh=refresh)
            durations.scan_s = round(time.perf_counter() - scan_started, 3)
            dump_json(scan_result.model_dump(mode="json"), run.scan_path)

            probe_started = time.perf_counter()
            profile = probe_machine()
            durations.probe_s = round(time.perf_counter() - probe_started, 3)
            dump_json(profile.model_dump(mode="json"), run.probe_path)
            if verbose:
                _print_warnings(profile.warnings)

            analyze_started = time.perf_counter()
            verdicts = analyze(scan_result, profile)
            durations.analyze_s = round(time.perf_counter() - analyze_started, 3)
            dump_json([verdict.model_dump(mode="json") for verdict in verdicts], run.verdicts_path)

            options = VerifyOptions(
                python_version=python_version,
                index_url=index_url,
                extra_index_urls=list(extra_index_url or []),
                timeout_s=(
                    timeout_s
                    if timeout_s is not None
                    else (float(config.defaults.timeout_s) if config.defaults.timeout_s is not None else None)
                ),
                keep_env=keep_env or config.defaults.keep_env,
                smoke_cmds=list(smoke_cmd or []),
            )
            plan = build_plan(scan_result, profile, options, config)
            for warning in plan.warnings:
                if verbose:
                    console.print(f"[dim]{warning}[/]")

            checkpoints: list[Checkpoint] = []
            verify_note: str | None = None
            verify_performed = False
            if no_verify:
                verify_note = L(
                    "已按 --no-verify 跳过真实验证（仅静态分析）",
                    "Real verification skipped via --no-verify (static analysis only)",
                )
            elif plan.interpreter is None:
                verify_note = plan.interpreter_reason
            elif not plan.installable:
                verify_note = L("项目未声明任何可安装的 pip 依赖", "Project declares no installable pip dependencies")
            else:
                proceed, gate_note = _confirm_gate(plan, verdicts, yes)
                if not proceed:
                    verify_note = gate_note
                else:
                    verify_started = time.perf_counter()
                    runner = VerifyRunner(run=run, plan=plan, uv_path=shutil.which("uv"), echo=console.print)
                    result = runner.run_checks()
                    durations.verify_s = round(time.perf_counter() - verify_started, 3)
                    if result.note:
                        verify_note = result.note
                    if result.checkpoints:
                        checkpoints = result.checkpoints
                        dump_json(
                            [checkpoint.model_dump(mode="json") for checkpoint in checkpoints],
                            run.verify_path,
                        )
                        # 「真的验证过」= 至少有一个检查点不是 skip（uv 缺失/无依赖时全是 skip）
                        verify_performed = any(checkpoint.state != CheckpointState.SKIP for checkpoint in checkpoints)

            overall, overall_reason = decide_overall(verdicts, checkpoints, verify_note=verify_note)
            durations.total_s = round(time.perf_counter() - started, 3)
            report = build_report(
                run_id=run.dir.name,
                scan=scan_result,
                probe=profile,
                verdicts=verdicts,
                checkpoints=checkpoints,
                overall=overall,
                overall_reason=overall_reason,
                verify_performed=verify_performed,
                explain=None,
                durations=durations,
                language=get_language(),
            )
            if explain:
                explain_result = explain_report(report, config)
                if explain_result.error:
                    console.print(
                        f"[yellow]{L('AI 解释已跳过：', 'AI explanation skipped: ')}[/]{explain_result.error}"
                    )
                report.explain = explain_result

            write_json_report(report, run.report_json_path)
            if json_out:
                write_json_report(report, json_out)
            write_html_report(report, run.report_html_path)
            if html_out:
                write_html_report(report, html_out)

            if quiet:
                label = {Overall.RUNS: "RUNS", Overall.CANNOT_RUN: "CANNOT RUN", Overall.UNKNOWN: "UNKNOWN"}[overall]
                console.print(f"{label}: {overall_reason}")
            else:
                render_report(
                    console,
                    report,
                    artifacts={
                        L("run 目录", "run directory"): str(run.dir),
                        L("报告", "Report"): str(run.report_html_path),
                    },
                    verify_note=verify_note,
                )
            raise typer.Exit(OVERALL_EXIT[overall])
        except KeyboardInterrupt:
            if run is not None:
                run.interrupted_path.write_text(
                    datetime.now().astimezone().isoformat(timespec="seconds"), encoding="utf-8"
                )
            err_console.print(
                L(
                    "[yellow]已中断（Ctrl+C）：临时环境已清理，部分结果保留在 run 目录。[/]",
                    "[yellow]Interrupted (Ctrl+C): the throwaway environment was cleaned up; "
                    "partial results remain in the run directory.[/]",
                )
            )
            raise typer.Exit(EXIT_INTERRUPTED) from None
        except typer.Exit:
            raise
        except EnvDoctorError as exc:
            raise _fail(exc) from None
        except Exception as exc:
            raise _fail(exc) from None
    finally:
        reset_language(token)


@app.command(
    help=L(
        "Web 控制台：浏览器里选目标、看判定、跑实测验证。",
        "Web console: pick a target, inspect verdicts and run real verification in a browser.",
    )
)
def web(
    ctx: typer.Context,
    host: str = typer.Option(
        "127.0.0.1",
        "--host",
        help=L(
            "监听地址（默认仅本机；0.0.0.0 需配合 --allow-remote）",
            "Listen address (loopback only by default; 0.0.0.0 requires --allow-remote)",
        ),
    ),
    port: int = typer.Option(8765, "--port", help=L("监听端口（0 表示随机端口）", "Listen port (0 = random port)")),
    workdir: Path | None = typer.Option(
        None,
        "--workdir",
        help=L(
            "运行目录根（默认 ./.envdoctor，与 CLI 共用历史）",
            "Run directory root (default ./.envdoctor, shared with CLI)",
        ),
    ),
    config_path: str | None = typer.Option(None, "--config", help=CONFIG_HELP),
    open_browser: bool = typer.Option(
        True, "--open/--no-open", help=L("启动后自动打开浏览器", "Open the browser on startup")
    ),
    allow_remote: bool = typer.Option(
        False,
        "--allow-remote",
        help=L(
            "允许非回环地址访问（危险：需自行承担风险）", "Allow non-loopback access (dangerous: use at your own risk)"
        ),
    ),
    lang: str | None = typer.Option(None, "--lang", help=LANG_HELP),
) -> None:
    """Web 控制台：浏览器里选目标、看判定、跑实测验证。"""
    cli_lang = _command_lang(ctx, lang)
    token = set_language(resolve_language(explicit=cli_lang))
    try:
        if allow_remote and host in {"127.0.0.1", "localhost"}:
            raise typer.BadParameter(
                L("--allow-remote 需要配合非回环 --host 使用", "--allow-remote requires a non-loopback --host"),
                param_hint="--allow-remote",
            )
        try:
            from envdoctor.web.server import run_console

            config = load_config(config_path)
            reset_language(token)
            token = set_language(resolve_language(explicit=cli_lang, config=config.language))
            code = run_console(
                host=host,
                port=port,
                workdir=str(workdir) if workdir else None,
                config=config,
                open_browser=open_browser,
                allow_remote=allow_remote,
                default_lang=get_language(),
            )
        except typer.Exit:
            raise
        except typer.BadParameter:
            raise
        except EnvDoctorError as exc:
            raise _fail(exc) from None
        except Exception as exc:
            raise _fail(exc) from None
        raise typer.Exit(code)
    finally:
        reset_language(token)


def main() -> None:
    _reconfigure_console()
    try:
        app()
    except KeyboardInterrupt:  # pragma: no cover - interactive path
        err_console.print(L("[yellow]已中断（Ctrl+C）[/]", "[yellow]Interrupted (Ctrl+C)[/]"))
        raise SystemExit(EXIT_INTERRUPTED) from None


if __name__ == "__main__":  # pragma: no cover
    main()
