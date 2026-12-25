"""Bilingual (zh/en) UI tests: i18n helper, config/CLI switches, reports, web API."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from rich.console import Console
from typer.testing import CliRunner

from envdoctor.cli import main as cli_main
from envdoctor.config import load_config
from envdoctor.domain.enums import CheckpointState
from envdoctor.domain.models import Checkpoint, Dependency
from envdoctor.errors import ConfigError
from envdoctor.i18n import (
    L,
    get_language,
    html_lang,
    language,
    normalize_language,
    resolve_language,
)
from envdoctor.report.console import render_report
from envdoctor.report.writer import render_html_report, write_html_report
from envdoctor.web.app import WebApp
from envdoctor.web.server import WebConsoleServer, build_app
from support import make_profile, make_report, make_scan

TOKEN = "i18n-test-token"


@pytest.fixture(autouse=True)
def _chinese_default(monkeypatch):
    """Every test starts from the default (Chinese) unless it opts into English."""
    monkeypatch.delenv("ENVDOCTOR_LANG", raising=False)
    yield


# --- i18n helper ---------------------------------------------------------------


def test_default_language_is_chinese() -> None:
    assert get_language() == "zh"
    assert L("中文", "English") == "中文"
    assert html_lang() == "zh-CN"
    assert resolve_language() == "zh"


def test_env_switch_and_normalization(monkeypatch) -> None:
    assert normalize_language("zh-CN") == "zh"
    assert normalize_language("en_US") == "en"
    assert normalize_language("EN") == "en"
    assert normalize_language("fr") is None
    monkeypatch.setenv("ENVDOCTOR_LANG", "en")
    assert get_language() == "en"
    assert L("中文", "English") == "English"
    assert html_lang() == "en"


def test_resolve_language_precedence(monkeypatch) -> None:
    monkeypatch.setenv("ENVDOCTOR_LANG", "en")
    assert resolve_language(config="zh") == "en"
    assert resolve_language(explicit="zh", config="en") == "zh"
    monkeypatch.delenv("ENVDOCTOR_LANG")
    assert resolve_language(config="en") == "en"
    assert resolve_language() == "zh"


def test_language_context_is_thread_isolated() -> None:
    barrier = threading.Barrier(2)
    results: dict[str, tuple[str, str]] = {}

    def worker(lang: str) -> None:
        with language(lang):
            barrier.wait(timeout=5)
            results[lang] = (get_language(), L("中文", "EN"))

    threads = [threading.Thread(target=worker, args=(lang,)) for lang in ("zh", "en")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert results == {"zh": ("zh", "中文"), "en": ("en", "EN")}
    assert get_language() == "zh"  # the main thread was not affected


def test_language_context_nests_and_restores() -> None:
    assert get_language() == "zh"
    with language("en"):
        assert get_language() == "en"
        with language("zh"):
            assert get_language() == "zh"
        assert get_language() == "en"
    assert get_language() == "zh"


# --- config.toml language ------------------------------------------------------


def test_config_language_field(tmp_path: Path) -> None:
    path = tmp_path / "envdoctor.toml"
    path.write_text('language = "en"\n\n[defaults]\ntimeout_s = 120\n', encoding="utf-8")
    config = load_config(str(path))
    assert config.language == "en"
    assert config.defaults.timeout_s == 120


def test_config_language_env_override(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "envdoctor.toml"
    path.write_text('language = "en"\n', encoding="utf-8")
    monkeypatch.setenv("ENVDOCTOR_LANG", "zh")
    config = load_config(str(path))
    assert config.language == "zh"


def test_config_invalid_language_is_structured_error(tmp_path: Path) -> None:
    path = tmp_path / "envdoctor.toml"
    path.write_text('language = "klingon"\n', encoding="utf-8")
    with pytest.raises(ConfigError) as excinfo:
        load_config(str(path))
    assert excinfo.value.code == "CONFIG_INVALID"


# --- CLI --lang / ENVDOCTOR_LANG ----------------------------------------------


def _clean_uv(projects_dir: Path) -> str:
    return str(projects_dir / "clean-uv")


def test_cli_lang_en_report_and_html(tmp_path: Path, projects_dir: Path) -> None:
    run_dir = tmp_path / ".envdoctor"
    result = CliRunner().invoke(
        cli_main.app,
        [
            "doctor",
            _clean_uv(projects_dir),
            "--no-verify",
            "--workdir",
            str(run_dir),
            "-q",
            "--lang",
            "en",
        ],
    )
    assert result.exit_code == 2
    report_path = next((run_dir / "runs").iterdir()) / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["language"] == "en"
    assert report["overall"] == "unknown"
    assert "Real verification skipped" in report["overall_reason"]
    assert all("未声明" not in verdict["title"] for verdict in report["verdicts"])
    assert any("Python version satisfies the requirement" in verdict["title"] for verdict in report["verdicts"])
    html = (report_path.parent / "report.html").read_text(encoding="utf-8")
    assert '<html lang="en">' in html
    assert "envdoctor report" in html
    assert "Project profile" in html
    assert "判定明细" not in html


def test_cli_default_stays_chinese(tmp_path: Path, projects_dir: Path) -> None:
    run_dir = tmp_path / ".envdoctor"
    result = CliRunner().invoke(
        cli_main.app,
        ["doctor", _clean_uv(projects_dir), "--no-verify", "--workdir", str(run_dir), "-q"],
    )
    assert result.exit_code == 2
    report_path = next((run_dir / "runs").iterdir()) / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["language"] == "zh"
    assert "已按 --no-verify 跳过真实验证" in report["overall_reason"]
    assert any("Python 版本满足要求" in verdict["title"] for verdict in report["verdicts"])
    html = (report_path.parent / "report.html").read_text(encoding="utf-8")
    assert '<html lang="zh-CN">' in html
    assert "判定明细" in html


def test_cli_env_lang_switch(tmp_path: Path, projects_dir: Path, monkeypatch) -> None:
    monkeypatch.setenv("ENVDOCTOR_LANG", "en")
    run_dir = tmp_path / ".envdoctor"
    result = CliRunner().invoke(
        cli_main.app,
        ["doctor", _clean_uv(projects_dir), "--no-verify", "--workdir", str(run_dir), "-q"],
    )
    assert result.exit_code == 2
    report = json.loads((next((run_dir / "runs").iterdir()) / "report.json").read_text(encoding="utf-8"))
    assert report["language"] == "en"
    assert "Real verification skipped" in report["overall_reason"]


def test_cli_flag_overrides_env_lang(tmp_path: Path, projects_dir: Path, monkeypatch) -> None:
    monkeypatch.setenv("ENVDOCTOR_LANG", "en")
    run_dir = tmp_path / ".envdoctor"
    result = CliRunner().invoke(
        cli_main.app,
        ["--lang", "zh", "doctor", _clean_uv(projects_dir), "--no-verify", "--workdir", str(run_dir), "-q"],
    )
    assert result.exit_code == 2
    report = json.loads((next((run_dir / "runs").iterdir()) / "report.json").read_text(encoding="utf-8"))
    assert report["language"] == "zh"
    assert "已按 --no-verify 跳过真实验证" in report["overall_reason"]


def test_cli_subcommand_lang_scan(tmp_path: Path, projects_dir: Path) -> None:
    result = CliRunner().invoke(
        cli_main.app, ["scan", _clean_uv(projects_dir), "--workdir", str(tmp_path / ".envdoctor"), "--lang", "en"]
    )
    assert result.exit_code == 0
    assert "Package managers" in result.output
    assert "Artifacts" in result.output


def test_cli_invalid_lang_is_rejected() -> None:
    result = CliRunner().invoke(cli_main.app, ["version", "--lang", "fr"])
    assert result.exit_code != 0
    assert "zh" in result.output and "en" in result.output


def test_cli_help_follows_env_language() -> None:
    root = Path(__file__).resolve().parents[2]
    dev = root / "scripts" / "envdoctor_dev.py"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "ENVDOCTOR_LANG": "en"}
    proc = subprocess.run(
        [sys.executable, str(dev), "--help"],
        cwd=str(root),
        capture_output=True,
        env=env,
        stdin=subprocess.DEVNULL,
    )
    output = proc.stdout.decode("utf-8", errors="replace")
    assert proc.returncode == 0
    assert "Web console" in output
    assert "Probe this machine only" in output


# --- report three-state English output ----------------------------------------


def test_report_three_states_in_english(tmp_path: Path) -> None:
    with language("en"):
        # CANNOT_RUN: vLLM rule blocks on Windows.
        blocked_report = make_report(
            scan=make_scan([Dependency(name="vllm", source="requirements.txt")]),
            profile=make_profile(os_name="Windows"),
        )
        assert blocked_report.overall.value == "cannot_run"
        assert blocked_report.language == "en"
        assert blocked_report.overall_reason.startswith("Blocking verdict:")
        blocked_html = render_html_report(blocked_report)
        assert '<html lang="en">' in blocked_html
        assert "vLLM does not officially support native Windows" in blocked_html
        assert "Fix:" in blocked_html
        buf = io.StringIO()
        render_report(Console(file=buf, width=140), blocked_report)
        text = buf.getvalue()
        assert "Verdicts" in text
        assert "Suggested fixes" in text
        assert "判定明细" not in text

        # UNKNOWN: static analysis only.
        unknown_report = make_report()
        assert unknown_report.overall.value == "unknown"
        assert "Real verification was not performed" in unknown_report.overall_reason
        unknown_html = render_html_report(unknown_report)
        assert '<html lang="en">' in unknown_html
        assert "Real verification was not performed" in unknown_html
        buf = io.StringIO()
        render_report(Console(file=buf, width=140), unknown_report)
        assert "Real verification was not performed" in buf.getvalue()

        # RUNS: all required checkpoints passed.
        checkpoints = [
            Checkpoint(
                id="venv",
                title="Create throwaway environment (uv venv)",
                state=CheckpointState.PASS,
                seconds=0.4,
            ),
            Checkpoint(
                id="install",
                title="Install dependencies (uv pip install)",
                state=CheckpointState.PASS,
                seconds=1.2,
            ),
        ]
        runs_report = make_report(
            scan=make_scan([]),
            profile=make_profile(),
            checkpoints=checkpoints,
            verify_performed=True,
        )
        assert runs_report.overall.value == "runs"
        assert runs_report.overall_reason == "All required checkpoints passed"
        runs_html = render_html_report(runs_report)
        assert '<html lang="en">' in runs_html
        assert "Verification checkpoints" in runs_html
        assert "All required checkpoints passed" in runs_html
        path = tmp_path / "report-en.html"
        write_html_report(runs_report, path)
        assert path.read_text(encoding="utf-8") == runs_html
        buf = io.StringIO()
        render_report(Console(file=buf, width=140), runs_report)
        console_text = buf.getvalue()
        assert "Verification checkpoints" in console_text
        assert "All required checkpoints passed" in console_text
        assert "真实验证检查点" not in console_text


def test_report_default_chinese_unchanged() -> None:
    report = make_report(
        scan=make_scan([]),
        profile=make_profile(),
        checkpoints=[Checkpoint(id="venv", title="创建临时环境", state=CheckpointState.PASS)],
        verify_performed=True,
    )
    assert report.language == "zh"
    html = render_html_report(report)
    assert '<html lang="zh-CN">' in html
    assert "判定明细" in html
    assert "真实验证检查点" in html
    assert "全部必需检查点通过" in report.overall_reason


# --- Web API: language switching & isolation ----------------------------------


def _app(tmp_path: Path | None = None, *, default_lang: str | None = None) -> WebApp:
    base = tmp_path or Path.cwd()
    app, _token = build_app(workdir=str(base / ".envdoctor"), token=TOKEN, default_lang=default_lang)
    return app


def _wait_job(app: WebApp, job_id: str, *, lang: str | None = None, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    payload: dict = {}
    while time.time() < deadline:
        payload = json.loads(app.get(f"/api/jobs/{job_id}", token=TOKEN, lang=lang).body.decode("utf-8"))
        if payload["state"] in {"done", "failed"}:
            return payload
        time.sleep(0.1)
    raise AssertionError(f"job did not finish: {payload}")


def test_web_job_and_report_switch_language(tmp_path: Path, projects_dir: Path) -> None:
    app = _app(tmp_path)
    response = app.post(
        "/api/jobs",
        body={"kind": "analyze", "target": _clean_uv(projects_dir), "lang": "en"},
        token=TOKEN,
    )
    assert response.status == 202
    job_id = json.loads(response.body.decode("utf-8"))["id"]
    payload = _wait_job(app, job_id, lang="en")
    assert payload["state"] == "done", payload.get("error")
    assert payload["phase"] == "Done"
    logs = "\n".join(payload["logs"])
    assert "Scanning target:" in logs
    assert "Report written:" in logs
    run_id = payload["result"]["run_id"]

    en_report = json.loads(app.get(f"/api/runs/{run_id}", token=TOKEN, lang="en").body.decode("utf-8"))
    assert en_report["language"] == "en"
    assert any("Python version satisfies the requirement" in v["title"] for v in en_report["verdicts"])
    assert "未执行真实验证" not in en_report["overall_reason"]

    zh_report = json.loads(app.get(f"/api/runs/{run_id}", token=TOKEN, lang="zh").body.decode("utf-8"))
    assert zh_report["language"] == "zh"
    assert any("Python 版本满足要求" in v["title"] for v in zh_report["verdicts"])
    assert "未执行真实验证" in zh_report["overall_reason"]

    en_html = app.get(f"/api/runs/{run_id}/report.html", token=TOKEN, lang="en").body.decode("utf-8")
    assert '<html lang="en">' in en_html
    assert "Verdicts" in en_html
    assert "Python version satisfies the requirement" in en_html
    zh_html = app.get(f"/api/runs/{run_id}/report.html", token=TOKEN, lang="zh").body.decode("utf-8")
    assert '<html lang="zh-CN">' in zh_html
    assert "判定明细" in zh_html
    assert "Python 版本满足要求" in zh_html
    # default (no lang) is Chinese
    default_body = app.get(f"/api/runs/{run_id}", token=TOKEN).body.decode("utf-8")
    assert json.loads(default_body)["language"] == "zh"


def test_web_api_error_messages_localized(tmp_path: Path) -> None:
    app = _app(tmp_path)
    zh = app.get("/api/machine", token=None, lang="zh")
    assert zh.status == 403
    assert "缺少或错误的访问令牌" in zh.body.decode("utf-8")
    en = app.get("/api/machine", token=None, lang="en")
    assert en.status == 403
    assert "Missing or invalid access token" in en.body.decode("utf-8")

    consent_zh = app.post("/api/jobs", body={"kind": "verify", "run_id": "whatever"}, token=TOKEN, lang="zh")
    assert "需要显式同意" in consent_zh.body.decode("utf-8")
    consent_en = app.post("/api/jobs", body={"kind": "verify", "run_id": "whatever"}, token=TOKEN, lang="en")
    assert "explicit consent is required" in consent_en.body.decode("utf-8")


def test_web_concurrent_requests_keep_language_isolated(tmp_path: Path, projects_dir: Path) -> None:
    app = _app(tmp_path)
    response = app.post("/api/jobs", body={"kind": "analyze", "target": _clean_uv(projects_dir)}, token=TOKEN)
    job_id = json.loads(response.body.decode("utf-8"))["id"]
    payload = _wait_job(app, job_id)
    run_id = payload["result"]["run_id"]

    def fetch(lang: str) -> tuple[str, str, str]:
        body = app.get(f"/api/runs/{run_id}", token=TOKEN, lang=lang).body.decode("utf-8")
        report = json.loads(body)
        html = app.get(f"/api/runs/{run_id}/report.html", token=TOKEN, lang=lang).body.decode("utf-8")
        return report["language"], report["verdicts"][0]["title"], html

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, "en" if index % 2 == 0 else "zh") for index in range(24)]
        results = [future.result(timeout=60) for future in futures]
    for index, (report_lang, title, html) in enumerate(results):
        if index % 2 == 0:
            assert report_lang == "en"
            assert "Python version satisfies the requirement" in title
            assert '<html lang="en">' in html
        else:
            assert report_lang == "zh"
            assert "Python 版本满足要求" in title
            assert '<html lang="zh-CN">' in html


def test_web_index_page_has_language_switcher(tmp_path: Path) -> None:
    app = _app(tmp_path)
    body = app.get("/", token=TOKEN, lang="en").body.decode("utf-8")
    assert TOKEN in body
    assert "__ENVDOCTOR_LANG__" not in body
    assert 'data-default-lang="en"' in body
    assert 'id="lang-select"' in body
    assert "envdoctor.lang" in body  # localStorage persistence key
    assert "X-Envdoctor-Lang" in body
    assert "Web console" in body
    assert "http://" not in body.replace("http://www.w3.org", "")


@pytest.fixture
def live_server(tmp_path: Path):
    app = _app(tmp_path)
    server = WebConsoleServer(("127.0.0.1", 0), app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[0], server.server_address[1]
    yield f"http://{host}:{port}", app
    server.shutdown()
    server.server_close()


def test_http_language_query_and_header(live_server) -> None:
    base, _app_obj = live_server
    with httpx.Client(timeout=10.0, trust_env=False) as client:
        default = client.get(f"{base}/api/machine", headers={"X-Envdoctor-Token": TOKEN}).json()
        assert default["lang"] == "zh"
        by_query = client.get(f"{base}/api/machine?lang=en", headers={"X-Envdoctor-Token": TOKEN}).json()
        assert by_query["lang"] == "en"
        by_header = client.get(
            f"{base}/api/machine",
            headers={"X-Envdoctor-Token": TOKEN, "X-Envdoctor-Lang": "en"},
        ).json()
        assert by_header["lang"] == "en"
        rejected = client.get(
            f"{base}/api/machine?lang=en",
            headers={"X-Envdoctor-Token": TOKEN, "Host": "evil.example.com"},
        )
        assert rejected.status_code == 403
        assert "Only loopback Host headers are accepted" in rejected.text
