from __future__ import annotations

import os
from pathlib import Path

from envdoctor.config import EnvDoctorConfig
from envdoctor.domain.enums import CheckpointState
from envdoctor.paths import RunLayout, WorkLayout
from envdoctor.probe.machine import probe_machine
from envdoctor.scan.scanner import scan_target
from envdoctor.subproc import build_child_env, redact_secrets, redact_url, run_command
from envdoctor.verify.planner import VerifyOptions, build_plan
from envdoctor.verify.runner import VerifyRunner


def test_build_child_env_strips_credentials_keeps_essentials(monkeypatch) -> None:
    monkeypatch.setenv("TEST_OPENAI_API_KEY", "sk-supersecretvalue123456789")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_1234567890abcdefghijklmnop")
    monkeypatch.setenv("ENVDOCTOR_LLM_API_KEY", "llm-secret-key")
    monkeypatch.setenv("MY_PASSWORD", "hunter2hunter2")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:10090")

    env = build_child_env({"PATH": "C:/venv/Scripts;" + os.environ.get("PATH", "")})
    upper_keys = {key.upper() for key in env}
    assert "TEST_OPENAI_API_KEY" not in upper_keys
    assert "GITHUB_TOKEN" not in upper_keys
    assert "ENVDOCTOR_LLM_API_KEY" not in upper_keys
    assert "MY_PASSWORD" not in upper_keys
    assert "PATH" in upper_keys
    assert "SYSTEMROOT" in upper_keys
    assert env.get("HTTP_PROXY") == "http://127.0.0.1:10090"
    assert env["GIT_TERMINAL_PROMPT"] == "0"


def test_build_child_env_allows_running_python_and_smoke(tmp_path: Path) -> None:
    result = run_command(["python", "-c", "import sys; print(sys.executable)"], timeout_s=15.0)
    assert result.ok, result.stderr


def test_redact_secrets_masks_urls_queries_and_tokens() -> None:
    assert redact_url("https://alice:s3cret@pypi.example/simple") == "https://pypi.example/simple"
    text = (
        "index https://bob:topsecret@repo.example/simple?token=abc123 failed; "
        "auth ghp_12345678901234567890abcdef and sk-1234567890abcdefghijklmnop"
    )
    clean = redact_secrets(text)
    assert "s3cret" not in clean and "topsecret" not in clean and "abc123" not in clean
    assert "ghp_12345678901234567890abcdef" not in clean
    assert "sk-1234567890abcdefghijklmnop" not in clean


def test_redact_secrets_masks_env_secret_values(monkeypatch) -> None:
    monkeypatch.setenv("FAKE_REGISTRY_TOKEN", "tok-live-998877665544")
    assert "tok-live-998877665544" not in redact_secrets("error: unauthorized with tok-live-998877665544")


def test_install_logs_redact_index_credentials(projects_dir: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CUSTOM_INDEX_SECRET", "superprivatepassword")
    secret_url = "https://user:superprivatepassword@127.0.0.1:1/simple"
    work = WorkLayout(tmp_path / ".envdoctor")
    scan = scan_target(str(projects_dir / "tiny-ml"), work=work)
    profile = probe_machine()
    plan = build_plan(scan, profile, VerifyOptions(index_url=secret_url), EnvDoctorConfig())
    from envdoctor.subproc import CommandResult

    def fake_runner(argv, *, timeout_s=30.0, cwd=None, env_extra=None, stdin_data=None):
        if isinstance(argv, list) and len(argv) >= 2 and argv[1] == "venv":
            env_dir = Path(argv[-1])
            (env_dir / "Scripts").mkdir(parents=True, exist_ok=True)
            (env_dir / "Scripts" / "python.exe").write_text("", encoding="utf-8")
            return CommandResult(argv=argv, returncode=0)
        return CommandResult(
            argv=argv if isinstance(argv, list) else [argv],
            returncode=1,
            stderr=f"401 Unauthorized fetching {secret_url} token=superprivatepassword",
        )

    runner = VerifyRunner(
        run=RunLayout(tmp_path / "run"),
        plan=plan,
        uv_path="C:/fake/uv.exe",
        runner=fake_runner,
        reachability=lambda url, **kw: True,
    )
    result = runner.run_checks()
    install = next(cp for cp in result.checkpoints if cp.id == "install")
    assert install.state == CheckpointState.FAIL
    log_text = Path(install.log_path or "").read_text(encoding="utf-8")
    assert "superprivatepassword" not in log_text
    assert "superprivatepassword" not in (install.detail or "")
