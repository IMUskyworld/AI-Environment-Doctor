"""Child-process execution with the Windows reality baked in.

Two lessons from LabBox (DEVELOPMENT.md §24) are encoded here:

* child output is decoded with UTF-8 first and GBK second — never assume UTF-8;
* a missing executable or a timeout is data (``CommandResult``), not an exception.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

# Variables a child process genuinely needs (Windows system paths, temp dirs,
# user profile/cache dirs and proxy settings). Credentials (API keys, tokens,
# secrets, passwords) are deliberately NOT inherited by build scripts or smoke
# commands (DEVELOPMENT.md §17.3).
_ENV_ALLOWLIST = {
    "PATH",
    "PATHEXT",
    "COMSPEC",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "OS",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "COMMONPROGRAMFILES",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "LANG",
    "LC_ALL",
    "PYTHONIOENCODING",
    "PYTHONUTF8",
    "UV_CACHE_DIR",
    "UV_PYTHON_INSTALL_DIR",
    "UV_INDEX_URL",
    "UV_DEFAULT_INDEX",
    "UV_EXTRA_INDEX_URL",
    "UV_LINK_MODE",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_PATH",
    "CUDA_HOME",
}

_SECRET_ENV_RE = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.IGNORECASE)
_URL_USERINFO_RE = re.compile(r"(\b[a-zA-Z][a-zA-Z0-9+.-]*://)[^/\s@]+@")
_URL_QUERY_SECRET_RE = re.compile(
    r"([?&](?:token|access_token|api_key|apikey|key|auth|password|secret)=)[^&\s]+",
    re.IGNORECASE,
)
_TOKEN_SHAPE_RES = (
    re.compile(r"\bghp_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
)


def redact_url(url: str) -> str:
    """Strip ``user:pass@`` from a URL string (e.g. an install index URL)."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    if parts.username is None and parts.password is None:
        return _URL_QUERY_SECRET_RE.sub(r"\1<redacted>", url)
    host = parts.hostname or ""
    netloc = f"{host}:{parts.port}" if parts.port else host
    return parts._replace(netloc=netloc).geturl()


def redact_secrets(text: str) -> str:
    """Redact URL credentials, secret query params and known token shapes."""
    if not text:
        return text
    text = _URL_USERINFO_RE.sub(r"\1<redacted>@", text)
    text = _URL_QUERY_SECRET_RE.sub(r"\1<redacted>", text)
    for pattern in _TOKEN_SHAPE_RES:
        text = pattern.sub("<redacted>", text)
    # Also mask literal values of sensitive environment variables if they appear
    # verbatim in compiler / installer output (values >= 8 chars to avoid noise).
    for name, value in os.environ.items():
        if value and len(value) >= 8 and _SECRET_ENV_RE.search(name) and value in text:
            text = text.replace(value, "<redacted>")
    return text


_UPPER_ENV_ALLOWLIST = {key.upper() for key in _ENV_ALLOWLIST}


def build_child_env(env_extra: dict[str, str] | None = None) -> dict[str, str]:
    """Minimal allowlisted environment for third-party child processes."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in _UPPER_ENV_ALLOWLIST and not _SECRET_ENV_RE.search(key)
    }
    env["GIT_TERMINAL_PROMPT"] = "0"  # never pop a credential prompt during install
    env.update(env_extra or {})
    return env


def decode_bytes(data: bytes) -> str:
    """Decode child output: UTF-8, then GBK (cp936 consoles), then lossy UTF-8."""
    for encoding in ("utf-8", "gbk"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


@dataclass
class CommandResult:
    argv: list[str]
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    seconds: float = 0.0
    error: str | None = None
    env_extra: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and self.error is None

    def tail(self, lines: int = 40) -> str:
        chunks: list[str] = []
        for name, text in (("stdout", self.stdout), ("stderr", self.stderr)):
            if text.strip():
                kept = "\n".join(text.strip().splitlines()[-lines:])
                chunks.append(f"[{name}]\n{kept}")
        if self.error:
            chunks.append(f"[error] {self.error}")
        return "\n".join(chunks)


def run_command(
    argv: list[str] | str,
    *,
    timeout_s: float = 30.0,
    cwd: str | None = None,
    env_extra: dict[str, str] | None = None,
    stdin_data: str | None = None,
) -> CommandResult:
    """Run a command, capturing bytes. Never raises for non-zero exits/timeouts.

    ``argv`` may be a raw command-line string (used for ``cmd /d /s /c "..."`` on
    Windows so ``list2cmdline`` cannot corrupt inner double quotes).
    """
    env = build_child_env(env_extra)
    display_argv = list(argv) if isinstance(argv, list) else [argv]
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            input=stdin_data.encode("utf-8") if stdin_data is not None else None,
            capture_output=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        return CommandResult(
            argv=display_argv,
            timed_out=True,
            stdout=decode_bytes(exc.stdout or b""),
            stderr=decode_bytes(exc.stderr or b""),
            seconds=time.perf_counter() - started,
        )
    except OSError as exc:  # missing executable, permission denied, ...
        return CommandResult(
            argv=display_argv,
            error=f"{type(exc).__name__}: {exc}",
            seconds=time.perf_counter() - started,
        )
    return CommandResult(
        argv=display_argv,
        returncode=proc.returncode,
        stdout=decode_bytes(proc.stdout),
        stderr=decode_bytes(proc.stderr),
        seconds=time.perf_counter() - started,
    )
