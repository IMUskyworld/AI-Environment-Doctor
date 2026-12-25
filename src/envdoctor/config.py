"""Configuration loading (DEVELOPMENT.md §16).

Search order: ``--config`` > ``./envdoctor.toml`` > user config. Environment
variables override file values. The LLM API key lives **only** in the
environment and is never part of the config model or any artifact.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator

from envdoctor.errors import CONFIG_INVALID, ConfigError
from envdoctor.i18n import L, normalize_language


class LlmConfig(BaseModel):
    """LLM 解释层配置。

    ``enabled`` 是显式开关：设为 ``false`` 时即使传了 ``--explain`` 也不调用 LLM；
    留空（``None``）表示跟随命令行 ``--explain``。
    """

    enabled: bool | None = None
    base_url: str | None = None
    model: str | None = None


class DefaultsConfig(BaseModel):
    index_url: str | None = None
    timeout_s: int | None = None  # None = auto（默认 600s，CUDA/PyTorch 项目 1800s）
    keep_env: bool = False


class EnvDoctorConfig(BaseModel):
    # 界面语言：zh（中文，默认）或 en（English）；也可用 ENVDOCTOR_LANG / --lang 覆盖
    language: str | None = None
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)

    @field_validator("language")
    @classmethod
    def _validate_language(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = normalize_language(value)
        if normalized is None:
            raise ValueError(f"unsupported language {value!r}: expected 'zh' or 'en'（仅支持 zh 或 en）")
        return normalized


def user_config_path() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "envdoctor" / "config.toml"
    return Path.home() / ".config" / "envdoctor" / "config.toml"


def find_config_path(explicit: str | None, cwd: Path | None = None) -> Path | None:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise ConfigError(
                L(f"配置文件不存在：{path}", f"Config file not found: {path}"),
                code=CONFIG_INVALID,
                details={"path": str(path)},
            )
        return path
    local = (cwd or Path.cwd()) / "envdoctor.toml"
    if local.is_file():
        return local
    fallback = user_config_path()
    return fallback if fallback.is_file() else None


def load_config(explicit_path: str | None = None, cwd: Path | None = None) -> EnvDoctorConfig:
    path = find_config_path(explicit_path, cwd)
    data: dict[str, object] = {}
    if path is not None:
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ConfigError(
                L(f"无法解析配置文件：{path}", f"Cannot parse config file: {path}"),
                code=CONFIG_INVALID,
                details={"path": str(path), "reason": f"{type(exc).__name__}: {exc}"},
            ) from exc
    try:
        config = EnvDoctorConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(
            L(f"配置文件字段无效：{path}", f"Invalid config file field(s): {path}"),
            code=CONFIG_INVALID,
            details={"path": str(path), "reason": exc.errors()[:5]},
        ) from exc
    _apply_env_overrides(config)
    return config


def _apply_env_overrides(config: EnvDoctorConfig) -> None:
    index_url = os.environ.get("ENVDOCTOR_INDEX_URL")
    if index_url:
        config.defaults.index_url = index_url
    base_url = os.environ.get("ENVDOCTOR_LLM_BASE_URL")
    if base_url:
        config.llm.base_url = base_url
    model = os.environ.get("ENVDOCTOR_LLM_MODEL")
    if model:
        config.llm.model = model
    enabled = os.environ.get("ENVDOCTOR_LLM_ENABLED")
    if enabled is not None:
        config.llm.enabled = enabled.strip().lower() not in {"0", "false", "no", "off"}
    language = normalize_language(os.environ.get("ENVDOCTOR_LANG"))
    if language is not None:
        config.language = language


def llm_api_key() -> str | None:
    """The API key is read from the environment at call time and never stored."""
    return os.environ.get("ENVDOCTOR_LLM_API_KEY") or None


def llm_ready(config: EnvDoctorConfig) -> tuple[bool, str]:
    """Return (ready, reason-when-not-ready) for the --explain layer."""
    if config.llm.enabled is False:
        return False, L(
            "配置中 llm.enabled = false，解释层已显式关闭",
            "llm.enabled = false in config; the explanation layer is explicitly disabled",
        )
    if not config.llm.base_url:
        return False, L(
            "未配置 LLM 端点（llm.base_url 或 ENVDOCTOR_LLM_BASE_URL）",
            "LLM endpoint not configured (llm.base_url or ENVDOCTOR_LLM_BASE_URL)",
        )
    if not config.llm.model:
        return False, L(
            "未配置 LLM 模型名（llm.model 或 ENVDOCTOR_LLM_MODEL）",
            "LLM model name not configured (llm.model or ENVDOCTOR_LLM_MODEL)",
        )
    if not llm_api_key():
        return False, L(
            "未配置 LLM API key（环境变量 ENVDOCTOR_LLM_API_KEY）",
            "LLM API key not configured (environment variable ENVDOCTOR_LLM_API_KEY)",
        )
    return True, ""
