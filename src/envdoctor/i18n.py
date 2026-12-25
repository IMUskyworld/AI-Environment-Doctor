"""Lightweight bilingual (Simplified Chinese / English) text helper.

Default language is Chinese (``zh``); English (``en``) is opt-in. Resolution order:

    explicit ``--lang`` / request ``lang``  >  ``ENVDOCTOR_LANG``  >  config.toml ``language``  >  ``zh``

The active language lives in a :class:`contextvars.ContextVar` so concurrent web
requests and background jobs stay isolated (each HTTP request and each web job runs
inside :func:`language`). ``L(zh, en)`` picks the string for the active language.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token

ZH = "zh"
EN = "en"
LANGUAGES = (ZH, EN)
DEFAULT_LANGUAGE = ZH
LANG_ENV = "ENVDOCTOR_LANG"

_ALIASES = {
    "zh": ZH,
    "zh-cn": ZH,
    "zh-hans": ZH,
    "zh_cn": ZH,
    "cn": ZH,
    "chinese": ZH,
    "中文": ZH,
    "en": EN,
    "en-us": EN,
    "en-gb": EN,
    "en_us": EN,
    "english": EN,
}

_active: ContextVar[str | None] = ContextVar("envdoctor_language", default=None)


def normalize_language(value: str | None) -> str | None:
    """Return ``"zh"`` / ``"en"`` for a supported tag, else ``None``."""
    if value is None:
        return None
    token = str(value).strip().lower().replace("_", "-")
    return _ALIASES.get(token)


def env_language() -> str | None:
    return normalize_language(os.environ.get(LANG_ENV))


def resolve_language(*, explicit: str | None = None, config: str | None = None) -> str:
    """``explicit`` (CLI / request) > ``ENVDOCTOR_LANG`` > config.toml > ``zh``."""
    return normalize_language(explicit) or env_language() or normalize_language(config) or DEFAULT_LANGUAGE


def get_language() -> str:
    """The active language for this thread / async context."""
    current = _active.get()
    if current is not None:
        return current
    return env_language() or DEFAULT_LANGUAGE


def is_english(lang: str | None = None) -> bool:
    return (normalize_language(lang) or get_language()) == EN


def html_lang(lang: str | None = None) -> str:
    return "en" if (normalize_language(lang) or get_language()) == EN else "zh-CN"


def set_language(lang: str | None) -> Token[str | None]:
    """Activate ``lang`` in the current context and return a reset token."""
    return _active.set(normalize_language(lang) or env_language() or DEFAULT_LANGUAGE)


def reset_language(token: Token[str | None]) -> None:
    _active.reset(token)


@contextmanager
def language(lang: str | None) -> Iterator[str]:
    """Run the block with ``lang`` active (``None`` → resolve from env / default)."""
    token = set_language(lang)
    try:
        yield normalize_language(lang) or env_language() or DEFAULT_LANGUAGE
    finally:
        reset_language(token)


@contextmanager
def use_language(*, explicit: str | None = None, config: str | None = None) -> Iterator[str]:
    """Resolve the language from all sources (except config file I/O) and activate it."""
    resolved = resolve_language(explicit=explicit, config=config)
    with language(resolved) as active:
        yield active


def L(zh: str, en: str, *, lang: str | None = None) -> str:
    """Pick the Chinese (default) or English text for the active language."""
    return en if is_english(lang) else zh
