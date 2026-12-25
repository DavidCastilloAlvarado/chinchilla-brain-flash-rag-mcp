"""Pre-search freshness checks and the explicit freshness check/refresh path."""

from __future__ import annotations

import math
import threading
from datetime import UTC, datetime
from typing import Any

from .config import Config
from .errors import FlashRagError, NotInitialized
from .index import refresh, validate_index_model
from .store import Store
from .utils import atomic_write_json, now_rfc3339, parse_timestamp, read_json_file

_background_guard = threading.Lock()
_background_threads: dict[str, threading.Thread] = {}


def index_age_days(meta: dict[str, Any]) -> float | None:
    updated = parse_timestamp(meta.get("updated"))
    if updated is None:
        return None
    elapsed = (datetime.now(UTC) - updated).total_seconds()
    return max(0.0, elapsed / 86_400.0)


def _load_state(store: Store) -> dict[str, Any]:
    state = read_json_file(store.freshness_path, {})
    return state if isinstance(state, dict) else {}


def _save_state(store: Store, state: dict[str, Any]) -> None:
    atomic_write_json(store.freshness_path, state)


def background_refresh_running(cfg: Config) -> bool:
    key = str(cfg.data_dir)
    with _background_guard:
        thread = _background_threads.get(key)
        return thread is not None and thread.is_alive()


def _error_text(cfg: Config, exc: BaseException) -> str:
    message = str(exc) or exc.__class__.__name__
    if cfg.api_key:
        message = message.replace(cfg.api_key, "***")
    return message[:1000]


def _background_refresh(cfg: Config, key: str) -> None:
    store = Store(cfg.data_dir)
    try:
        refresh(cfg)
    except Exception as exc:  # noqa: BLE001 - background errors are recorded for status
        state = _load_state(store)
        state.update(
            {
                "refreshed": False,
                "stale": True,
                "last_error": _error_text(cfg, exc),
                "last_refresh_finished": now_rfc3339(),
            }
        )
        _save_state(store, state)
    else:
        state = _load_state(store)
        state.update(
            {
                "refreshed": True,
                "stale": False,
                "last_error": None,
                "last_refresh_finished": now_rfc3339(),
            }
        )
        _save_state(store, state)
    finally:
        with _background_guard:
            _background_threads.pop(key, None)


def _start_background_refresh(cfg: Config) -> bool:
    key = str(cfg.data_dir)
    with _background_guard:
        existing = _background_threads.get(key)
        if existing is not None and existing.is_alive():
            return False
        thread = threading.Thread(
            target=_background_refresh,
            args=(cfg, key),
            name="chinchilla-rag-refresh",
            daemon=True,
        )
        _background_threads[key] = thread
    try:
        thread.start()
    except Exception:
        with _background_guard:
            _background_threads.pop(key, None)
        raise
    return True


def freshness_state(cfg: Config) -> dict[str, Any] | None:
    store = Store(cfg.data_dir)
    if not store.initialized():
        return None
    state = _load_state(store)
    if not state:
        return None
    return {
        "last_checked": state.get("last_checked"),
        "stale": state.get("stale"),
        "refreshed": state.get("refreshed"),
        "index_age_days": state.get("index_age_days"),
        "refreshing": background_refresh_running(cfg),
        "last_refresh_finished": state.get("last_refresh_finished"),
        "last_error": state.get("last_error"),
    }


def _checked_recently(state: dict[str, Any], cfg: Config) -> bool:
    last_checked = parse_timestamp(state.get("last_checked"))
    if last_checked is None:
        return False
    elapsed_hours = (datetime.now(UTC) - last_checked).total_seconds() / 3600.0
    return elapsed_hours < cfg.auto_refresh_check_interval_hours


def maybe_auto_refresh(cfg: Config, *, background: bool = False) -> dict[str, Any]:
    store = Store(cfg.data_dir)
    if not store.initialized():
        return {
            "checked": False,
            "refreshed": False,
            "stale": False,
            "index_age_days": None,
            "updated": None,
            "stats": None,
            "background": background,
            "refresh_started": False,
            "refresh_in_progress": False,
        }
    validate_index_model(cfg, store)
    meta = store.load_meta()
    age = index_age_days(meta)
    updated = meta.get("updated")
    state = _load_state(store)

    if _checked_recently(state, cfg):
        return {
            "checked": False,
            "refreshed": False,
            "stale": bool(state.get("stale")),
            "index_age_days": age,
            "updated": updated,
            "stats": None,
            "background": background,
            "refresh_started": False,
            "refresh_in_progress": background and background_refresh_running(cfg),
        }

    if background and background_refresh_running(cfg):
        return {
            "checked": True,
            "refreshed": False,
            "stale": True,
            "index_age_days": age,
            "updated": updated,
            "stats": None,
            "background": True,
            "refresh_started": False,
            "refresh_in_progress": True,
        }

    stale = age is None or age > cfg.auto_refresh_max_age_days
    state = {
        "last_checked": now_rfc3339(),
        "stale": stale,
        "refreshed": False,
        "index_age_days": age,
        "last_error": None,
    }
    _save_state(store, state)

    if not stale:
        return {
            "checked": True,
            "refreshed": False,
            "stale": False,
            "index_age_days": age,
            "updated": updated,
            "stats": None,
            "background": background,
            "refresh_started": False,
            "refresh_in_progress": False,
        }

    if background:
        started = _start_background_refresh(cfg)
        return {
            "checked": True,
            "refreshed": False,
            "stale": True,
            "index_age_days": age,
            "updated": updated,
            "stats": None,
            "background": True,
            "refresh_started": started,
            "refresh_in_progress": background_refresh_running(cfg),
        }

    try:
        stats = refresh(cfg)
    except Exception as exc:
        state["last_error"] = _error_text(cfg, exc)
        state["last_refresh_finished"] = now_rfc3339()
        _save_state(store, state)
        raise
    state["refreshed"] = True
    state["stale"] = False
    state["last_error"] = None
    state["last_refresh_finished"] = now_rfc3339()
    _save_state(store, state)
    return {
        "checked": True,
        "refreshed": True,
        "stale": True,
        "index_age_days": age,
        "updated": updated,
        "stats": stats.as_dict(),
        "background": False,
        "refresh_started": False,
        "refresh_in_progress": False,
    }


def check_freshness_and_refresh(cfg: Config, max_age_days: float = 3.0) -> dict[str, Any]:
    if (
        isinstance(max_age_days, bool)
        or not isinstance(max_age_days, (int, float))
        or not math.isfinite(float(max_age_days))
        or float(max_age_days) <= 0
        or float(max_age_days) > 3650
    ):
        raise FlashRagError("max_age_days must be a finite number greater than 0 and at most 3650")
    store = Store(cfg.data_dir)
    if not store.initialized():
        raise NotInitialized(
            "The index has not been built yet. Run 'chinchilla-brain-flash-rag-mcp index' first."
        )
    validate_index_model(cfg, store)
    meta = store.load_meta()
    age = index_age_days(meta)
    updated = meta.get("updated")
    fresh = age is not None and age <= float(max_age_days)
    if fresh:
        return {
            "db_fresh": True,
            "updated": updated,
            "age_days": age,
            "max_age_days": float(max_age_days),
            "refreshed": False,
            "stats": None,
        }

    stats = refresh(cfg)
    return {
        "db_fresh": True,
        "updated": updated,
        "age_days": age,
        "max_age_days": float(max_age_days),
        "refreshed": True,
        "stats": stats.as_dict(),
    }
