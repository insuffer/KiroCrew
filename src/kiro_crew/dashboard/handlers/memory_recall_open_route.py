"""``GET /api/memory/recall?mode=open&id=<memory id>``: one memory and its source turns.

Reached only from :func:`memory_member.api_memory_recall`, after that route has
authenticated the caller, refused a temporary or read-blocked session and taken
the store from the caller's own session binding. This module adds no auth and
no store choice of its own; the source-session checks are in
:mod:`kiro_crew.memory_recall_open`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from aiohttp import web

from kiro_crew._sqlite_compat import sqlite3
from kiro_crew.memory_recall_open import (
    NOTICE_MEMBER_ONLY,
    NOTICE_NOTEBOOK,
    bound_turns,
    open_global,
    open_memory,
)

from ._shared import _redact_memory_field

#: Longest memory id accepted: a fact id is ``key:`` plus a key, an episode a uuid.
MAX_MEMORY_ID = 512

_STATUS = {"memory_not_found": 404, "transcript_busy": 503}


async def open_response(
    request: web.Request,
    state: Any,
    name: str,
    store_for: Callable[[Any, str], Awaitable[Any]],
) -> web.Response:
    """Answer ``open`` from the caller's store *name*, opened through *store_for*."""
    record_id = request.query.get("id", "").strip()
    if not record_id or len(record_id) > MAX_MEMORY_ID:
        return web.json_response(
            {"error": "open needs the id of one memory.", "code": "invalid_memory_id"},
            status=400,
        )
    if record_id.startswith("markdown:"):
        return web.json_response({"notice": NOTICE_NOTEBOOK})
    try:
        tier = await store_for(state, name)
    except (OSError, sqlite3.Error):
        return web.json_response(
            {"error": "The member's memory is unavailable.", "code": "store_unavailable"},
            status=503,
        )
    if tier is None:
        return web.json_response({"notice": NOTICE_MEMBER_ONLY})
    if getattr(tier, "algorithm_version", "") != "v2":
        payload = await asyncio.to_thread(open_global, tier, record_id)
    else:
        session = request.headers.get("X-Session-Key", "")
        payload = await asyncio.to_thread(
            open_memory, getattr(state, "conversation_log", None), tier, name, record_id, session
        )
    status = _STATUS.get(str(payload.get("code", "")), 200)
    return web.json_response(redacted_and_bounded(payload), status=status)


def redacted_and_bounded(payload: dict) -> dict:
    """*payload* as it leaves: redacted whole, then each turn cut to its bound."""
    return bound_turns(_redact_memory_field(payload))
