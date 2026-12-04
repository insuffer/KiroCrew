"""A checkout's standalone ``.kiro/hooks/*.json`` hooks, run on KAS once the folder is on.

The files ``kiro-cli chat --agent-engine v3`` runs from a trusted project. They run
under the same per-folder choice as a folder agent's own ``hooks``
(:func:`kiro_crew.project_hooks_consent.consented_project_hook_files`): the owner's
Turn on in Crew, bound to a fingerprint that covers these files, or kiro-cli's trust
of the folder. Off, nothing here runs.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from kiro_crew.hooks import HOOK_EVENT_PRE_TOOL_USE, ScriptHook

logger = logging.getLogger("kiro_crew.agent_sdk.spec_hooks")

#: The ``spec_origin`` of a hook from a checkout's ``.kiro/hooks/*.json`` files. Not
#: ``"user"`` or ``"project"``: the shell deny list vets it in full, and it gets
#: the payload a ``~/.kiro/hooks`` file's hook gets.
PROJECT_FILE_ORIGIN = "project_file"


def project_hook_files(checkout: str | None, *, strict: bool = False) -> list[ScriptHook]:
    """*checkout*'s ``.kiro/hooks/*.json`` hooks as script hooks, when they may run.

    Taken from the scan the consent was checked against
    (:func:`kiro_crew.project_hooks_consent.consented_project_hook_files`). Each
    file is converted like a ``~/.kiro/hooks`` file
    (``spec_hooks.user_hook_files``), under its own governance name
    ``projectfile:<stem>``, so a rule written for a personal hook never matches a
    checkout's. Bounded by ``spec_hooks._MAX_SPEC_HOOKS``. A read failure degrades
    to no hooks, except under *strict*, which raises it so the auto-approve withhold
    can fail toward gating (``kas_agents.pre_tool_hook_matchers``).
    """
    if not checkout:
        return []
    from kiro_crew.project_hooks_consent import consented_project_hook_files

    try:
        names = _hook_file_names(checkout)
        if len(names) > _max_files():
            _audit_truncation(checkout, names)
        return _converted(checkout, consented_project_hook_files(checkout), names)
    except Exception:  # noqa: BLE001 - a hook-file read must never fail the turn
        if strict:
            raise
        logger.debug("project hook files could not be read", exc_info=True)
        return []


def _converted(
    checkout: str, files: list[tuple[str, list[Any]]], names: list[str] | None = None
) -> list[ScriptHook]:
    """*files*' hook documents as script hooks, each file converted once per content."""
    # circular import: spec_hooks imports this module's caller at load time.
    from kiro_crew.agent_sdk import spec_hooks

    out: list[ScriptHook] = []
    for name, documents in files:
        try:
            body = json.dumps(documents, sort_keys=True, default=str).encode()
        except (TypeError, ValueError):
            continue
        key = (f"project:{checkout}:{name}", hashlib.sha256(body).hexdigest())
        cached = spec_hooks._user_file_cache.get(key)
        if cached is None:
            agent_id = f"projectfile:{Path(name).stem}"
            cached = tuple(
                dataclasses.replace(h, spec_origin=PROJECT_FILE_ORIGIN)
                for h in spec_hooks._from_documents(agent_id, documents, [])
            )
            if len(spec_hooks._user_file_cache) >= spec_hooks._CACHE_MAX:
                spec_hooks._user_file_cache.clear()
                spec_hooks._user_file_doc_counts.clear()
            spec_hooks._user_file_cache[key] = cached
        for hook in cached:
            if len(out) >= spec_hooks._MAX_SPEC_HOOKS:
                if names is not None:
                    _audit_truncation(checkout, names)
                return out
            out.append(hook)
    return out


def _hook_file_names(checkout: str) -> list[str]:
    """The scan's own file list (``project_hooks_consent.hook_file_names``): the one list
    that decides whether a cap was passed and keys its one report."""
    from kiro_crew.project_hooks_consent import folder_key, hook_file_names

    key = folder_key(checkout)
    return [] if key is None else hook_file_names(key)


def _max_files() -> int:
    from kiro_crew.agent_sdk import spec_hooks

    return spec_hooks._MAX_HOOK_FILES


#: The file sets a cap truncation was already reported for, so it is said once.
_truncation_audited: set[str] = set()


def _audit_truncation(checkout: str, names: list[str]) -> None:
    """Warn and SEL-audit, once per folder and file-name list, that a cap dropped hooks.

    A dropped PreToolUse guard neither runs nor withholds auto-approval, so the cut
    is never silent. The number dropped is not counted: conversion stops at the cap.
    """
    from kiro_crew.agent import _sel_hook_rejected
    from kiro_crew.agent_sdk import spec_hooks

    key = hashlib.sha256(json.dumps([checkout, names]).encode()).hexdigest()
    if key in _truncation_audited:
        return
    if len(_truncation_audited) >= spec_hooks._CACHE_MAX:
        _truncation_audited.clear()
    _truncation_audited.add(key)
    reason = (
        f"project hook files exceed the caps (more than {spec_hooks._MAX_HOOK_FILES} "
        f"files or {spec_hooks._MAX_SPEC_HOOKS} hooks); the rest will not run or "
        "gate auto-approval"
    )
    logger.warning("project hook files: %s", reason)
    _sel_hook_rejected("project_hook_files", "caps", reason)


def listed_project_hook_files(checkout: str | None) -> list[ScriptHook]:
    """*checkout*'s ``.kiro/hooks/*.json`` hooks that WOULD run, whatever its choice.

    For the notice row, which lists the commands before the owner turns them on.
    Nothing fires from it: :func:`project_hook_files` reads the consented scan.
    """
    if not checkout:
        return []
    from kiro_crew.project_hooks_consent import project_hook_file_documents

    try:
        return _converted(checkout, project_hook_file_documents(checkout))
    except Exception:  # noqa: BLE001 - a notice read must never fail the turn
        logger.debug("project hook files could not be listed", exc_info=True)
        return []


def project_files_pre_tool(checkout: str | None) -> bool:
    """Whether *checkout*'s running ``.kiro/hooks`` files hold a PreToolUse hook."""
    return any(
        h.enabled and h.event == HOOK_EVENT_PRE_TOOL_USE and h.command.strip()
        for h in project_hook_files(checkout)
    )
