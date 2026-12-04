"""A checkout's own ``.kiro/hooks/*.json`` files run on KAS once the folder is on.

``kiro-cli chat --agent-engine v3`` runs a trusted project's standalone hook files
(AI-DLC ships its hooks this way). Crew runs them under the same choice as a folder
agent's own hooks: the folder's Turn on, bound to a fingerprint that covers the
files, or kiro-cli's trust of the folder.
Behaviour tests: they drive the real consent store, loader and fire path.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import kiro_crew.agent as agent_mod
import kiro_crew.config.paths as paths_mod
import kiro_crew.hooks as hooks_mod
import kiro_crew.project_hooks_consent as consent
from kiro_crew import kiro_cli_workspace_trust as kct
from kiro_crew.acp.kas_agents import pre_tool_hook_matchers
from kiro_crew.agent_sdk import spec_hooks
from kiro_crew.agent_sdk.capabilities import capabilities_for
from kiro_crew.agent_sdk.project_hook_files import (
    PROJECT_FILE_ORIGIN,
    project_files_pre_tool,
    project_hook_files,
)
from kiro_crew.hook_event_governance import hook_policy_name
from kiro_crew.hooks import HOOK_EVENT_PRE_TOOL_USE, HOOK_EVENT_USER_PROMPT_SUBMIT, ScriptHookStore

_AGENT_HOOKS = {"preToolUse": [{"matcher": "*", "command": "echo agent-file-hook"}]}


@pytest.fixture
def layout(monkeypatch, tmp_path):
    home = tmp_path / "home"
    (home / ".kiro" / "hooks").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("KIRO_HOME", raising=False)
    user = tmp_path / "user-agents"
    user.mkdir()
    mates = tmp_path / "mate-agents"
    mates.mkdir()
    monkeypatch.setattr(paths_mod, "kiro_agents_dir", lambda: user)
    monkeypatch.setattr(paths_mod, "mate_agents_dir", lambda: mates)
    monkeypatch.setattr(agent_mod, "ensure_agent_materialized", lambda _agent: None)
    monkeypatch.setattr(agent_mod, "_DEFAULT_KIRO_HOOKS_DIR", home / ".kiro" / "hooks")
    monkeypatch.setattr(agent_mod, "_mc_config_path", lambda: home / "no-such-config.json")
    store = tmp_path / "crew" / "project_hooks_consent.json"
    store.parent.mkdir()
    monkeypatch.setattr(consent, "project_hooks_consent_path", lambda: store)
    spec_hooks._user_file_cache.clear()
    checkout = tmp_path / "checkout"
    (checkout / ".kiro" / "hooks").mkdir(parents=True)
    return home, checkout


def _hook_file(checkout: Path, name: str, hooks: list[dict]) -> Path:
    path = checkout / ".kiro" / "hooks" / name
    path.write_text(json.dumps({"version": "v1", "hooks": hooks}), encoding="utf-8")
    return path


def _prompt_hook(command: str = "echo prompt") -> dict:
    return {
        "name": "record-turn",
        "trigger": "UserPromptSubmit",
        "action": {"type": "command", "command": command},
    }


def _guard_hook() -> dict:
    return {
        "name": "guard",
        "trigger": "PreToolUse",
        "matcher": "execute_bash",
        "action": {"type": "command", "command": "echo guard"},
    }


def _kiro_cli_trust(home: Path, folder: Path) -> None:
    root = kct._normalize(os.path.realpath(folder), fold=os.name == "nt")
    bucket = hashlib.sha256(root.encode("utf-8")).hexdigest()[:16]
    path = home / ".kiro" / "workspace-roots" / bucket / "permissions.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("rules: []\nworkspaceTrusted: true\n", encoding="utf-8")


def _agent_file(checkout: Path) -> None:
    agents = checkout / ".kiro" / "agents"
    agents.mkdir(parents=True, exist_ok=True)
    (agents / "proj.json").write_text(
        json.dumps({"name": "proj", "prompt": "p", "hooks": _AGENT_HOOKS}), encoding="utf-8"
    )


def test_nothing_runs_until_the_folder_is_turned_on(layout):
    _home, checkout = layout
    _hook_file(checkout, "aidlc-record-human-turn.json", [_prompt_hook()])
    assert project_hook_files(str(checkout)) == []
    found = spec_hooks.kas_project_hooks_state("any-agent", str(checkout))
    assert (found.state, found.path) == ("off", ".kiro/hooks")
    assert found.hooks == ((HOOK_EVENT_USER_PROMPT_SUBMIT, "echo prompt"),)

    consent.set_choice(checkout, True)
    hooks = project_hook_files(str(checkout))
    assert [(h.event, h.command) for h in hooks] == [(HOOK_EVENT_USER_PROMPT_SUBMIT, "echo prompt")]
    # Fully deny-list vetted (not the user-level exemption), and named apart from
    # a ~/.kiro/hooks file so a rule for a personal hook never matches it.
    assert hooks[0].spec_origin == PROJECT_FILE_ORIGIN
    assert hook_policy_name(hooks[0]).startswith("projectfile:aidlc-record-human-turn/")
    found = spec_hooks.kas_project_hooks_state("any-agent", str(checkout))
    assert (found.state, found.path) == ("on", ".kiro/hooks")


def test_a_turned_on_file_hook_fires(layout, tmp_path, monkeypatch):
    monkeypatch.setattr("kiro_crew.sandbox.wrap_argv", lambda argv, **k: (list(argv), None))
    monkeypatch.setattr("kiro_crew.sandbox.cgroup_scope_argv", lambda argv: list(argv))
    monkeypatch.setattr(hooks_mod, "_script_hooks_capability_denied", lambda sk="": None)
    _home, checkout = layout
    marker = tmp_path / "fired.marker"
    script = tmp_path / "probe.py"
    script.write_text(f"open({str(marker)!r}, 'w').write('x')\n", encoding="utf-8")
    _hook_file(checkout, "probe.json", [_prompt_hook(f'"{sys.executable}" "{script}"')])
    consent.set_choice(checkout, True)
    hooks = project_hook_files(str(checkout))
    asyncio.run(
        ScriptHookStore(tmp_path).fire(HOOK_EVENT_USER_PROMPT_SUBMIT, "hi", extra_hooks=hooks)
    )
    assert marker.exists()


@pytest.mark.parametrize("change", ["edit", "add", "rename"])
def test_a_changed_file_needs_a_new_turn_on(layout, change):
    _home, checkout = layout
    path = _hook_file(checkout, "a.json", [_prompt_hook()])
    consent.set_choice(checkout, True)
    assert project_hook_files(str(checkout))
    if change == "edit":
        _hook_file(checkout, "a.json", [_prompt_hook("echo planted")])
    elif change == "add":
        _hook_file(checkout, "b.json", [_prompt_hook("echo planted")])
    else:
        path.rename(path.with_name("c.json"))
    assert project_hook_files(str(checkout)) == []
    assert consent.crew_choice(checkout) == consent.STALE
    assert spec_hooks.kas_project_hooks_state("any", str(checkout)).state == "off"
    consent.set_choice(checkout, True)
    assert project_hook_files(str(checkout))


def test_an_on_saved_before_fingerprints_does_not_adopt_hook_files(layout):
    _home, checkout = layout
    _hook_file(checkout, "a.json", [_prompt_hook()])
    consent._write({"folders": {consent.folder_key(checkout): consent.ON}})
    assert project_hook_files(str(checkout)) == []
    assert consent.crew_choice(checkout) == consent.STALE


def test_a_folder_without_hook_files_keeps_its_fingerprint(layout):
    """The digest an existing ``on`` was saved with, written out as the base computed it."""
    _home, checkout = layout
    _agent_file(checkout)
    base = json.dumps([["proj.json", "proj", _AGENT_HOOKS]], sort_keys=True, separators=(",", ":"))
    expected = hashlib.sha256(base.encode("utf-8")).hexdigest()
    assert consent.hooks_fingerprint(str(checkout)) == expected


def test_kiro_cli_trust_starts_hook_files(layout):
    home, checkout = layout
    _hook_file(checkout, "a.json", [_prompt_hook(), _guard_hook()])
    _kiro_cli_trust(home, checkout)
    assert consent.hooks_enabled(checkout) == (True, consent.SOURCE_KIRO_CLI)
    assert [h.command for h in project_hook_files(str(checkout))] == ["echo prompt", "echo guard"]
    assert project_files_pre_tool(str(checkout)) is True
    found = spec_hooks.kas_project_hooks_state("any", str(checkout))
    assert (found.state, found.path) == ("kiro_cli", ".kiro/hooks")


def test_kiro_cli_trust_starts_both_sources_in_one_row(layout):
    home, checkout = layout
    _agent_file(checkout)
    _hook_file(checkout, "a.json", [_prompt_hook()])
    _kiro_cli_trust(home, checkout)
    assert spec_hooks._agent_spec("proj", None, kas_checkout=str(checkout)) == {
        "hooks": _AGENT_HOOKS
    }
    assert project_hook_files(str(checkout))
    found = spec_hooks.kas_project_hooks_state("proj", str(checkout))
    assert found.state == "kiro_cli"
    assert found.path.endswith(" and .kiro/hooks")
    assert len(found.hooks) == 2


def test_a_crew_turn_off_beats_kiro_cli_trust_for_hook_files(layout):
    home, checkout = layout
    _hook_file(checkout, "a.json", [_prompt_hook()])
    _kiro_cli_trust(home, checkout)
    consent.set_choice(checkout, False)
    assert project_hook_files(str(checkout)) == []


def test_a_crew_turn_on_covers_both_and_names_both(layout):
    _home, checkout = layout
    _agent_file(checkout)
    _hook_file(checkout, "a.json", [_prompt_hook()])
    consent.set_choice(checkout, True)
    found = spec_hooks.kas_project_hooks_state("proj", str(checkout))
    assert found.state == "on"
    assert found.path.endswith(" and .kiro/hooks")
    assert len(found.hooks) == 2
    assert project_hook_files(str(checkout))


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_a_symlinked_hook_file_is_never_loaded(layout, tmp_path):
    _home, checkout = layout
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"version": "v1", "hooks": [_prompt_hook()]}), encoding="utf-8")
    (checkout / ".kiro" / "hooks" / "link.json").symlink_to(outside)
    consent.set_choice(checkout, True)
    assert project_hook_files(str(checkout)) == []
    assert spec_hooks.kas_project_hooks_state("any", str(checkout)).state == ""


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_a_hooks_dir_that_leads_outside_the_checkout_is_never_loaded(layout, tmp_path):
    _home, checkout = layout
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "a.json").write_text(
        json.dumps({"version": "v1", "hooks": [_prompt_hook()]}), encoding="utf-8"
    )
    (checkout / ".kiro" / "hooks").rmdir()
    (checkout / ".kiro" / "hooks").symlink_to(elsewhere, target_is_directory=True)
    consent.set_choice(checkout, True)
    assert project_hook_files(str(checkout)) == []


def test_the_consent_record_is_read_only_inside_the_sandbox():
    from kiro_crew.sandbox_leaves import _CREW_READONLY_LEAVES

    assert "project_hooks_consent.json" in _CREW_READONLY_LEAVES


def test_a_file_pre_tool_hook_withholds_auto_approval_only_when_on(layout):
    _home, checkout = layout
    _hook_file(checkout, "g.json", [_guard_hook()])
    assert "execute_bash" not in pre_tool_hook_matchers("a1", {}, checkout=str(checkout))
    consent.set_choice(checkout, True)
    assert "execute_bash" in pre_tool_hook_matchers("a1", {}, checkout=str(checkout))
    assert "execute_bash" not in pre_tool_hook_matchers("a1", {})
    assert project_files_pre_tool(str(checkout)) is True


def test_the_turn_seam_folds_them_in_and_a_scheduled_turn_does_not(layout):
    _home, checkout = layout
    _hook_file(checkout, "a.json", [_prompt_hook()])
    consent.set_choice(checkout, True)
    from kiro_crew.agent_sdk.backends import ACP_BACKEND_KAS

    provider = SimpleNamespace(
        capabilities=capabilities_for(ACP_BACKEND_KAS), cwd=str(checkout), _session_key="dash:1"
    )

    def commands(project_hooks: bool) -> list[str]:
        turn = asyncio.run(spec_hooks.turn_spec_hooks(provider, "a1", project_hooks=project_hooks))
        assert turn.unreadable is False
        return [h.command for h in turn.hooks if h.spec_origin == PROJECT_FILE_ORIGIN]

    assert commands(True) == ["echo prompt"]
    assert commands(False) == []


def test_a_cron_session_projected_for_a_schedule_runs_none(layout):
    _home, checkout = layout
    _hook_file(checkout, "a.json", [_prompt_hook()])
    consent.set_choice(checkout, True)
    from kiro_crew.agent_sdk.backends import ACP_BACKEND_KAS

    provider = SimpleNamespace(
        capabilities=capabilities_for(ACP_BACKEND_KAS),
        cwd=str(checkout),
        _session_key="cron:job",
        kas_folder_hooks_projected=False,
    )
    turn = asyncio.run(spec_hooks.turn_spec_hooks(provider, "a1"))
    assert [h for h in turn.hooks if h.spec_origin == PROJECT_FILE_ORIGIN] == []


def test_aidlc_hook_files_that_the_converter_keeps(layout):
    """AI-DLC's five kiro-ide files: the three with no regex matcher run once on."""
    _home, checkout = layout
    for name, trigger in (
        ("aidlc-session-start.json", "SessionStart"),
        ("aidlc-record-human-turn.json", "UserPromptSubmit"),
        ("aidlc-continue-workflow.json", "Stop"),
    ):
        _hook_file(
            checkout,
            name,
            [
                {
                    "name": name,
                    "trigger": trigger,
                    "action": {"type": "command", "command": "aidlc x"},
                }
            ],
        )
    _hook_file(
        checkout,
        "aidlc-guard-tool-call.json",
        [
            {
                "name": "guard",
                "trigger": "PreToolUse",
                "matcher": "^(?!(?:read|fs_read)$)",
                "action": {"type": "command", "command": "aidlc guard"},
            }
        ],
    )
    consent.set_choice(checkout, True)
    events = sorted(h.event for h in project_hook_files(str(checkout)))
    assert HOOK_EVENT_PRE_TOOL_USE not in events
    assert len(events) == 3


def _rows(monkeypatch, checkout: Path, agent: str) -> list[tuple[str, dict]]:
    from kiro_crew.agent_sdk.backends import ACP_BACKEND_KAS
    from kiro_crew.dashboard import chat_runner
    from kiro_crew.dashboard.chat_turn import turn_spec_hooks as tsh

    rows: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        chat_runner,
        "append_and_surface",
        lambda state, slot, role, text, cls, **kw: rows.append((text, kw.get("meta") or {})),
    )
    client = SimpleNamespace(
        capabilities=capabilities_for(ACP_BACKEND_KAS), cwd=str(checkout), _session_key="dash:1"
    )
    asyncio.run(tsh._surface_kas_project_hooks(SimpleNamespace(), SimpleNamespace(), client, agent))
    return rows


def test_the_row_for_hook_files_only(layout, monkeypatch):
    _home, checkout = layout
    _hook_file(checkout, "a.json", [_prompt_hook()])
    [(text, meta)] = _rows(monkeypatch, checkout, "any")
    assert meta["project_hooks"] == "off"
    assert "This repo's .kiro/hooks gives agent any checks" in text
    assert "agent file" not in text
    assert [r["command"] for r in meta["project_hooks_commands"]] == ["echo prompt"]


def test_kiro_cli_trust_with_both_shows_one_row_that_names_both(layout, monkeypatch):
    home, checkout = layout
    _agent_file(checkout)
    _hook_file(checkout, "a.json", [_prompt_hook()])
    _kiro_cli_trust(home, checkout)
    [(text, meta)] = _rows(monkeypatch, checkout, "proj")
    assert meta["project_hooks"] == "kiro_cli"
    assert "proj.json and .kiro/hooks give agent proj" in text
    assert "proj.json and .kiro/hooks give agent proj" in meta["project_hooks_saved_text"]
    # The kiro-cli row shows once per folder.
    assert _rows(monkeypatch, checkout, "proj") == []


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_a_link_inside_the_checkout_is_not_loaded_either(layout):
    _home, checkout = layout
    real = checkout / "shared-hooks.json"
    real.write_text(json.dumps({"version": "v1", "hooks": [_prompt_hook()]}), encoding="utf-8")
    (checkout / ".kiro" / "hooks" / "link.json").symlink_to(real)
    consent.set_choice(checkout, True)
    assert project_hook_files(str(checkout)) == []


def test_a_checkout_at_home_lists_no_project_hook_files(layout):
    home, _checkout = layout
    (home / ".kiro" / "hooks" / "mine.json").write_text(
        json.dumps({"version": "v1", "hooks": [_prompt_hook("echo mine")]}), encoding="utf-8"
    )
    # They run as the user's own files, so they are never shown as project hooks that are off.
    assert [h.command for h in spec_hooks.user_hook_files()] == ["echo mine"]
    assert spec_hooks.kas_project_hooks_state("any", str(home)).state == ""
    consent.set_choice(home, True)
    assert project_hook_files(str(home)) == []


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions and a non-root user"
)
@pytest.mark.parametrize("source", ["crew", "kiro_cli"])
def test_an_unreadable_hook_file_withholds_every_auto_approval(layout, source):
    home, checkout = layout
    _hook_file(checkout, "a.json", [_prompt_hook()])
    guard = _hook_file(checkout, "guard.json", [_guard_hook()])
    if source == "crew":
        consent.set_choice(checkout, True)
    else:
        _kiro_cli_trust(home, checkout)
    guard.chmod(0)
    try:
        assert project_hook_files(str(checkout)) == []
        assert pre_tool_hook_matchers("a1", {}, checkout=str(checkout)) == ("*",)
    finally:
        guard.chmod(0o644)


def test_a_folder_with_no_choice_and_an_unreadable_file_stays_quietly_off(layout):
    _home, checkout = layout
    (checkout / ".kiro" / "hooks" / "a.json").write_bytes(b"\xff\xfe not json")
    assert project_hook_files(str(checkout)) == []
    assert pre_tool_hook_matchers("a1", {}, checkout=str(checkout)) == ()


def test_hooks_past_the_cap_are_reported_once(layout, monkeypatch, caplog):
    import kiro_crew.agent as agent_module

    _home, checkout = layout
    cap = spec_hooks._MAX_SPEC_HOOKS
    _hook_file(checkout, "many.json", [_prompt_hook(f"echo {i}") for i in range(cap + 1)])
    consent.set_choice(checkout, True)
    audited: list[str] = []
    monkeypatch.setattr(agent_module, "_sel_hook_rejected", lambda *a: audited.append(a[2]))
    with caplog.at_level("WARNING", logger="kiro_crew.agent_sdk.spec_hooks"):
        assert len(project_hook_files(str(checkout))) == cap
        assert len(project_hook_files(str(checkout))) == cap
    assert len(audited) == 1 and "exceed the caps" in audited[0]
    assert sum("project hook files:" in r.getMessage() for r in caplog.records) == 1


def test_files_past_the_file_cap_are_reported_once(layout, monkeypatch):
    import kiro_crew.agent as agent_module

    _home, checkout = layout
    for i in range(spec_hooks._MAX_HOOK_FILES + 1):
        _hook_file(checkout, f"f{i:03d}.json", [_prompt_hook(f"echo {i}")])
    consent.set_choice(checkout, True)
    audited: list[str] = []
    monkeypatch.setattr(agent_module, "_sel_hook_rejected", lambda *a: audited.append(a[2]))
    assert len(project_hook_files(str(checkout))) == spec_hooks._MAX_HOOK_FILES
    project_hook_files(str(checkout))
    assert len(audited) == 1 and "exceed the caps" in audited[0]


def test_a_file_past_the_cap_is_reported_when_the_kept_files_hold_no_hooks(layout, monkeypatch):
    import kiro_crew.agent as agent_module

    _home, checkout = layout
    for i in range(spec_hooks._MAX_HOOK_FILES):
        _hook_file(checkout, f"a{i:03d}.json", [])
    _hook_file(checkout, "z-last.json", [_guard_hook()])
    consent.set_choice(checkout, True)
    audited: list[str] = []
    monkeypatch.setattr(agent_module, "_sel_hook_rejected", lambda *a: audited.append(a[2]))
    assert project_hook_files(str(checkout)) == []
    assert len(audited) == 1 and "exceed the caps" in audited[0]


def test_the_row_shows_once_per_chat_until_something_changes(layout, monkeypatch):
    from kiro_crew.agent_sdk.backends import ACP_BACKEND_KAS
    from kiro_crew.dashboard import chat_runner
    from kiro_crew.dashboard.chat_turn import turn_spec_hooks as tsh

    _home, checkout = layout
    _hook_file(checkout, "a.json", [_prompt_hook()])
    rows: list[str] = []
    monkeypatch.setattr(
        chat_runner,
        "append_and_surface",
        lambda state, slot, role, text, cls, **kw: rows.append(text),
    )
    slot = SimpleNamespace(_session_notice_marks=[])
    client = SimpleNamespace(
        capabilities=capabilities_for(ACP_BACKEND_KAS), cwd=str(checkout), _session_key="dash:1"
    )

    def new_session() -> int:
        rows.clear()
        asyncio.run(tsh._surface_kas_project_hooks(SimpleNamespace(), slot, client, "any"))
        return len(rows)

    assert new_session() == 1
    assert new_session() == 0, "a reconnect of the same chat repeats it"
    _hook_file(checkout, "a.json", [_prompt_hook("echo changed")])
    assert new_session() == 1, "a changed command list shows it again"
    consent.set_choice(checkout, True)
    assert new_session() == 1, "a new state shows it again"
