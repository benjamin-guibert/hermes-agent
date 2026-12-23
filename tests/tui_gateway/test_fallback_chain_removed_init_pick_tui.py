"""TUI/Desktop: a session agent built on a fallback pick (its primary had no usable credentials) must not
keep that route after the configured chain drops it.

The TUI picks the fallback before ``AIAgent`` construction (``_resolve_runtime_with_fallback``), so the
agent runs the pick as its own runtime and the per-turn chain refresh cannot move it. Turn admission
(``_sync_agent_fallback_with_config``) therefore rebuilds the session agent from the current config
when ``init_fallback_left_chain`` holds, the same predicate the messaging gateway evicts on. Drives the
real ``_make_agent``, the real ``AIAgent`` and a loopback provider; only credential resolution of the
primary is refused.
"""

from __future__ import annotations

import pytest
import json

from hermes_cli import runtime_provider
from hermes_cli.auth import AuthError
from tests.agent.test_fallback_chain_removed_route import NEW, OLD, PRIMARY, _entry, _turn, serve_loopback_provider
from tui_gateway import server

ONCE = "once-model"


@pytest.fixture
def provider():
    with serve_loopback_provider() as served:
        yield served


class _Tui:
    """One Desktop/TUI session against a temp profile whose primary has no credentials."""

    def __init__(self, monkeypatch, tmp_path, provider):
        self.provider, self.config, self.resolved = provider, tmp_path / "config.yaml", []
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HERMES_IGNORE_RULES", "1")
        monkeypatch.setattr(server, "_hermes_home", tmp_path)
        monkeypatch.setattr(server, "_get_db", lambda: None)
        monkeypatch.setattr(server, "_active_config_path", lambda: self.config)
        real = runtime_provider.resolve_runtime_provider

        def resolve(**kwargs):
            self.resolved.append(kwargs.get("target_model") or PRIMARY)
            if not kwargs.get("explicit_base_url"):
                raise AuthError("primary has no usable credentials")
            return real(**kwargs)

        monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", resolve)

    def chain(self, *models):
        """The operator's edit of ``fallback_providers`` in config.yaml (JSON is valid YAML)."""
        self.config.write_text(json.dumps({
            "model": {"default": PRIMARY, "provider": "openrouter"},
            "fallback_providers": [_entry(self.provider, m) for m in models]}), encoding="utf-8")

    def open(self):
        agent = server._make_agent("sid", "session-738", context_cwd_is_launch_artifact=False)
        return {"agent": agent, "session_key": "session-738"}

    def turn(self, session):
        """Turn admission's chain sync, then the turn on the session's agent."""
        self.resolved.clear()
        server._sync_agent_fallback_with_config("sid", session)
        return _turn(session["agent"], self.provider)


@pytest.fixture
def tui(monkeypatch, tmp_path, provider):
    return _Tui(monkeypatch, tmp_path, provider)


def test_l_removed_init_pick_is_rebuilt_primary_first_then_only_the_new_chain(tui):
    tui.chain(OLD)
    session = tui.open()
    stale = session["agent"]
    assert tui.turn(session)[1] == [OLD]

    tui.chain(NEW)
    _, calls = tui.turn(session)

    assert calls == [NEW]
    assert tui.resolved[:2] == [PRIMARY, NEW] and OLD not in tui.resolved
    assert session["agent"] is not stale


def test_l_removed_init_pick_with_an_empty_chain_fails_visibly_without_calling_it(tui):
    tui.chain(OLD)
    session = tui.open()
    tui.turn(session)

    tui.chain()
    tui.provider.calls.clear()
    with pytest.raises(AuthError):  # turn admission turns this into the turn's error frame
        tui.turn(session)

    assert tui.provider.calls == []
    assert tui.resolved == [PRIMARY]


def test_m_retained_init_pick_keeps_the_same_agent(tui):
    tui.chain(OLD, NEW)
    session = tui.open()
    agent = session["agent"]
    tui.turn(session)

    tui.chain(OLD)
    _, calls = tui.turn(session)

    assert calls == [OLD]
    assert session["agent"] is agent
    assert tui.resolved == []


def test_n_once_model_restore_keeps_the_init_pick_so_its_removal_still_rebuilds(tui):
    tui.chain(OLD)
    session = tui.open()
    agent = session["agent"]
    snapshot = server._snapshot_agent_model_runtime(agent)
    agent.switch_model(ONCE, "custom", api_key="k", base_url=tui.provider.url, api_mode="chat_completions")

    tui.chain(NEW)
    assert tui.turn(session)[1] == [ONCE]  # the explicit once selection is never rebuilt away
    assert session["agent"] is agent
    server._restore_agent_model_runtime(agent, snapshot)

    _, calls = tui.turn(session)

    assert OLD not in calls
    assert calls == [NEW]
