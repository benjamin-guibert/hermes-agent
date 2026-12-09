"""A fallback picked while the agent was built is never reused after the operator removes it.

When the primary has no usable credentials at construction (a missing login, an exhausted pool),
``walk_init_fallback_chain`` builds the agent on the first fallback entry that resolves, and the
primary snapshot is taken after that walk: the cached agent has no primary to restore. A
``fallback_providers`` edit that drops that entry must not leave the session on it: the gateway's
turn-start refresh (``_resolve_turn_agent`` -> ``_apply_fallback_chain_to_agent``) rebuilds the
agent from the current config, so the primary is resolved first, then only the configured chain,
else construction fails visibly. A pick the chain still lists keeps its cached agent.

Real ``AIAgent`` construction and ``run_conversation`` turns against the loopback provider of
``tests/agent/test_fallback_chain_removed_route.py``; the primary is a provider with no credentials
in the sandboxed test home, so no real provider is called.
"""

import threading
from collections import OrderedDict
from types import SimpleNamespace

import pytest

from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from run_agent import AIAgent
from tests.agent.test_fallback_chain_removed_route import NEW, OLD, PRIMARY, _entry, _turn, serve_loopback_provider

KEY = "agent:main:local:dm:desk"
# Unresolvable in the sandboxed test home (no key, no pool), so construction walks the chain.
PRIMARY_PROVIDER = "openrouter"


class _Gateway:
    """A gateway session over the real turn-start agent resolution; ``chain`` is config.yaml's list."""

    def __init__(self, server, monkeypatch, chain):
        self.server, self.chain, self.released, self.built = server, list(chain), [], []
        self.runner = SimpleNamespace(
            _agent_cache=OrderedDict(), _agent_cache_lock=threading.Lock(), persistence=None,
            _agent_config_signature=lambda *a, **k: "sig", _extract_cache_busting_config=lambda cfg: (),
            _init_cached_agent_for_turn=lambda agent, depth: None, _enforce_agent_cache_cap=lambda: None,
            _idle_compact_after_for_source=lambda *a: None,
            _refresh_fallback_model=lambda: [_entry(server, m) for m in self.chain],
            _apply_fallback_chain_to_agent=GatewayRunner._apply_fallback_chain_to_agent,
            _release_evicted_agent_soft=self.released.append,
            _spawn_release_thread=lambda fn, args, name, **kw: fn(*args),
        )
        ctx = SimpleNamespace(session_key=KEY, session_id="sid-1", source=None, _interrupt_depth=0,
                              user_config={}, enabled_toolsets=[], interim_assistant_messages_enabled=False)
        self.turn = TurnRunner(self.runner, ctx)
        monkeypatch.setattr(TurnRunner, "_skip_context_files", lambda self_, key: True)
        # The real build passes ``fallback_model=self._runner._refresh_fallback_model()`` (current config).
        monkeypatch.setattr(TurnRunner, "_build_fresh_agent", lambda self_, *a: self._build())

    def _build(self):
        agent = AIAgent(model=PRIMARY, provider=PRIMARY_PROVIDER, fallback_model=self.runner._refresh_fallback_model(),
                        enabled_toolsets=[], quiet_mode=True, skip_context_files=True, skip_memory=True)
        agent.compression_enabled = False
        self.built.append(agent)
        return agent

    def agent_for_turn(self):
        agent, _reused = self.turn._resolve_turn_agent({"model": PRIMARY, "runtime": {}}, "local", None, 10, None, {})
        return agent


@pytest.fixture
def provider():
    with serve_loopback_provider() as server:
        yield server


@pytest.fixture
def resolved(monkeypatch):
    """Every provider the agent asks the router to resolve, in order (the real router still answers)."""
    import agent.auxiliary_client as aux
    seen, real = [], aux.resolve_provider_client

    def spy(provider_name, *a, **k):
        seen.append((str(provider_name), k.get("model")))
        return real(provider_name, *a, **k)
    monkeypatch.setattr(aux, "resolve_provider_client", spy)
    return seen


def _session_on_init_pick(server, monkeypatch, chain=(OLD,)):
    gw = _Gateway(server, monkeypatch, chain)
    agent = gw.agent_for_turn()
    assert agent.model == OLD and agent._fallback_activated  # built on the init-time pick
    result, calls = _turn(agent, server)
    assert result.get("final_response") == "ok" and calls == [OLD]
    return gw, agent


def test_i_removed_init_pick_is_rebuilt_primary_first_then_only_the_new_chain(provider, monkeypatch, resolved):
    gw, first = _session_on_init_pick(provider, monkeypatch)
    gw.chain = [NEW]
    resolved.clear()

    agent = gw.agent_for_turn()
    result, calls = _turn(agent, provider)

    assert result.get("final_response") == "ok" and calls == [NEW]
    assert agent is not first and agent.model == NEW
    assert resolved[0] == (PRIMARY_PROVIDER, PRIMARY)  # the primary is resolved again first
    assert OLD not in {model for _, model in resolved}


def test_i_removed_init_pick_with_an_empty_chain_fails_visibly_without_calling_it(provider, monkeypatch):
    gw, _ = _session_on_init_pick(provider, monkeypatch)
    gw.chain = []
    provider.calls.clear()

    with pytest.raises(Exception) as raised:
        gw.agent_for_turn()

    assert str(raised.value)
    assert provider.calls == []


def test_j_retained_init_pick_keeps_its_cached_agent(provider, monkeypatch):
    gw, first = _session_on_init_pick(provider, monkeypatch)
    gw.chain = [OLD, NEW]

    agent = gw.agent_for_turn()
    result, calls = _turn(agent, provider)

    assert agent is first and gw.released == [] and len(gw.built) == 1
    assert result.get("final_response") == "ok" and calls == [OLD]


def test_k_gateway_refresh_releases_the_stale_agent_and_caches_the_rebuilt_one(provider, monkeypatch):
    gw, first = _session_on_init_pick(provider, monkeypatch)
    gw.chain = [NEW]

    rebuilt = gw.agent_for_turn()
    again = gw.agent_for_turn()  # the next turn reuses the rebuild: no rebuild loop

    assert gw.released == [first]
    assert gw.runner._agent_cache[KEY][0] is rebuilt and again is rebuilt and len(gw.built) == 2
    _, calls = _turn(again, provider)
    assert calls == [NEW]


def test_explicit_model_on_an_init_pick_agent_is_not_rebuilt_by_the_chain_edit(provider, monkeypatch):
    gw, first = _session_on_init_pick(provider, monkeypatch)
    first.switch_model("session-model", "custom", api_key="k", base_url=provider.url, api_mode="chat_completions")
    gw.chain = [NEW]

    agent = gw.agent_for_turn()
    _, calls = _turn(agent, provider)

    assert agent is first and gw.released == []
    assert calls == ["session-model"]
