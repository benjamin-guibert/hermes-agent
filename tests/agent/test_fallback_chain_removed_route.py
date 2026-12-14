"""A fallback the operator removed from ``fallback_providers`` never serves the next turn.

A cached agent (gateway session, CLI, TUI) that a failing primary moved onto fallback A keeps A
while the primary's restore gates hold it there: a rate-limit cooldown, an entitlement rejection,
a closed quota reset gate. When the operator edits the chain and drops A, the per-turn refresh
(``GatewayRunner._apply_fallback_chain_to_agent``, shared by the gateway, CLI and TUI) must not
leave the next turn on A: it takes the new chain's entry, else the primary, else a visible error.
A fallback that is still in the chain keeps its cooldown behaviour, a turn already running keeps
its route, and an explicit ``/model`` selection is not touched.

Driven through real ``run_conversation`` turns against a loopback provider that records every
request's model: no real provider is called.
"""

import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gateway.run import GatewayRunner
from run_agent import AIAgent

PRIMARY, OLD, NEW, KEPT = "primary-model", "old-fallback", "new-fallback", "kept-fallback"


class _Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        server = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.path.endswith("/chat/completions"):
            self._send(404, "application/json", b"{}")  # metadata probes (e.g. /api/show) are not inference
            return
        model = body.get("model")
        server.calls.append(model)
        hook = server.on_request
        delta = hook(model) if hook else None
        status = server.status.get(model, 200)
        if status != 200:
            data = json.dumps({"error": {"message": f"{model} refused ({status})", "type": "error"}}).encode()
            self._send(status, "application/json", data)
            return
        delta = delta or {"role": "assistant", "content": "ok"}
        finish = "tool_calls" if "tool_calls" in delta else "stop"
        chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                  {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]
        data = b"".join(b"data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "created": 0,
                                                "model": model, **c}).encode() + b"\n\n"
                        for c in chunks) + b"data: [DONE]\n\n"
        self._send(200, "text/event-stream", data)


@contextlib.contextmanager
def serve_loopback_provider():
    server = ThreadingHTTPServer(("localhost", 0), _Provider)
    server.calls, server.status, server.on_request = [], {}, None
    server.url = f"http://{server.server_address[0]}:{server.server_port}/v1"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def provider():
    with serve_loopback_provider() as server:
        yield server


def _entry(server, model):
    return {"provider": "custom", "model": model, "base_url": server.url, "api_key": "k",
            "api_mode": "chat_completions"}


def _agent(server, chain, toolsets=()):
    agent = AIAgent(
        model=PRIMARY, provider="custom", base_url=server.url, api_key="k", api_mode="chat_completions",
        fallback_model=[_entry(server, m) for m in chain], enabled_toolsets=list(toolsets),
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    agent.compression_enabled = False
    return agent


def _turn(agent, server):
    """One user turn, as the gateway runs it; returns (result, models requested by this turn)."""
    server.calls.clear()
    result = agent.run_conversation("check in", conversation_history=[])
    return result, list(server.calls)


def _refresh(agent, server, chain):
    """The operator's config edit, as the next turn's refresh applies it (gateway, CLI and TUI)."""
    GatewayRunner._apply_fallback_chain_to_agent(agent, [_entry(server, m) for m in chain])


def _on_old_fallback(server, chain):
    """The primary rate-limits; the agent ends its first turn on fallback OLD, under cooldown."""
    server.status[PRIMARY] = 429
    agent = _agent(server, chain)
    result, calls = _turn(agent, server)
    assert result.get("final_response") == "ok"
    assert calls[-1] == OLD and agent.model == OLD
    assert agent._fallback_activated and agent._restore_primary_runtime() is False
    return agent


def _visible_error(result):
    return result.get("failed") is True or "error" in str(result.get("final_response") or "").lower()


def test_a_removed_fallback_is_not_called_under_rate_limit_cooldown(provider):
    agent = _on_old_fallback(provider, [OLD, KEPT])
    _refresh(agent, provider, [KEPT])

    result, calls = _turn(agent, provider)

    assert OLD not in calls
    # No gate holds a removed fallback: the primary takes the turn, its failure walks the new chain.
    assert calls[0] == PRIMARY and calls[-1] == KEPT and set(calls) == {PRIMARY, KEPT}
    assert result.get("final_response") == "ok"


def _close_entitlement_gate(agent, monkeypatch):
    agent._rate_limited_until = 0
    agent._entitlement_rejected_models = {("custom", PRIMARY)}


def _close_quota_reset_gate(agent, monkeypatch):
    agent._rate_limited_until = 0
    monkeypatch.setattr("agent.agent_runtime_helpers._primary_reset_gate_blocks",
                        lambda *_a, **_k: (True, None, False))


@pytest.mark.parametrize("close_gate", [_close_entitlement_gate, _close_quota_reset_gate],
                         ids=["entitlement-rejected", "quota-reset-gate"])
def test_b_removed_fallback_is_not_called_while_another_gate_holds_the_primary(provider, monkeypatch, close_gate):
    agent = _on_old_fallback(provider, [OLD])
    close_gate(agent, monkeypatch)
    assert agent._restore_primary_runtime() is False  # the gate alone keeps OLD before the edit
    _refresh(agent, provider, [NEW])

    result, calls = _turn(agent, provider)

    assert OLD not in calls
    assert calls[-1] == NEW and set(calls) <= {PRIMARY, NEW}
    assert result.get("final_response") == "ok"


def test_c_empty_chain_never_calls_the_removed_fallback_and_errors_visibly(provider):
    agent = _on_old_fallback(provider, [OLD])
    _refresh(agent, provider, [])

    result, calls = _turn(agent, provider)

    assert OLD not in calls
    assert calls and set(calls) == {PRIMARY}  # the only configured route
    assert result.get("final_response") != "ok"
    assert _visible_error(result)


def test_d_a_different_new_fallback_replaces_the_removed_one(provider):
    agent = _on_old_fallback(provider, [OLD])
    _refresh(agent, provider, [NEW])

    result, calls = _turn(agent, provider)

    assert calls[-1] == NEW and set(calls) == {PRIMARY, NEW}
    assert result.get("final_response") == "ok"
    # The primary's fresh cooldown now holds the new fallback, which the chain lists.
    result, calls = _turn(agent, provider)
    assert calls == [NEW]


def test_e_retained_fallback_keeps_its_cooldown_behaviour(provider):
    agent = _on_old_fallback(provider, [OLD])
    _refresh(agent, provider, [OLD, NEW])

    result, calls = _turn(agent, provider)

    assert calls == [OLD]  # cooldown still holds the primary; the retained fallback keeps serving
    assert result.get("final_response") == "ok"
    assert agent._fallback_activated is True


def test_f_explicit_model_selection_is_untouched_by_the_chain_refresh(provider):
    agent = _on_old_fallback(provider, [OLD])
    agent.switch_model("session-model", "custom", api_key="k", base_url=provider.url, api_mode="chat_completions")
    _refresh(agent, provider, [NEW])

    result, calls = _turn(agent, provider)

    assert calls == ["session-model"]
    assert result.get("final_response") == "ok"
    assert (agent.model, agent._primary_runtime["model"]) == ("session-model", "session-model")


def test_g_primary_then_sole_fallback_then_visible_error_on_a_fresh_chain(provider):
    """Primary fails -> the sole configured fallback; both fail -> a visible error, no third route."""
    provider.status[PRIMARY] = 429
    agent = _agent(provider, [NEW])
    result, calls = _turn(agent, provider)
    assert result.get("final_response") == "ok"
    assert calls[-1] == NEW and set(calls) <= {PRIMARY, NEW}

    agent._rate_limited_until = 0
    provider.status[NEW] = 500
    result, calls = _turn(agent, provider)
    assert set(calls) <= {PRIMARY, NEW}
    assert _visible_error(result)


@pytest.mark.parametrize("cooldown", ["active", "expired"])
def test_g_both_configured_routes_fail_after_the_edit_without_a_third_route(provider, cooldown):
    agent = _on_old_fallback(provider, [OLD])
    if cooldown == "expired":
        agent._rate_limited_until = 0
    _refresh(agent, provider, [NEW])
    provider.status[NEW] = 500

    result, calls = _turn(agent, provider)

    assert calls and OLD not in calls
    assert set(calls) <= {PRIMARY, NEW}
    assert _visible_error(result)


def test_h_a_running_turn_keeps_its_route_and_the_next_turn_takes_the_edit(provider):
    provider.status[PRIMARY] = 429
    agent = _agent(provider, [OLD], toolsets=["todo"])
    result, calls = _turn(agent, provider)
    assert calls[-1] == OLD
    seen = []

    def edit_mid_turn(model):
        seen.append(model)
        if len(seen) == 1:
            # The operator edits the chain while this turn waits on OLD: the refresh lands mid-turn.
            _refresh(agent, provider, [NEW])
            return {"role": "assistant", "tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "todo_list", "arguments": "{}"}}]}
        return None

    provider.on_request = edit_mid_turn
    result, calls = _turn(agent, provider)
    provider.on_request = None
    assert calls == [OLD, OLD]  # both requests of the running turn stay on its route
    assert result.get("final_response") == "ok"

    result, calls = _turn(agent, provider)  # the next turn takes the edit
    assert OLD not in calls and calls[-1] == NEW
