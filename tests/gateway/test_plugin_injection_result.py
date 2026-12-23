"""Plugin callbacks observe the routing verdict, including off-loop calls."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway import plugin_keyless_inject, session_authorities
from gateway.config import GatewayConfig, Platform
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tests.gateway.test_plugin_message_injection import _RoutingAdapter, _entry, _runner


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("plugins:\n  entries:\n    example:\n      allow_gateway_injection: true\n")
    manager = PluginManager(scope_key=str(tmp_path))
    context = PluginContext(PluginManifest(name="example", key="example", source="user"), manager)
    adapter = _RoutingAdapter()
    adapter.handle_message = AsyncMock()
    runner = _runner(_entry(), adapter)
    runner.config = GatewayConfig()
    manager.set_gateway_message_injector(runner, runner._schedule_plugin_message_injection)
    return context, runner


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["dispatch", "denied", "unroutable", "failed", "cancelled", "stopped"])
async def test_keyed_result_once_after_dispatch_or_refusal(host, outcome):
    ctx, runner = host
    runner._gateway_loop = asyncio.get_running_loop()
    if outcome == "denied":
        runner._is_user_authorized.return_value = False
    if outcome == "unroutable":
        runner._async_session_store.lookup_by_session_key.return_value = None
    if outcome == "failed":
        runner.adapters[Platform.TELEGRAM].handle_message.side_effect = RuntimeError
    if outcome == "stopped":
        runner._running = False
    results = []
    accepted = ctx.inject_message("resume", session_key=_entry().session_key, on_result=results.append)
    assert accepted is (outcome != "stopped")
    if accepted:
        assert results == []
        task, = runner._background_tasks
        if outcome == "cancelled":
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    await asyncio.sleep(0)
    assert results == [outcome == "dispatch"]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["origin", "keyless", "invalid", "stopped"])
async def test_worker_call_reports_once_on_gateway_loop(host, route, monkeypatch, caplog):
    ctx, runner = host
    runner._gateway_loop = asyncio.get_running_loop()
    kwargs = {}
    if route == "keyless":
        authority = SimpleNamespace(admit_automation=AsyncMock())
        live = SimpleNamespace(route=_entry().session_key, source=_entry().origin)
        monkeypatch.setattr(plugin_keyless_inject, "resolve", lambda *a, **kw: (authority, live))
        monkeypatch.setattr(session_authorities, "active_authority", lambda runner: authority)
        caplog.set_level("INFO", logger="gateway.run")
    else:
        kwargs["origin"] = _entry().origin.to_dict()
    if route == "invalid":
        kwargs["session_key"] = _entry().session_key
    if route == "stopped":
        runner._running = False
    done = asyncio.Event()
    calls = []

    def result(ok):
        calls.append((ok, asyncio.get_running_loop()))
        done.set()
        raise RuntimeError("callback error")

    expected = route in {"origin", "keyless"}
    assert await asyncio.to_thread(ctx.inject_message, "resume", **kwargs, on_result=result) is expected
    await asyncio.wait_for(done.wait(), 5)
    await asyncio.sleep(0)
    assert calls == [(expected, runner._gateway_loop)]
    assert "callback error" in caplog.text
    if route == "keyless":
        authority.admit_automation.assert_awaited_once()
        assert "Plugin message injection admitted" in caplog.text


def test_no_gateway_still_reports_refusal(host):
    ctx, runner = host
    ctx._manager.clear_gateway_message_injector(runner)
    calls = []
    assert not ctx.inject_message("resume", on_result=calls.append)
    assert calls == [False]


@pytest.mark.asyncio
async def test_gateway_stops_before_dispatch(host):
    ctx, runner = host
    runner._gateway_loop = asyncio.get_running_loop()
    calls = []
    assert ctx.inject_message("resume", session_key=_entry().session_key, on_result=calls.append)
    task, = runner._background_tasks
    runner._running = False
    await task
    await asyncio.sleep(0)
    assert calls == [False]
    runner.adapters[Platform.TELEGRAM].handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_scheduler_reports_direct_refusal(host):
    _, runner = host
    runner._gateway_loop = asyncio.get_running_loop()
    calls = []
    assert not runner._schedule_plugin_message_injection(
        origin={}, content="resume", plugin_id="example", on_result=calls.append)
    assert calls == [False]
