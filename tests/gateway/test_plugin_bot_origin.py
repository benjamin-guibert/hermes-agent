"""Keyed injections use the stored sender and current transport policy."""

import asyncio
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.bot_loop_guard import BotLoopGuard, BotLoopGuardSettings
from gateway.config import GatewayConfig, Platform, load_gateway_config
from gateway.run import GatewayRunner
from gateway.session import SessionEntry, SessionSource, SessionStore


@pytest.fixture
def thread(monkeypatch):
    monkeypatch.setenv("DISCORD_ALLOW_BOTS", "mentions")
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "1")
    for key in ("DISCORD_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS"):
        monkeypatch.delenv(key, raising=False)

    source = SessionSource(platform=Platform.DISCORD, chat_id="2", chat_type="thread",
                           thread_id="2", user_id="3", is_bot=True)
    now = datetime.now()
    entry = SessionEntry(session_key="agent:main:discord:thread:2:2", session_id="session",
                         created_at=now, updated_at=now, origin=source, platform=source.platform)
    stored = SessionEntry.from_dict(entry.to_dict())
    client = SimpleNamespace(get_user=Mock(return_value=SimpleNamespace(bot=True)), fetch_user=AsyncMock())
    adapter = SimpleNamespace(_client=client, handle_message=AsyncMock())
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner.pairing_store = SimpleNamespace(is_approved=lambda *args: False)
    runner.adapters = {Platform.DISCORD: adapter}
    runner._profile_adapters = {}
    runner.session_store = SimpleNamespace(lookup_by_session_key=lambda key: stored)
    runner._async_session_store = SimpleNamespace(
        _store=runner.session_store, lookup_by_session_key=AsyncMock(return_value=stored))
    runner._running = True
    runner._draining = False
    runner._background_tasks = set()
    return runner, adapter, stored, source


@pytest.mark.asyncio
async def test_keyed_injection_reaches_thread_started_by_admitted_bot(thread, caplog):
    runner, adapter, stored, live = thread
    assert runner._is_user_authorized_for_source(live)
    runner._gateway_loop = asyncio.get_running_loop()
    assert runner._schedule_plugin_message_injection(
        session_key=stored.session_key, content="resume", plugin_id="example")
    task, = runner._background_tasks
    routed = await task
    await asyncio.sleep(0)
    assert routed, caplog.text
    adapter.handle_message.assert_awaited_once()


def _legacy(entry):
    data = entry.to_dict()
    data["origin"].pop("is_bot", None)
    entry.origin = SessionEntry.from_dict(data).origin


async def _dispatch(runner, entry):
    return await runner._dispatch_plugin_message_injection(
        session_key=entry.session_key, content="resume", plugin_id="example")


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [True, False])
async def test_old_origin_resolves_once_and_rechecks_policy(thread, monkeypatch, cached):
    runner, adapter, stored, _ = thread
    _legacy(stored)
    client = adapter._client
    if not cached:
        client.get_user.return_value = None
        client.fetch_user.return_value = SimpleNamespace(bot=True)
    assert await _dispatch(runner, stored)
    assert await _dispatch(runner, stored)
    assert stored.origin.is_bot is None
    client.get_user.assert_called_once_with(3)
    if cached:
        client.fetch_user.assert_not_awaited()
    else:
        client.fetch_user.assert_awaited_once_with(3)
    monkeypatch.setenv("DISCORD_ALLOW_BOTS", "none")
    assert not await _dispatch(runner, stored)
    assert adapter.handle_message.await_count == 2


@pytest.mark.asyncio
async def test_lookup_failure_keeps_allowlisted_legacy_human_authorized(thread, caplog):
    runner, adapter, stored, _ = thread
    stored.origin.user_id = "1"
    stored.origin.is_bot = False
    _legacy(stored)
    adapter._client.get_user.return_value = None
    adapter._client.fetch_user.side_effect = ConnectionError
    assert await _dispatch(runner, stored)
    assert "ConnectionError" in caplog.text
    adapter.handle_message.assert_awaited_once()
    assert adapter.handle_message.await_args.args[0].source.is_bot is False
    assert stored.origin.is_bot is None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [TimeoutError, ConnectionError])
async def test_lookup_failure_warns_and_can_retry(thread, caplog, failure):
    runner, adapter, stored, _ = thread
    _legacy(stored)
    adapter._client.get_user.return_value = None
    adapter._client.fetch_user.side_effect = [failure(), SimpleNamespace(bot=True)]
    assert not await _dispatch(runner, stored)
    adapter.handle_message.assert_not_awaited()
    assert failure.__name__ in caplog.text
    assert "Plugin message injection denied by current gateway authorization" in caplog.text
    assert await _dispatch(runner, stored)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "none", "invalid"])
async def test_current_bot_policy_cannot_be_bypassed_by_a_user_grant(thread, monkeypatch, mode):
    runner, adapter, stored, _ = thread
    monkeypatch.setenv("DISCORD_ALLOW_BOTS", mode)
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "3")
    assert not await _dispatch(runner, stored)
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("role_only", [False, True])
async def test_known_human_needs_current_core_authorization(thread, role_only):
    runner, adapter, stored, _ = thread
    stored.origin.is_bot = False
    stored.origin.role_authorized = role_only
    assert not await _dispatch(runner, stored)
    adapter._client.get_user.assert_not_called()
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_cooldown_still_blocks_live_bot_but_not_injection(thread):
    runner, adapter, stored, live = thread
    runner._bot_loop_guard = BotLoopGuard(settings=lambda: BotLoopGuardSettings(max_events=1))
    assert runner._admit_bot_message(live)
    assert not runner._admit_bot_message(live)
    assert not runner._is_user_authorized_for_source(live)
    assert await _dispatch(runner, stored)
    assert not runner._is_user_authorized_for_source(live)
    adapter.handle_message.assert_awaited_once()
    event = adapter.handle_message.await_args.args[0]
    adapter._pending_messages = {}
    runner._effective_busy_input_mode = lambda source: "queue"
    assert await runner._handle_active_session_busy_message(event, stored.session_key)
    assert adapter._pending_messages[stored.session_key] is event


@pytest.mark.asyncio
async def test_off_switch_keeps_legacy_store_and_authentication(thread, tmp_path, monkeypatch):
    runner, adapter, stored, live = thread
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("gateway:\n  plugin_injection_bot_origin: false\n")
    runner.config = load_gateway_config()
    assert not await _dispatch(runner, stored)
    _legacy(stored)
    assert not await _dispatch(runner, stored)
    adapter._client.get_user.assert_not_called()
    store = SessionStore(sessions_dir=tmp_path / "sessions", config=runner.config)
    try:
        assert "is_bot" not in store.get_or_create_session(live).to_dict()["origin"]
    finally:
        store.close_all_db_handles()


@pytest.mark.parametrize("bot", [True, False])
def test_session_store_retains_discord_sender_without_trusting_plugin_input(thread, tmp_path, bot):
    _, _, _, live = thread
    live.is_bot = bot
    store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    try:
        entry = store.get_or_create_session(live)
        assert store.persistence.sessions.get(entry.session_id).origin["is_bot"] is bot
    finally:
        store.close_all_db_handles()
    reloaded = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    try:
        origin = reloaded.lookup_by_session_key(entry.session_key).origin
        assert origin.is_bot is bot
        assert not SessionSource.from_dict(dict(origin.to_dict(), is_bot=True)).is_bot
    finally:
        reloaded.close_all_db_handles()


@pytest.mark.asyncio
async def test_unadmitted_bot_keeps_denial_and_routing_logs(thread, monkeypatch, caplog):
    runner, _, stored, _ = thread
    monkeypatch.setenv("DISCORD_ALLOW_BOTS", "none")
    runner._gateway_loop = asyncio.get_running_loop()
    assert runner._schedule_plugin_message_injection(
        session_key=stored.session_key, content="resume", plugin_id="example")
    task, = runner._background_tasks
    assert not await task
    await asyncio.sleep(0)
    assert "Plugin message injection denied by current gateway authorization" in caplog.text
    assert "Plugin message injection was not routed" in caplog.text


@pytest.mark.asyncio
async def test_legacy_human_is_remembered_but_gets_no_bot_grant(thread):
    runner, adapter, stored, _ = thread
    _legacy(stored)
    adapter._client.get_user.return_value = None
    adapter._client.fetch_user.return_value = SimpleNamespace(bot=False)
    assert not await _dispatch(runner, stored)
    assert not await _dispatch(runner, stored)
    adapter._client.fetch_user.assert_awaited_once_with(3)


@pytest.mark.asyncio
async def test_concurrent_injections_share_one_bounded_lookup(thread, caplog):
    runner, adapter, stored, _ = thread
    _legacy(stored)
    adapter._client.get_user.return_value = None

    async def stalled(user_id):
        await asyncio.Event().wait()

    adapter._client.fetch_user.side_effect = stalled
    async with asyncio.timeout(7):
        assert await asyncio.gather(_dispatch(runner, stored), _dispatch(runner, stored)) == [False, False]
    adapter._client.fetch_user.assert_awaited_once_with(3)
    assert "TimeoutError" in caplog.text


@pytest.mark.asyncio
async def test_discord_adapter_cannot_inject_as_itself(thread):
    runner, adapter, stored, _ = thread
    adapter._client.user = SimpleNamespace(id=3)
    assert not await _dispatch(runner, stored)
    adapter.handle_message.assert_not_awaited()
