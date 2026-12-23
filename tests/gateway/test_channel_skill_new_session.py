"""``channel_skill_bindings`` load the bound skill on the first turn of a new session.

Driven through the real Discord ingress (mention gate, auto-thread, text batch) into the real
``GatewayRunner`` with its native admission authority and a real ``SessionStore``; only the
Discord client, the skill files and the model call are faked.

Regression: the native admission creates the route's session (``_reserve_route``), then the turn
looks the route up again, which touches ``updated_at``. The turn's new-session test
(``created_at == updated_at``) was therefore false on every first turn, so the bound skill never
loaded on a new auto-thread or thread session (no "Auto-loaded skill(s)" log line).
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

import gateway.run as gateway_run
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore
from gateway.session_authority import initialize_session_authority
import plugins.platforms.discord.adapter as discord_platform
from plugins.platforms.discord.adapter import DiscordAdapter
from tests.waiting import async_wait_until

BOUND_CHANNEL = 700
EXISTING_THREAD = 800
AUTO_THREAD = 801
SKILL_TEXT = "TRIAGE-SKILL-BODY: label every report by severity."
SELF = SimpleNamespace(id=999, bot=True, display_name="hermes", name="hermes")
GUILD = SimpleNamespace(id=1, name="Server", get_member=lambda _user_id: None)


class FakeTextChannel:
    def __init__(self, channel_id):
        self.id = channel_id
        self.name = f"channel-{channel_id}"
        self.guild = GUILD
        self.topic = None

    def history(self, **_kwargs):
        async def _iter():
            return
            yield
        return _iter()


class FakeThread(FakeTextChannel):
    def __init__(self, channel_id, parent):
        super().__init__(channel_id)
        self.parent = parent
        self.parent_id = parent.id
        self.owner_id = SELF.id


class FakeDMChannel:
    pass


@pytest_asyncio.fixture
async def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
    for var in ("DISCORD_REQUIRE_MENTION", "DISCORD_AUTO_THREAD", "DISCORD_ALLOW_BOTS",
                "DISCORD_FREE_RESPONSE_CHANNELS", "DISCORD_THREAD_REQUIRE_MENTION"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DISCORD_HISTORY_BACKFILL", "false")
    monkeypatch.setattr(discord_platform.discord, "Thread", FakeThread, raising=False)
    monkeypatch.setattr(discord_platform.discord, "DMChannel", FakeDMChannel, raising=False)
    monkeypatch.setattr("agent.skill_commands._load_skill_payload", lambda name, **_kw: (
        {"name": name, "content": SKILL_TEXT}, tmp_path / name, name))
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"})

    runner = GatewayRunner()
    await initialize_session_authority(runner, profile_id="default", instance_id="channel-skill")
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***", extra={
        "require_mention": True, "allow_bots": "mentions",
        "channel_skill_bindings": [{"id": str(BOUND_CHANNEL), "skills": ["triage"]}],
        "channel_prompts": {str(BOUND_CHANNEL): "Answer in haiku."},
    }))
    adapter._client = SimpleNamespace(user=SELF, get_user=lambda _user_id: None, get_channel=lambda _id: None)
    adapter._ready_event.set()
    adapter._text_batch_delay_seconds = 0.01
    adapter.send = AsyncMock()
    runner.adapters[Platform.DISCORD] = adapter
    model_calls: list[dict] = []

    async def fake_run_agent(*_args, **kwargs):
        model_calls.append(kwargs)
        return {"success": True, "final_response": "ok", "session_id": kwargs.get("session_id"), "messages": []}

    runner._run_agent = fake_run_agent
    runner._wire_adapter_handlers(adapter, message_handler=runner._handle_message,
                                  authorization_check=lambda *_a, **_k: True, platform_event_handler=AsyncMock())
    try:
        yield adapter, model_calls
    finally:
        await adapter.cancel_background_tasks()
        runner.session_store.close_all_db_handles()


def _message(channel, *, bot_author=False, msg_id=123):
    author = SimpleNamespace(id=55, bot=bot_author, display_name="sender", name="sender")

    async def create_thread(**_kwargs):
        return FakeThread(AUTO_THREAD, channel)

    return SimpleNamespace(
        id=msg_id, content=f"<@{SELF.id}> please check this", mentions=[SELF], attachments=[],
        reference=None, created_at=datetime.now(UTC), channel=channel, author=author, guild=GUILD,
        type=discord_platform.discord.MessageType.default, create_thread=create_thread, webhook_id=None,
    )


async def _turn(adapter, model_calls, message) -> dict:
    """Dispatch *message* as a live Discord message; the model call of the turn it started."""
    before = len(model_calls)
    await adapter._dispatch_discord_message(message)
    await async_wait_until(lambda: len(model_calls) > before, timeout=30, what="the turn's model call")
    return model_calls[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("bot_author", [False, True], ids=["person", "allowed-bot"])
async def test_top_level_mention_loads_the_bound_skill_in_the_new_auto_thread(rig, bot_author):
    adapter, model_calls = rig

    call = await _turn(adapter, model_calls, _message(FakeTextChannel(BOUND_CHANNEL), bot_author=bot_author))

    assert call["source"].chat_id == str(AUTO_THREAD)
    assert SKILL_TEXT in call["message"]
    assert call["channel_prompt"] == "Answer in haiku."


@pytest.mark.asyncio
async def test_first_message_in_a_thread_under_the_bound_channel_loads_the_skill_once(rig):
    adapter, model_calls = rig
    thread = FakeThread(EXISTING_THREAD, FakeTextChannel(BOUND_CHANNEL))

    first = await _turn(adapter, model_calls, _message(thread, msg_id=123))
    second = await _turn(adapter, model_calls, _message(thread, msg_id=124))

    assert SKILL_TEXT in first["message"] and first["channel_prompt"] == "Answer in haiku."
    # The ongoing session carries the skill in its history: it is not sent again.
    assert SKILL_TEXT not in second["message"]


# --- The first-turn decision itself (``_hmwa_open_session``) on a real ``SessionStore`` ---

SOURCE = SessionSource(platform=Platform.DISCORD, chat_id=str(AUTO_THREAD), chat_type="thread",
                       thread_id=str(AUTO_THREAD), user_id="55")


def _store(tmp_path):
    return SessionStore(tmp_path / "sessions", GatewayConfig())


async def _opens_as_new(store) -> bool:
    """One inbound turn as native ingress runs it: admission looks the route up, then the turn does
    and opens the session. True when the turn treats it as new (bound skills load)."""
    store.get_or_create_session(SOURCE)  # session_authority._reserve_route
    entry = store.get_or_create_session(SOURCE)  # the turn's _hmwa_resolve_session
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.hooks = SimpleNamespace(emit=AsyncMock())
    runner._clear_conversation_scope = lambda *_a, **_k: None
    runner._evict_cached_agent = lambda *_a: None
    _was_auto_reset, is_new = await runner._hmwa_open_session(entry, entry.session_key, SOURCE)
    store.mark_turn_active(entry.session_key)  # the turn's durable marker saves the entry
    return is_new


@pytest.mark.asyncio
async def test_first_turn_after_admission_is_new_and_the_second_is_not(tmp_path):
    store = _store(tmp_path)
    try:
        assert await _opens_as_new(store) is True
        assert await _opens_as_new(store) is False
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_an_admitted_first_turn_stays_new_across_a_restart(tmp_path):
    store = _store(tmp_path)
    store.get_or_create_session(SOURCE)  # admitted, then the gateway restarts before the turn runs
    store.close_all_db_handles()
    restarted = _store(tmp_path)
    try:
        assert await _opens_as_new(restarted) is True
    finally:
        restarted.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_restart_after_the_first_turn_does_not_load_the_skill_again(tmp_path):
    store = _store(tmp_path)
    assert await _opens_as_new(store) is True
    store.close_all_db_handles()
    restarted = _store(tmp_path)
    try:
        assert await _opens_as_new(restarted) is False
    finally:
        restarted.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_session_recovered_from_the_store_is_not_new(tmp_path):
    store = _store(tmp_path)
    assert await _opens_as_new(store) is True
    session_id = store.get_or_create_session(SOURCE).session_id
    store.close_all_db_handles()
    recovered = _store(tmp_path)
    recovered._entries.clear()  # the routing entry is gone: the route is recovered from state.db
    try:
        assert await _opens_as_new(recovered) is False
        assert recovered.get_or_create_session(SOURCE).session_id == session_id
    finally:
        recovered.close_all_db_handles()


@pytest.mark.asyncio
async def test_resumed_session_is_not_new(tmp_path):
    store = _store(tmp_path)
    try:
        assert await _opens_as_new(store) is True
        key = store.get_or_create_session(SOURCE).session_key
        older = store.get_or_create_session(SOURCE).session_id
        store.reset_session(key)
        assert await _opens_as_new(store) is True  # /new: its first turn loads the skill once
        store.switch_session(key, older)  # /resume the first conversation
        assert await _opens_as_new(store) is False
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_auto_reset_first_turn_is_new_once(tmp_path):
    store = _store(tmp_path)
    try:
        assert await _opens_as_new(store) is True
        store.suspend_session(store.get_or_create_session(SOURCE).session_key)
        assert await _opens_as_new(store) is True
        assert await _opens_as_new(store) is False
    finally:
        store.close_all_db_handles()
