"""Every message after /stop gets an answer, and a later /stop reaches the turn that runs it.

Incident (steer mode): a text steered into turn A, then /stop. A's agent unwound slowly; when it
returned, its task ran the leftover steer as a follow-up under A's stopped generation: never
promoted (a later /stop answered "No active task to stop."), its answer discarded as stale. A
message sent after the /stop waited in the session FIFO behind that chain, and the later /stop
cancelled it. Real GatewayRunner, DiscordAdapter, SessionAuthority FIFO and turn runner; only the
AIAgent is a stand-in, and a gate per message stands in for a slow unwind (it ignores interrupts).
"""
import asyncio
import importlib
import logging
import sys
import threading
import types

import pytest

from tests.waiting import async_wait_until

STOPPED = "⚡ Stopped. You can continue this session."
NOTHING_TO_STOP = "No active task to stop."


class _Agent:
    """Answers at once, unless the message names a gate: then it runs until the test opens it."""
    gates: dict = {}
    calls: list = []
    runs: list = []
    instances: list = []

    def __init__(self, **kwargs):
        self.tools = []
        self.model = kwargs.get("model")
        self.interrupted = False
        self.steers = []
        type(self).instances.append(self)

    def interrupt(self, message=None):
        self.interrupted = True

    def clear_interrupt(self):
        self.interrupted = False

    def steer(self, text):
        self.steers.append(text)
        return True

    def run_conversation(self, message, conversation_history=None, task_id=None, **_kwargs):
        type(self).calls.append(message)
        type(self).runs.append((self, message))
        gate = next((gate for word, gate in type(self).gates.items() if word in message), None)
        if gate is None:
            return {"final_response": f"answer to {message.split()[-1]}", "messages": [], "api_calls": 1}
        gate.wait(30)
        steers, self.steers = self.steers, []
        return {"final_response": f"late answer to {message.split()[-1]}", "messages": [], "api_calls": 1,
                "interrupted": self.interrupted, "pending_steer": "\n".join(steers) or None}

    @classmethod
    def running(cls, word):
        return next((agent for agent, call in reversed(cls.runs) if word in call), None)


async def _owner(monkeypatch, tmp_path, *, busy_mode="steer", rescue=None):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from plugins.platforms.discord.adapter import DiscordAdapter

    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    gateway_run = importlib.import_module("gateway.run")
    if rescue is not None:
        (tmp_path / "config.yaml").write_text(f"display:\n  stop_followup_rescue: {str(rescue).lower()}\n")
        monkeypatch.setattr(gateway_run, "_gateway_config_home", lambda: tmp_path)
    _Agent.gates, _Agent.calls, _Agent.runs, _Agent.instances = {}, [], [], []
    fake = types.ModuleType("run_agent")
    fake.AIAgent = _Agent
    monkeypatch.setitem(sys.modules, "run_agent", fake)
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"})
    runner = GatewayRunner(GatewayConfig())
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fixture-token", typing_indicator=False))
    sent = []

    async def send(chat_id, content, reply_to=None, metadata=None):
        sent.append(content)
        return SendResult(success=True, message_id=f"s{len(sent)}")
    monkeypatch.setattr(adapter, "send", send)
    adapter.gateway_runner = runner
    runner.adapters = {Platform.DISCORD: adapter}
    await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    runner._wire_adapter_handlers(adapter)
    runner._gateway_loop = asyncio.get_running_loop()
    runner._running = True
    runner._busy_input_mode = runner._busy_text_mode = busy_mode
    return runner, adapter, sent


class _Chat:
    def __init__(self, runner, adapter, sent):
        self.runner, self.adapter, self.sent = runner, adapter, sent
        self.source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
        self.key = runner.session_store._generate_session_key(self.source)

    async def say(self, text, message_id):
        from gateway.platforms.event import MessageEvent
        await self.adapter.handle_message(MessageEvent(text=text, source=self.source, message_id=message_id))

    async def stop(self, message_id):
        replies = len(self.sent)
        await self.say("/stop", message_id)
        await async_wait_until(lambda: len(self.sent) > replies and self.sent[-1] in (STOPPED, NOTHING_TO_STOP),
                               what=f"the reply to {message_id}")
        return self.sent[-1]

    async def start_slow_turn(self, word, text, message_id):
        _Agent.gates[word] = threading.Event()
        await self.say(text, message_id)
        await async_wait_until(lambda: isinstance(self.runner._session_state(self.key).turn.agent, _Agent),
                               what=f"{message_id}'s agent promoted")

    def answers(self, message_id):
        return [line for line in self.sent if line in (f"answer to {message_id}", f"late answer to {message_id}")]

    def queued(self, message_id):
        from gateway.session_contract import SessionRef
        authority = self.runner.session_authority
        return any(row["status"] == "queued" and row["payload"].get("native_text_v1", {}).get("event", {}).get("message_id") == message_id
                   for sid in list(authority.sessions)
                   for row in authority._pending_rows(SessionRef(authority.profile_id, sid)))

    def close(self):
        for gate in _Agent.gates.values():
            gate.set()
        self.runner._running = False
        self.runner.session_store.close_all_db_handles()


async def _steer_stop_three_times_then_ask(chat):
    """The incident sequence: a steer text lands in A, then /stop x3 while A's agent keeps running, then B."""
    await chat.start_slow_turn("slowA", "slowA question A", "A")
    _Agent.gates["slowS"] = threading.Event()
    await chat.say("steer slowS S", "S")
    await async_wait_until(lambda: _Agent.instances[0].steers, what="the steer to land in A")
    assert any(line.startswith("⏩") for line in chat.sent)
    assert await chat.stop("stop1") == STOPPED
    await chat.stop("stop2")
    await chat.stop("stop3")
    await chat.say("plain question B", "B")
    await async_wait_until(lambda: chat.queued("B") or chat.answers("B"), what="B to be admitted")


@pytest.mark.asyncio
async def test_after_a_steered_stop_the_next_message_is_answered_and_a_later_stop_reaches_the_running_turn(monkeypatch, tmp_path):
    chat = _Chat(*await _owner(monkeypatch, tmp_path))
    try:
        await _steer_stop_three_times_then_ask(chat)
        _Agent.gates["slowA"].set()  # A's agent returns at last, with the steer it never consumed
        await async_wait_until(lambda: _Agent.running("slowS"), what="the leftover steer's turn to run")

        assert await chat.stop("stop4") == STOPPED  # was "No active task to stop."
        assert _Agent.running("slowS").interrupted
        _Agent.gates["slowS"].set()
        await async_wait_until(lambda: chat.answers("B"), what="B's answer")
        assert chat.answers("B") == ["answer to B"]
        assert not chat.answers("A")  # the stopped turn's own answer stays dropped
    finally:
        chat.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1, 3])
async def test_every_message_sent_while_a_stopped_turn_unwinds_is_answered_once(monkeypatch, tmp_path, count):
    chat = _Chat(*await _owner(monkeypatch, tmp_path))
    try:
        await chat.start_slow_turn("slowA", "slowA question A", "A")
        assert await chat.stop("stop1") == STOPPED
        for index in range(count):
            await chat.say(f"plain question B{index}", f"B{index}")
        # A's agent never returns in this test: the FIFO must not wait for it.
        await async_wait_until(lambda: all(chat.answers(f"B{index}") for index in range(count)), timeout=20,
                               what="an answer to every message sent after /stop")
        for index in range(count):
            assert chat.answers(f"B{index}") == [f"answer to B{index}"]
            assert sum(call.endswith(f" B{index}") for call in _Agent.calls) == 1
        assert not chat.answers("A")
    finally:
        chat.close()


@pytest.mark.asyncio
async def test_a_message_after_stop_runs_as_its_own_turn_that_a_later_stop_reaches(monkeypatch, tmp_path):
    chat = _Chat(*await _owner(monkeypatch, tmp_path))
    try:
        await chat.start_slow_turn("slowA", "slowA question A", "A")
        assert await chat.stop("stop1") == STOPPED
        _Agent.gates["slowB"] = threading.Event()
        await chat.say("slowB question B", "B")
        await async_wait_until(lambda: _Agent.running("slowB"), timeout=20, what="B's own turn while A unwinds")
        await async_wait_until(lambda: chat.runner._session_state(chat.key).turn.agent is _Agent.running("slowB"),
                               what="B's agent promoted")

        assert await chat.stop("stop2") == STOPPED
        assert _Agent.running("slowB").interrupted
    finally:
        chat.close()


@pytest.mark.asyncio
async def test_a_stopped_turn_never_takes_a_message_queued_for_the_turn_after_it(monkeypatch, tmp_path):
    chat = _Chat(*await _owner(monkeypatch, tmp_path, busy_mode="queue"))
    try:
        await chat.start_slow_turn("slowA", "slowA question A", "A")
        assert await chat.stop("stop1") == STOPPED
        _Agent.gates["slowB"] = threading.Event()
        await chat.say("slowB question B", "B")
        await async_wait_until(lambda: _Agent.running("slowB"), timeout=20, what="B's own turn while A unwinds")
        await chat.say("plain question C", "C")
        await async_wait_until(lambda: chat.queued("C") or chat.adapter._pending_messages.get(chat.key),
                               what="C queued behind B")

        _Agent.gates["slowA"].set()  # A's task drains the pending slot when its agent returns
        _Agent.gates["slowB"].set()
        await async_wait_until(lambda: chat.answers("C"), what="C's answer")
        assert chat.answers("C") == ["answer to C"]
        assert sum(call.endswith(" C") for call in _Agent.calls) == 1
        assert chat.answers("B") == ["late answer to B"]
        assert not chat.answers("A")
    finally:
        chat.close()


@pytest.mark.asyncio
async def test_a_stop_with_nothing_sent_after_it_drops_the_stopped_answer_and_starts_no_turn(monkeypatch, tmp_path, caplog):
    chat = _Chat(*await _owner(monkeypatch, tmp_path))
    try:
        await chat.start_slow_turn("slowA", "slowA question A", "A")
        assert await chat.stop("stop1") == STOPPED
        with caplog.at_level(logging.INFO, logger="gateway.run"):
            _Agent.gates["slowA"].set()
            await async_wait_until(lambda: "Discarding stale agent result" in caplog.text, what="A's result discarded")
        assert not chat.answers("A")
        assert len(_Agent.calls) == 1
    finally:
        chat.close()


@pytest.mark.asyncio
async def test_a_follow_up_a_stopped_turn_leaves_is_rerun_once_with_one_warning(monkeypatch, tmp_path, caplog):
    chat = _Chat(*await _owner(monkeypatch, tmp_path))
    try:
        await chat.start_slow_turn("slowA", "slowA question A", "A")
        await chat.say("steer plain S", "S")
        await async_wait_until(lambda: _Agent.instances[0].steers, what="the steer to land in A")
        assert await chat.stop("stop1") == STOPPED
        with caplog.at_level(logging.WARNING, logger="gateway.run"):
            _Agent.gates["slowA"].set()
            await async_wait_until(lambda: chat.answers("S"), what="the leftover steer's answer")
        handoffs = [r for r in caplog.records if r.levelno == logging.WARNING and "Handing follow-up" in r.getMessage()]
        assert len(handoffs) == 1 and chat.key in handoffs[0].getMessage()
        assert chat.answers("S") == ["answer to S"]
        assert sum(call.endswith(" S") for call in _Agent.calls) == 1
        assert not chat.answers("A")
    finally:
        chat.close()


@pytest.mark.asyncio
async def test_rescue_is_on_by_default_and_off_restores_the_stale_follow_up(monkeypatch, tmp_path):
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["display"]["stop_followup_rescue"] is True
    chat = _Chat(*await _owner(monkeypatch, tmp_path, rescue=False))
    try:
        await _steer_stop_three_times_then_ask(chat)
        _Agent.gates["slowA"].set()
        await async_wait_until(lambda: _Agent.running("slowS"), what="the leftover steer's turn to run")

        assert await chat.stop("stop4") == NOTHING_TO_STOP
        _Agent.gates["slowS"].set()
        await async_wait_until(lambda: not chat.runner.session_authority.stop_signals and len(_Agent.calls) == 2
                               and not chat.queued("B"), what="the stale chain to end")
        assert not chat.answers("B") and not chat.answers("S")
    finally:
        chat.close()
