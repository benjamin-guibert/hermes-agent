"""A finished reply reaches its chat after a platform reconcile retired the adapter that received it.

A reconcile (``gateway/run_platform_reconcile.py``) retires an adapter after ``agent.restart_drain_timeout``
(0 s by default) and tears it down; the teardown cancels the adapter task that waits for the reply
(``admit_message``), while the turn itself runs on in the session authority. When it ended, the drain
handed the reply to a waiter nobody awaited any more (``_resolve_settled_waiter``): no send, no log,
no delivery-ledger row. ``gateway/reply_handover.py`` now sends it through the adapter that serves
the chat now, or logs ``Final reply not delivered``.
"""

import asyncio
import logging
import weakref

import pytest

from gateway import reply_handover
from gateway.config import Platform
from gateway.final_delivery_claims import final_delivery_units
from gateway.platforms.base import MessageEvent
from gateway.session_runtime_workers import mutation_tasks
from hermes_constants import get_hermes_home
from tests.gateway.test_discord_reconnect_hold import all_turns, make_harness as make_harness  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import
from tests.gateway.final_delivery_test_helpers import (
    REPLY, SlowAckAdapter, authority_gateway, boot_sweep_of_the_next_process, held_after_a_while, ledger_rows, settle)
from tests.waiting import async_wait_until


class _Chat:
    """One chat on a real session authority: the adapter that received the message (``old``), its
    processing task, and the turn the test ends with ``finish``."""

    def __init__(self, runner, old, authority, source, processing, started, finish):
        self.runner, self.old, self.authority, self.source = runner, old, authority, source
        self.processing, self.started, self.finish = processing, started, finish

    def replace_adapter(self, profile=None):
        """The reconcile's second half: a new adapter for the same platform and profile goes live."""
        new = SlowAckAdapter()
        new.ack.set()
        new.gateway_runner = self.runner
        adapters = self.runner.adapters if profile is None else self.runner._profile_adapters[profile]
        adapters[Platform.TELEGRAM] = new
        return new

    async def end_turn(self, reply=REPLY):
        self.reply = reply
        self.finish.set()
        await settle(self.old, self.authority)


async def _chat_with_running_turn(tmp_path, monkeypatch, profile=None) -> _Chat:
    started, finish = asyncio.Event(), asyncio.Event()
    chat = None

    async def run_turn(_event):
        started.set()
        await finish.wait()
        return chat.reply

    runner, old, authority, source = await authority_gateway(tmp_path, monkeypatch, run_turn)
    del runner._adapter_for_source  # the runner's own resolver: the live adapter of the source
    old.ack.set()
    source.profile = profile
    source._transport_adapter_ref = weakref.ref(old)  # as ``build_source`` stamps the receiving adapter
    processing = asyncio.create_task(
        old._process_message_background(MessageEvent(text="hi", source=source, message_id="in-1"), "s"))
    old._background_tasks.add(processing)
    processing.add_done_callback(old._background_tasks.discard)
    chat = _Chat(runner, old, authority, source, processing, started, finish)
    chat.reply = REPLY
    await asyncio.wait_for(started.wait(), 10)
    return chat


def _not_delivered_lines(caplog):
    return [r for r in caplog.records if r.levelno == logging.ERROR and "Final reply not delivered" in r.getMessage()]


# --- Step 1: the incident ---------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_reply_that_ends_after_a_reconcile_restart_is_sent_or_logged(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    chat = await _chat_with_running_turn(tmp_path, monkeypatch)

    await chat.runner._retire_primary_platform(Platform.TELEGRAM)  # budget 0: the adapter goes down
    assert chat.processing.done(), "the reconcile left the adapter task running"
    new = chat.replace_adapter()
    await chat.end_turn()

    assert new.sent == [REPLY] or _not_delivered_lines(caplog), "the finished reply was dropped with no log"


def _handed_over_lines(caplog):
    return [r for r in caplog.records if r.levelno == logging.WARNING
            and "handed to the replacement adapter" in r.getMessage()]


async def _turn_settled(chat):
    """The turn ended and the drain resolved its waiter; a hand-over may still be waiting."""
    chat.finish.set()
    await async_wait_until(lambda: chat.authority.sessions["s"].task is None
                           or chat.authority.sessions["s"].task.done(), timeout=10, what="the drain settled")


async def _hand_over_still_waiting(authority, secs) -> bool:
    """True when the hand-over task is still waiting after *secs* (an absence proof: no early end). The
    authority tracks other settle work too (queued media): only the hand-over counts."""
    handing = [t for t in mutation_tasks(authority) if t.get_coro().__name__ == "_deliver_then_close"]
    if not handing:
        return False
    _done, waiting = await asyncio.wait(handing, timeout=secs)
    return bool(waiting)


# --- R1: one send through the replacement, one WARNING ---------------------------------------

@pytest.mark.asyncio
async def test_r1_reply_goes_once_through_the_replacement_with_one_warning(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    chat = await _chat_with_running_turn(tmp_path, monkeypatch)

    await chat.runner._retire_primary_platform(Platform.TELEGRAM)
    new = chat.replace_adapter()
    await chat.end_turn()

    assert new.sent == [REPLY] and chat.old.sent == []
    [line] = _handed_over_lines(caplog)
    assert line.getMessage() == (
        f"Final reply handed to the replacement adapter: platform=telegram chat=c session=s chars={len(REPLY)}")
    assert not _not_delivered_lines(caplog)
    assert ledger_rows() == [("delivered", REPLY)]


@pytest.mark.asyncio
async def test_r1_secondary_profile_retire_hands_the_reply_to_its_replacement(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    chat = await _chat_with_running_turn(tmp_path, monkeypatch, profile="sec")
    chat.runner._profile_adapters = {"sec": {Platform.TELEGRAM: chat.old}}
    chat.runner.adapters = {}

    await chat.runner._retire_secondary_platform("sec", tmp_path / "sec", Platform.TELEGRAM, {}, {})
    assert chat.processing.done(), "the reconcile left the adapter task running"
    new = chat.replace_adapter(profile="sec")
    await chat.end_turn()

    assert new.sent == [REPLY] and chat.old.sent == []
    assert len(_handed_over_lines(caplog)) == 1


# --- R2: wait for a live adapter, bounded; then log and keep it owed --------------------------

@pytest.mark.asyncio
async def test_r2_reply_waits_for_a_replacement_that_connects_later(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    chat = await _chat_with_running_turn(tmp_path, monkeypatch)

    await chat.runner._retire_primary_platform(Platform.TELEGRAM)
    await _turn_settled(chat)
    assert await _hand_over_still_waiting(chat.authority, 2.0), "the hand-over gave up with no adapter"
    new = chat.replace_adapter()
    await settle(chat.old, chat.authority)

    assert new.sent == [REPLY]
    assert len(_handed_over_lines(caplog)) == 1 and not _not_delivered_lines(caplog)


@pytest.mark.asyncio
async def test_r2_no_adapter_within_the_bound_logs_once_and_keeps_the_reply_owed(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(reply_handover, "HANDOVER_WAIT_SECS", 2.0)
    chat = await _chat_with_running_turn(tmp_path, monkeypatch)

    await chat.runner._retire_primary_platform(Platform.TELEGRAM)  # a stop: no adapter comes back
    await chat.end_turn()

    [line] = _not_delivered_lines(caplog)
    assert line.getMessage() == (f"Final reply not delivered: platform=telegram chat=c session=s "
                                 f"chars={len(REPLY)} reason=no_live_adapter")
    assert chat.old.sent == []
    assert ledger_rows() == [("failed", REPLY)]
    assert [row["content"] for row in boot_sweep_of_the_next_process(monkeypatch)] == [REPLY]


# --- R3: no silent drop on any cancel path ---------------------------------------------------

@pytest.mark.asyncio
async def test_r3_a_cancel_while_the_adapter_still_serves_the_chat_logs_the_reply(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    chat = await _chat_with_running_turn(tmp_path, monkeypatch)

    chat.old._expected_cancelled_tasks.add(chat.processing)
    chat.processing.cancel()  # the adapter stays registered: no replacement to hand over to
    await asyncio.gather(chat.processing, return_exceptions=True)
    await chat.end_turn()

    [line] = _not_delivered_lines(caplog)
    assert line.getMessage().endswith(f"chars={len(REPLY)} reason=consumer_cancelled")
    assert chat.old.sent == []


@pytest.mark.asyncio
async def test_r3_a_reply_the_task_held_when_the_reconcile_cancelled_it_is_handed_over(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    chat = await _chat_with_running_turn(tmp_path, monkeypatch)
    preparing = asyncio.Event()
    extract = chat.old._extract_response_content

    async def prepare(*args, **kwargs):
        preparing.set()
        await asyncio.Event().wait()  # the reconcile cancels the task here, before its ledgered send
        return await extract(*args, **kwargs)
    chat.old._extract_response_content = prepare
    chat.finish.set()
    await asyncio.wait_for(preparing.wait(), 10)

    await chat.runner._retire_primary_platform(Platform.TELEGRAM)
    new = chat.replace_adapter()
    await async_wait_until(lambda: not chat.runner._background_tasks, timeout=10, what="the hand-over")

    assert new.sent == [REPLY] and chat.old.sent == []
    assert len(_handed_over_lines(caplog)) == 1 and not _not_delivered_lines(caplog)


# --- R4: exactly one send, with the drain-final-send claim and the reconnect hold -----------

@pytest.mark.asyncio
async def test_r4_the_hand_over_send_holds_the_final_delivery_claim_and_sends_once(tmp_path, monkeypatch):
    chat = await _chat_with_running_turn(tmp_path, monkeypatch)

    await chat.runner._retire_primary_platform(Platform.TELEGRAM)
    new = chat.replace_adapter()
    new.ack.clear()  # the platform has the reply; its ACK has not reached the gateway yet
    chat.finish.set()
    await asyncio.wait_for(new.on_platform.wait(), 10)

    assert len(final_delivery_units(chat.runner)) == 1, "a restart could stop the gateway mid-send"
    assert chat.runner._awaitable_work_count() >= 1
    new.ack.set()
    await settle(chat.old, chat.authority)

    assert new.sent == [REPLY]
    assert final_delivery_units(chat.runner) == []
    assert ledger_rows() == [("delivered", REPLY)]
    assert boot_sweep_of_the_next_process(monkeypatch) == []


# --- R5: post-delivery callbacks run once, after the handed-over send ------------------------

@pytest.mark.asyncio
async def test_r5_post_delivery_callbacks_run_once_after_the_handed_over_send(tmp_path, monkeypatch):
    fired = []
    chat = await _chat_with_running_turn(tmp_path, monkeypatch)
    chat.old.register_post_delivery_callback("s", lambda: fired.append(list(new_sent())))

    def new_sent():
        adapter = chat.runner.adapters.get(Platform.TELEGRAM)
        return adapter.sent if adapter is not None else []

    await chat.runner._retire_primary_platform(Platform.TELEGRAM)
    assert fired == [], "the callbacks ran before the reply was sent"
    chat.replace_adapter()
    await chat.end_turn()

    assert fired == [[REPLY]]


# --- R6: reply hold: the released final goes out, never the held draft ----------------------

@pytest.mark.asyncio
async def test_r6_a_held_reply_hands_over_the_released_final_not_the_draft(tmp_path, monkeypatch):
    from gateway.session_results import execution_result
    released = "the checked answer"
    chat = await _chat_with_running_turn(tmp_path, monkeypatch)
    turn = chat.runner._handle_message

    async def held_turn(event):
        response = await turn(event)
        execution_result.get()["result"] = {"final_response": released, "messages": [
            {"role": "assistant", "content": "a draft the reply check hid", "display_kind": "hidden"},
            {"role": "assistant", "content": released}]}
        return response
    chat.runner._handle_message = held_turn

    await chat.runner._retire_primary_platform(Platform.TELEGRAM)
    new = chat.replace_adapter()
    await chat.end_turn(reply=released)

    assert new.sent == [released]


# --- R7: the bound runs from the reply-ready time, not from the reconcile --------------------

@pytest.mark.asyncio
async def test_r7_the_wait_bound_starts_when_the_reply_is_ready(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(reply_handover, "HANDOVER_WAIT_SECS", 2.0)
    chat = await _chat_with_running_turn(tmp_path, monkeypatch)

    await chat.runner._retire_primary_platform(Platform.TELEGRAM)
    assert await held_after_a_while(chat.authority.sessions["s"].task)  # 2 s: the bound, if it ran from here
    await _turn_settled(chat)
    assert await _hand_over_still_waiting(chat.authority, 1.0), "the bound ran from the reconcile"
    new = chat.replace_adapter()
    await settle(chat.old, chat.authority)

    assert new.sent == [REPLY] and not _not_delivered_lines(caplog)


@pytest.mark.asyncio
async def test_r7_the_bound_ends_the_wait_two_seconds_after_the_reply_is_ready(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(reply_handover, "HANDOVER_WAIT_SECS", 2.0)
    chat = await _chat_with_running_turn(tmp_path, monkeypatch)
    await chat.runner._retire_primary_platform(Platform.TELEGRAM)

    loop = asyncio.get_running_loop()
    await _turn_settled(chat)
    ready = loop.time()
    await settle(chat.old, chat.authority)

    assert loop.time() - ready >= 2.0 - reply_handover._POLL_SECS
    assert len(_not_delivered_lines(caplog)) == 1


# --- R8: the off switch ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_r8_off_switch_keeps_the_base_send_path_and_still_logs(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    (get_hermes_home() / "config.yaml").write_text("agent:\n  reconcile_reply_handover: false\n")
    chat = await _chat_with_running_turn(tmp_path, monkeypatch)

    await chat.runner._retire_primary_platform(Platform.TELEGRAM)
    new = chat.replace_adapter()
    await chat.end_turn()

    assert new.sent == [] and chat.old.sent == []
    [line] = _not_delivered_lines(caplog)
    assert line.getMessage().endswith("reason=consumer_cancelled")
    assert not _handed_over_lines(caplog)


@pytest.mark.asyncio
async def test_r4_with_the_discord_reconnect_hold_each_reply_goes_once_through_the_replacement(make_harness, caplog):
    caplog.set_level(logging.INFO)
    h, old = await make_harness()
    finish, started = asyncio.Event(), asyncio.Event()
    ran = h.runner._handle_message_with_agent

    async def turn(event, *args, **kwargs):
        if event.text == "long":
            started.set()
            await finish.wait()
        return await ran(event, *args, **kwargs)
    h.monkeypatch.setattr(h.runner, "_handle_message_with_agent", turn)
    await old.handle_message(h.event(old, "long", "1001"))
    await asyncio.wait_for(started.wait(), 10)

    await h.retire(old)  # retired for a reconnect: inbound to it is held for the replacement
    old._enqueue_text_event(h.event(old, "held", "1002", chat="5002"))
    await async_wait_until(lambda: not old._pending_text_batch_tasks, what="the batch flushed into the hold")
    await h.runner._bounded_adapter_teardown(old, Platform.DISCORD)  # the turn's waiting task is cancelled
    await h.reconnect(h.adapter("new"))
    finish.set()

    assert sorted(await all_turns(h, 2)) == ["held", "long"]
    await async_wait_until(lambda: len(_handed_over_lines(caplog)) == 1, timeout=10, what="the hand-over")
    assert h.sent == [("new", "ok"), ("new", "ok")]
