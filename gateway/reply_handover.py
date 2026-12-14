"""A finished reply whose adapter task was cancelled: send it through the adapter that serves the chat now.

A platform reconcile (``gateway/run_platform_reconcile.py``) retires an adapter after
``agent.restart_drain_timeout`` (0 s by default); its teardown cancels the adapter task that waits for
the reply, while the turn runs on in the session authority. The reply was then dropped with no log
and no delivery-ledger row, in two windows:

- the task waited in ``admit_message``: the drain resolved a waiter nobody awaited. ``admit_message``
  notes the waiter (:func:`note_orphaned_waiter`); the drain hands the reply over
  (:func:`hand_over_orphaned_reply`) when it resolves it;
- the task had the reply but its ledgered send had not started (it still holds the final-delivery
  claim): ``_process_message_background`` hands it over (:func:`hand_over_cancelled_reply`).

When the adapter that received the message no longer serves its chat (retired, replaced), the reply
goes once, through the normal ledgered final send, to the live adapter of the same platform and
profile, waiting at most :data:`HANDOVER_WAIT_SECS` from the reply-ready time for one to connect
(``agent.reconcile_reply_handover``, default on). Every other outcome logs ``Final reply not
delivered`` (also with the key off): silence is the defect. The turn's post-delivery callback, left
in the receiving adapter's slot, runs once afterwards.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, replace
from typing import Any, Optional

from gateway.final_delivery_claims import claim, move_claim, release_final_delivery
from gateway.platforms.base_post_delivery import mark_reply_owed_elsewhere, run_post_delivery_callback, turn_run_generation
from gateway.session_ingress import _execution_scope, _marker_adopters, _move_marker, deliver_response
from gateway.session_runtime_workers import track_mutation
from gateway.warning_notifications import diagnostic_wake_muted
from hermes_cli.config import read_raw_config_readonly
from utils import is_truthy_value

logger = logging.getLogger(__name__)

HANDOVER_WAIT_SECS = 120.0  # from the reply-ready time: a reconnect takes seconds, a stopped platform never comes
_POLL_SECS = 0.5
_POST_DELIVERY_TIMEOUT_SECS = 30.0  # ``_POST_DELIVERY_CALLBACK_TIMEOUT_SECONDS`` of the adapter lifecycle
# A failed row with this error is sent again only by the platform's next reconnect or the next boot's
# sweep, never by the timed redelivery, which would send it through the retired adapter.
_RECONNECT_ONLY_ERROR = "send_path_degraded"


@dataclass(frozen=True)
class OrphanedReply:
    """A reply whose adapter task was cancelled: the event it was owed for, the adapter that received
    it (None when nothing names it), and the session key its post-delivery slot is registered under."""
    event: Any
    receiving: Any
    route: str


def handover_enabled() -> bool:
    """``agent.reconcile_reply_handover`` (default true). Blocking: call off the loop."""
    cfg = read_raw_config_readonly()
    agent_cfg = cfg.get("agent", {}) if isinstance(cfg, dict) else {}
    value = agent_cfg.get("reconcile_reply_handover", True) if isinstance(agent_cfg, dict) else True
    return is_truthy_value(value, default=True)


def _orphans(authority: Any) -> dict:
    found = getattr(authority, "orphaned_waiters", None)
    if found is None:
        found = authority.orphaned_waiters = {}
    return found


def _receiving_adapter(runner: Any, source: Any) -> Any:
    ref = getattr(source, "_transport_adapter_ref", None)
    adapter = ref() if callable(ref) else None
    return adapter if adapter is not None else runner._delivery_adapter_for(source)


def note_orphaned_waiter(authority: Any, admission_id: str, event: Any, route: str, waiter: asyncio.Future) -> None:
    """``admit_message``'s task was cancelled before its waiter resolved. A waiter resolved by anything
    but the drain's settled reply (a refusal, a pause) owes no reply: its done-callback only releases
    what the turn left to the adapter event and runs the post-delivery callback."""
    orphan = OrphanedReply(event, _receiving_adapter(authority.runner, event.source), route)
    _orphans(authority)[admission_id] = orphan
    mark_reply_owed_elsewhere(event)

    def _released(_waiter: asyncio.Future) -> None:
        if _orphans(authority).get(admission_id) is orphan:
            del _orphans(authority)[admission_id]
            track_mutation(authority, _close(authority.runner, orphan, _delivery_copy(event), authority, admission_id))
    waiter.add_done_callback(_released)


def take_orphan(authority: Any, admission_id: str) -> Optional[OrphanedReply]:
    """The orphan of *admission_id*, removed; call before its waiter resolves."""
    return _orphans(authority).pop(admission_id, None)


def hand_over_orphaned_reply(authority: Any, orphan: OrphanedReply, admission_id: str, response: Any) -> None:
    """The drain settled the turn of an orphaned waiter: deliver its reply on a tracked task (the FIFO
    goes on; shutdown and profile retirement join it)."""
    ready_at = asyncio.get_running_loop().time()
    delivery = _delivery_copy(orphan.event)
    track_mutation(authority, _deliver_then_close(
        authority.runner, orphan, delivery, response, ready_at, authority, admission_id))


def hand_over_cancelled_reply(adapter: Any, event: Any, session_key: str, response: Any) -> None:
    """``_process_message_background`` was cancelled holding *response*. Its ledgered send never started
    when the event still holds the final-delivery claim (the ledger bracket takes it over); a send
    that started is the ledger's to finish. The task inherits the cancelled task's profile scope."""
    runner = getattr(adapter, "gateway_runner", None)
    if runner is None or not response or getattr(event, "_final_delivery_claim", None) is None:
        return
    mark_reply_owed_elsewhere(event)
    loop = asyncio.get_running_loop()
    task = loop.create_task(_deliver_then_close(
        runner, OrphanedReply(event, adapter, session_key), _delivery_copy(event), response, loop.time()))
    runner._background_tasks.add(task)
    task.add_done_callback(runner._background_tasks.discard)


def _delivery_copy(event: Any) -> Any:
    """The event the hand-over sends with: it owns the turn's crash marker and final-delivery claim, so
    the cancelled lifecycle's own unwind releases neither. The source (and its routing provenance) is
    shared."""
    delivery = replace(event)
    _move_marker(event, delivery)
    move_claim(event, delivery)
    delivery._turn_marker_handoff = True
    delivery._hermes_run_generation = getattr(event, "_hermes_run_generation", None)
    released = getattr(event, "_gateway_marker_released", None)
    if released is not None:
        delivery._gateway_marker_released = released  # the drain's bounded wait listens on it
    return delivery


def _owed_text(adapter: Any, event: Any, response: Any) -> str:
    if adapter is None or diagnostic_wake_muted(event):
        return ""
    text, _ttl = adapter._unwrap_ephemeral(response)
    return text or ""


def _not_delivered(source: Any, route: str, chars: int, reason: str) -> None:
    logger.error("Final reply not delivered: platform=%s chat=%s session=%s chars=%d reason=%s",
                 getattr(source.platform, "value", source.platform), source.chat_id, route, chars, reason)


async def _await_live_adapter(runner: Any, source: Any, receiving: Any, deadline: float) -> tuple:
    """``(adapter, None)`` once one other than *receiving* serves *source*, else ``(None, reason)``."""
    loop = asyncio.get_running_loop()
    while True:
        live = runner._delivery_adapter_for(source)
        if live is not None and live is not receiving:
            return live, None
        if not getattr(runner, "_running", False):
            return None, "gateway_stopping"
        if loop.time() >= deadline:
            return None, "no_live_adapter"
        await asyncio.sleep(_POLL_SECS)


async def _deliver_then_close(runner, orphan, delivery, response, ready_at, authority=None, admission_id=None) -> None:
    try:
        await _deliver(runner, orphan, delivery, response, ready_at, authority)
    finally:
        await _close(runner, orphan, delivery, authority, admission_id)


async def _deliver(runner, orphan, delivery, response, ready_at, authority) -> None:
    source, receiving = delivery.source, orphan.receiving
    text = _owed_text(receiving or runner._delivery_adapter_for(source), delivery, response)
    if not text:
        return  # nothing owed: it streamed, or the turn had no reply
    live = runner._delivery_adapter_for(source)
    if (live is not None and live is receiving) or not await asyncio.to_thread(handover_enabled):
        _not_delivered(source, orphan.route, len(text), "consumer_cancelled")
        return
    live, reason = await _await_live_adapter(runner, source, receiving, ready_at + HANDOVER_WAIT_SECS)
    if live is None:
        _not_delivered(source, orphan.route, len(text), reason)
        if receiving is not None and await receiving.ledger_attempted_final(
                delivery, orphan.route, response, error=_RECONNECT_ONLY_ERROR):
            logger.warning("Final reply kept owed in the delivery ledger: the platform's next reconnect "
                           "or the next boot's sweep sends it (session=%s)", orphan.route)
        return
    if getattr(delivery, "_final_delivery_claim", None) is None:
        delivery._final_delivery_claim = claim(runner, source, orphan.route)  # the restart wait counts it
    try:
        if authority is None:
            delivered = await deliver_response(live, delivery, orphan.route, response)
        else:
            with await _execution_scope(authority, None):
                delivered = await deliver_response(live, delivery, orphan.route, response)
    except Exception as exc:
        logger.debug("Hand-over send failed", exc_info=True)
        _not_delivered(source, orphan.route, len(text), f"send_error:{type(exc).__name__}")
        return
    if not delivered:
        # The ledgered send marked its row failed: the timed or reconnect redelivery retries it.
        _not_delivered(source, orphan.route, len(text), "send_failed")
        return
    logger.warning("Final reply handed to the replacement adapter: platform=%s chat=%s session=%s chars=%d",
                   getattr(source.platform, "value", source.platform), source.chat_id, orphan.route, len(text))


async def _close(runner, orphan, delivery, authority=None, admission_id=None) -> None:
    """Release what the cancelled lifecycle left to the reply (its claim, its crash marker, the adopter
    entry), then run the turn's post-delivery callback from the receiving adapter's slot."""
    if authority is not None:
        adopters = _marker_adopters(authority)
        if adopters.get(admission_id) is orphan.event:
            del adopters[admission_id]
    release_final_delivery(delivery)
    if getattr(delivery, "_gateway_active_turn_token", None):
        await runner._clear_durable_active_turn(delivery)
    released = getattr(delivery, "_gateway_marker_released", None)
    if released is not None:
        released.set()
    pop = getattr(orphan.receiving, "pop_post_delivery_callback", None)
    if callable(pop):
        await run_post_delivery_callback(
            pop(orphan.route, generation=turn_run_generation(delivery)), _POST_DELIVERY_TIMEOUT_SECS)
