"""One cron delivery target: its state, its error notes, and the guarded unknown outcome."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from gateway.config import Platform

logger = logging.getLogger("cron.scheduler")


@dataclass
class _TargetDelivery:
    """Per-target delivery state shared by the live-adapter and standalone lanes."""

    job: dict
    platform: Any
    platform_name: str
    chat_id: str
    thread_id: Optional[str]
    transport: Any
    pconfig: Any
    runtime_adapter: Any
    target_adapters: Any
    config: Any
    loop: Any
    notify_delivery: bool
    origin: dict
    origin_target: bool
    origin_user_id: Optional[str]
    is_dm_target: bool
    mirror_text: str
    mirror_this_target: bool
    in_channel_surface: bool
    inchannel_continuable: bool
    opened_thread_id: Optional[str]
    delivery_receipt: Optional[dict] = None
    live_adapter_ready: bool = False
    force_document: bool = False  # [[as_document]]: images go unrecompressed
    live_error: Optional[str] = None  # the live lane's own rejection string, e.g. "send_path_degraded"
    # The adapter's SendResult.retryable verdict for live_error (carried by DeliverySendError on the
    # exception arm, read off the SendResult on the unconfirmed arm). The string alone is ambiguous —
    # Telegram's "Not connected" is retryable while the bot client rebuilds, permanent when the fatal
    # is not — so the queue gate keys on this flag, not on widening a string set.
    live_retryable: Optional[bool] = None
    standalone_error: Optional[str] = None  # the standalone sender's own rejection string
    replay_blocked: bool = False  # guarded unknown outcome: no alternate transport may replay
    standalone_in_flight: bool = False  # the standalone send may have delivered (timeout, lost answer, partial)
    run_session_id: Optional[str] = None  # the agent run's own session when this send is its answer (#165500)
    shared_routes: bool = False
    completes_run: bool = False  # the run's only destination, nothing else lost: its text is the whole delivery

    @property
    def is_relay(self) -> bool:
        return self.transport is not None and self.transport.is_relay

    @property
    def where(self) -> str:
        # A topic-routed target without its thread id names the wrong lane in failure reports.
        base = f"{self.platform_name}:{self.chat_id}"
        return f"{base}:{self.thread_id}" if self.thread_id else base


def _note_target_error(job: dict, msg: str, errors: list) -> None:
    """Log a per-target delivery failure as a WARNING and record it in ``errors``."""
    logger.warning("Job '%s': %s", job["id"], msg)
    errors.append(msg)


def _retain_guarded_unknown(t, error, delivery_errors, unverified_targets):
    raw = getattr(getattr(error, "result", None), "raw_response", None)
    if (t.platform != Platform.DISCORD or not isinstance(raw, dict)
            or raw.get("progress_contract") not in ("discord.archived_redirect.v1", "discord.delivery_hold.v1")
            or raw.get("resume_safe") is not False):
        return False
    t.delivery_receipt = raw
    t.replay_blocked = True
    t.live_error = str(error)
    t.live_retryable = False
    message = f"unconfirmed delivery to {t.platform_name}:{raw.get('chat_id')}; automatic replay refused"
    _note_target_error(t.job, message, delivery_errors)
    unverified_targets.append(t.where)
    logger.warning("Job '%s': unconfirmed to %s:%s confirmed_ids=%s", t.job["id"],
                   t.platform_name, raw.get("chat_id"), raw.get("message_ids", []))
    return True
