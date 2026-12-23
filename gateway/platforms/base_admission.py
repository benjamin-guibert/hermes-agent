"""What an adapter logs for an inbound message that no gateway handler takes."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.platforms.event import MessageEvent

logger = logging.getLogger("gateway.platforms.base")


def note_unhandled_inbound(adapter: BasePlatformAdapter, event: MessageEvent) -> None:
    """Shutdown withdrew admission: name each dropped event, nothing replays it (#146858). Never
    installed: every inbound is discarded on a live adapter; say so once (#102260)."""
    if getattr(adapter, "_admission_withdrawn", False):
        logger.warning("[%s] Dropping inbound message %s at shutdown: admission was withdrawn (session %s)",
                       adapter.name, event.message_id, adapter._event_session_key(event))
    elif not getattr(adapter, "_no_message_handler_logged", False):
        adapter._no_message_handler_logged = True
        logger.error("[%s] Dropping inbound message: no gateway message handler is installed on this "
                     "adapter. The adapter is connected and can send, but every inbound message is "
                     "discarded.", adapter.name)
