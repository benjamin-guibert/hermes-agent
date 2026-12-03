"""``discord.owner_thread_channels``: in a thread under a project channel, the bot that opened it answers.

Several agents (one gateway each) share a server, and the owner talks in "project channels" with no
mentions. A top-level mention of agent X opens X's auto-thread, and the channel gates match a
thread on its parent too: the agent that lists the project channel in ``free_response_channels``
would answer the owner's unmentioned follow-up in X's thread, while X itself, with
``thread_require_mention``, drops it. For a person's message in a thread whose parent is listed
here, the thread owner (``Thread.owner_id``) decides instead:

- this bot opened it: ``"free"``, no mention needed (also after a restart, when the thread is
  not in the participation tracker);
- another bot opened it: ``"mention"``, only an explicit mention of this bot admits it;
- the owner is not in the member/user cache (the Server Members intent is off, so after a restart
  other agents' bot users often are not): ``None`` when the author opened the thread (a person's
  own thread), else ``"mention"``, the safe side (no double answer);
- anything else: ``None``, the base gates decide (a person opened the thread, a bot or webhook
  author, a top-level message, another parent channel).

An empty or unset list returns ``None`` for every message. All three ingress paths (live
``_handle_message``, ``_discord_message_admission``, recovered ``_dispatch_recovered_message``)
read this one decision.
"""
from __future__ import annotations

import logging
from typing import Any, Literal, Optional

from plugins.platforms.discord.adapter_authorization import is_automated_message

logger = logging.getLogger(__name__)

CONFIG_KEY = "owner_thread_channels"
ENV_KEY = "DISCORD_OWNER_THREAD_CHANNELS"

OwnerThreadGate = Optional[Literal["free", "mention"]]


def owner_thread_gate(adapter: Any, message: Any) -> OwnerThreadGate:
    """How the mention gate treats *message* in a project thread; ``None`` leaves it to the base gates."""
    project_channels = adapter._gate_csv_set(adapter._gate_raw(CONFIG_KEY, ENV_KEY))
    if not project_channels:
        return None
    # Lazy: adapter.py imports this module, and tests swap ``discord.Thread`` on its ``discord``.
    from plugins.platforms.discord import adapter as discord_adapter
    channel = getattr(message, "channel", None)
    if not isinstance(channel, discord_adapter.discord.Thread) or is_automated_message(message):
        return None
    if adapter._get_parent_channel_id(channel) not in project_channels:
        return None
    owner_id = getattr(channel, "owner_id", None)
    if owner_id is None:
        return None
    if str(owner_id) == str(adapter._client.user.id):
        return "free"
    owner = _cached_user(adapter, message, int(owner_id))
    if owner is None:
        own_thread = str(owner_id) == str(message.author.id)
        logger.debug("[%s] owner thread %s: owner %s not cached; %s",
                     adapter.name, channel.id, owner_id, "base gates apply" if own_thread else "mention required")
        return None if own_thread else "mention"
    return "mention" if getattr(owner, "bot", False) else None


def _cached_user(adapter: Any, message: Any, user_id: int) -> Any:
    guild = getattr(message, "guild", None) or getattr(message.channel, "guild", None)
    member = guild.get_member(user_id) if guild is not None else None
    return member if member is not None else adapter._client.get_user(user_id)
