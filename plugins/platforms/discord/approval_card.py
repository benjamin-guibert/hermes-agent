"""What an approval card on Discord carries beside its text: who it mentions, and the whole texts of an edited job.

A scheduled-job question mentions the owner: the one human among the numeric allowed users. Any other approval
mentions all of them, and only when ``discord.approval_mentions`` is on.
"""
from __future__ import annotations

import asyncio
import io
import logging
from dataclasses import dataclass
from typing import Any, Optional

from agent.i18n import t
from gateway.platforms.base_exec_approval import is_schedule_kind
from plugins.platforms.discord.archived_redirect import discord_sdk
from plugins.platforms.discord.owner_ping_thread import _is_human

logger = logging.getLogger(__name__)

_OWNER_MENTION_ROOM = len(f"<@{2 ** 64 - 1}>")
_LOOKUP_SECONDS = 5.0


def _numeric_users(adapter: Any) -> list[str]:
    return sorted(str(uid) for uid in adapter._allowed_user_ids if str(uid).isdigit())


def upload_failed_text() -> str:
    return t("platform.discord.approval.texts_not_attached")


def room(adapter: Any) -> int:
    """What the mention, and the line about a failed upload, take from the message."""
    if not is_schedule_kind():
        return len(adapter._approval_mention_content() or "") + 1
    return _OWNER_MENTION_ROOM + 1 + len(upload_failed_text()) + 2


async def _owner(adapter: Any) -> Optional[str]:
    client = adapter._client
    users = [uid for uid in _numeric_users(adapter) if uid != str(getattr(getattr(client, "user", None), "id", ""))]

    async def human(uid: str) -> bool:
        try:
            return await asyncio.wait_for(_is_human(client, uid), _LOOKUP_SECONDS)
        except Exception as exc:  # health: allow BLE001 -- a failed lookup must never hold back the question
            logger.warning("Discord user lookup for a job question failed: %s", exc or type(exc).__name__)
            return False

    people = [uid for uid, yes in zip(users, await asyncio.gather(*map(human, users))) if yes]
    if len(people) == 1:
        return people[0]
    logger.warning("A scheduled-job question mentions nobody: %d people are in the allowed users, and the owner is "
                   "known only when there is exactly one", len(people))
    return None


@dataclass(frozen=True)
class Mention:
    """Who the card pings: *text* in front of its content, and the only *users* Discord may ping for it."""
    text: str = ""
    users: Any = True

    def around(self, content: str) -> dict[str, Any]:
        allowed = getattr(discord_sdk(), "AllowedMentions", None)
        if not self.text:
            return {"content": content}
        return {"content": f"{self.text}\n{content}", **({} if allowed is None else {"allowed_mentions": allowed(
            users=self.users, roles=False, everyone=False, replied_user=False)})}


async def mention_fields(adapter: Any) -> Mention:
    if not is_schedule_kind():
        return Mention(adapter._approval_mention_content() or "")
    owner = await _owner(adapter)
    return Mention(f"<@{owner}>", [discord_sdk().Object(id=int(owner))]) if owner else Mention()


def text_files(prompt: Any) -> list[Any]:
    """The whole old and new text of the edit *prompt* asks about, as files; none when the card is enough."""
    texts = (prompt.pending.data.get("full_texts") if prompt.pending is not None else None) or {}
    return [discord_sdk().File(io.BytesIO(texts[name].encode("utf-8", "replace")), filename=f"{name}-text.txt")
            for name in ("old", "new") if name in texts]


async def send_with_files(adapter: Any, prompt: Any, build: Any) -> Any:
    """Send the card with its files. The card is whole without them: when the upload fails it goes out again and says so."""
    if not text_files(prompt):
        return await adapter._send_prompt(prompt.chat_id, prompt.metadata, lambda _channel: build())
    result = await adapter._send_prompt(prompt.chat_id, prompt.metadata, lambda _channel: build(text_files(prompt)))
    if result.success:
        return result
    logger.warning("The texts of an edited job were not attached to its question: %s", result.error)
    return await adapter._send_prompt(
        prompt.chat_id, prompt.metadata, lambda _channel: build(note=f"\n\n{upload_failed_text()}"))
