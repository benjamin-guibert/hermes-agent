"""The question for an edit of a scheduled job, on Discord, from the agent's tool call to the message that is sent."""

import asyncio
import json
import logging
import random
import re
from types import SimpleNamespace

import pytest

import tools.cronjob_tools  # registers cronjob_manage

from agent.i18n import t
from agent.subagent_lifecycle import bind_subagent_parent
from approval import gate
from approval.context import get_current_session_key
from gateway.config import PlatformConfig
from gateway.platforms.base_exec_approval import card_reason_with_why, with_approval_kind
from gateway.run_turn_runner_approval_text import kind_and_body
from plugins.platforms.discord.adapter import DiscordAdapter, ExecApprovalView
from plugins.platforms.discord.archived_redirect import discord_sdk
from tools.registry import registry

_rng = random.Random(7)
_WORDS = ["".join(_rng.choices("bcdfghklmnprstv", k=_rng.randint(3, 9))) for _ in range(5200)]
ONE_LINE = " ".join(_WORDS)[:26_000]
MANY_LINES = "\n".join(re.findall(r".{1,78}(?: |$)", ONE_LINE))


class _Discord:
    """One text channel and the people the bot can look up."""

    def __init__(self, people, refuse_files=False):
        self.posts, self.people, self.refuse_files = [], people, refuse_files
        self.user = SimpleNamespace(id=900)

    def get_channel(self, _channel_id):
        return SimpleNamespace(id=555, send=self._send)

    async def _send(self, **message):
        if self.refuse_files and message.get("files"):
            raise RuntimeError("413 Payload Too Large")
        self.posts.append(message)
        return SimpleNamespace(id=1000 + len(self.posts))

    def get_user(self, _user_id):
        return None

    async def fetch_user(self, user_id):
        if user_id not in self.people:
            raise RuntimeError("404 Unknown User")
        return SimpleNamespace(bot=self.people[user_id])

    @property
    def card(self):
        cards = [post for post in self.posts if post.get("view")]
        assert len(cards) == 1, (self.result, self.posts)
        return cards[0]

    @property
    def read(self):
        """Everything the person sees, without what Discord needs (fences, counters, invisible marks)."""
        return "\n".join(post["content"] for post in self.posts).replace("\u200c", "")

    @property
    def can_allow(self):
        view = self.card["view"]
        return view.allow_once not in view.dropped


@pytest.fixture
def ask(monkeypatch, tmp_path):
    """``ask(call, ...)``: dispatch one cronjob_manage call in a Discord turn and return the posts it made."""
    for name in ("HERMES_INTERACTIVE", "HERMES_CRON_SESSION", "DISCORD_APPROVAL_MENTIONS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "discord")
    sdk = discord_sdk()
    monkeypatch.setattr(sdk, "File", lambda fp, filename: SimpleNamespace(name=filename, text=fp.read().decode()), raising=False)
    monkeypatch.setattr(sdk, "Object", lambda id: SimpleNamespace(id=id), raising=False)
    monkeypatch.setattr(sdk, "AllowedMentions", lambda **fields: SimpleNamespace(**fields), raising=False)
    # The stand-in for discord.ui.View has no remove_item. Record the dropped buttons themselves: they are Button
    # objects with the real discord.py and methods with the stand-in, and each is equal to the view's own attribute.
    monkeypatch.setattr(ExecApprovalView, "dropped", (), raising=False)
    monkeypatch.setattr(ExecApprovalView, "remove_item", lambda self, item: setattr(
        self, "dropped", (*self.dropped, item)), raising=False)
    key = get_current_session_key()

    def run(call, *, people=None, allowed=("111", "900"), refuse_files=False, kind=None):
        client = _Discord({111: False, 900: True} if people is None else people, refuse_files)
        adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))
        adapter._client, adapter._allowed_user_ids = client, set(allowed)

        def notify(data):
            shown_kind, body = kind_and_body(data, data["command"], data["description"])
            flags = {name: data.get(name, default) for name, default in (
                ("allow_permanent", True), ("allow_session", True), ("smart_denied", False))}
            asyncio.run(with_approval_kind(kind or shown_kind, adapter.send_exec_approval(
                chat_id="555", command=body, session_key=key, request_id=data["request_id"],
                description=card_reason_with_why(adapter, body, data["description"], "", False, ""), **flags)))
            gate.ack_gateway_approval(key, data["request_id"])
            gate.resolve_gateway_approval(key, "deny", request_id=data["request_id"])
        gate.register_gateway_notify(key, notify)
        try:
            with bind_subagent_parent(SimpleNamespace(_turn_user_request=None)):
                client.result = json.loads(registry.dispatch("cronjob_manage", call))
        finally:
            gate.unregister_gateway_notify(key)
        return client
    return run


def _job(text):
    from cron import jobs
    return jobs.create_job(prompt=text, schedule="every day at 8am", name="Digest")["id"]


@pytest.mark.parametrize("old", [MANY_LINES, ONE_LINE], ids=["many lines", "one line"])
def test_a_small_change_in_a_very_long_text_is_shown_and_can_be_allowed(ask, old):
    middle = old.split()[len(old.split()) // 2]
    at = old.index(f" {middle} ", len(old) // 3) + 1
    new = old[:at] + "CHANGED" + old[at + len(middle):]
    chat = ask({"action": "update", "job_id": _job(old), "prompt": new})
    removed = [line for line in chat.read.split("\n") if line.startswith("- ")]
    added = [line for line in chat.read.split("\n") if line.startswith("+ ")]
    assert len(removed) == len(added) == 1
    assert middle in removed[0] and "CHANGED" in added[0]
    assert chat.can_allow
    assert chat.card["content"].startswith("<@111>\n")
    assert [user.id for user in chat.card["allowed_mentions"].users] == [111]
    assert (chat.card["allowed_mentions"].roles, chat.card["allowed_mentions"].everyone) == (False, False)
    assert {file.name: file.text for file in chat.card["files"]} == {"old-text.txt": old, "new-text.txt": new}
    assert all(len(post["content"]) <= 2000 for post in chat.posts)


def test_a_failed_upload_is_named_and_the_change_can_still_be_allowed(ask):
    chat = ask({"action": "update", "job_id": _job(MANY_LINES), "prompt": MANY_LINES + "\nOne more line."},
               refuse_files=True)
    assert "files" not in chat.card and "+ One more line." in chat.read
    assert t("platform.discord.approval.texts_not_attached") in chat.card["content"]
    assert chat.can_allow
    assert len(chat.card["content"]) <= 2000


def test_a_change_that_does_not_fit_the_messages_says_so_and_offers_only_deny(ask):
    chat = ask({"action": "update", "job_id": _job(MANY_LINES), "prompt": MANY_LINES[::-1]})
    assert not chat.can_allow
    assert "too long to allow here" in chat.read and "do not fit the messages" in chat.read


def test_a_short_edit_has_no_files(ask):
    chat = ask({"action": "update", "job_id": _job("Say hello."), "prompt": "Say good morning."})
    assert "files" not in chat.card
    assert "Say hello. -> Say good morning." in chat.read and chat.card["content"].startswith("<@111>\n")


def _resume():
    from cron import jobs
    job_id = _job("Say hello.")
    jobs.pause_job(job_id)
    return {"action": "resume", "job_id": job_id}


@pytest.mark.parametrize("call", [
    _resume, lambda: {"action": "create", "prompt": "Say hello.", "schedule": "every day at 8am", "name": "Hello",
                      "deliver": "discord:42"}], ids=["resume", "new job"])
def test_every_question_about_a_job_mentions_the_owner(ask, call):
    assert ask(call()).card["content"].startswith("<@111>\n")


@pytest.mark.parametrize("people, allowed", [
    ({111: False, 112: False}, ("111", "112")), ({}, ("111",)), ({900: True}, ("900",)), ({}, ("alice",)), ({}, ())],
    ids=["two people", "lookup fails", "only a bot", "no number", "nobody"])
def test_an_unknown_owner_gets_the_card_without_a_mention_and_a_warning(ask, caplog, people, allowed):
    with caplog.at_level(logging.WARNING, logger="plugins.platforms.discord.approval_card"):
        chat = ask({"action": "update", "job_id": _job("Say hello."), "prompt": "Say bye."}, people=people, allowed=allowed)
    assert "<@" not in chat.card["content"] and chat.can_allow
    assert "mentions nobody" in caplog.text


def test_a_command_approval_still_mentions_nobody_by_default(ask):
    chat = ask({"action": "update", "job_id": _job("Say hello."), "prompt": "Say bye."}, kind="command")
    assert "<@" not in chat.card["content"] and "allowed_mentions" not in chat.card
