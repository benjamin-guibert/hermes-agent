"""``discord.owner_thread_channels``: in a thread under a project channel, the bot that opened it answers.

Several agents (one gateway each) share a server. Every agent requires a mention; only the default
agent lists the project channels in ``free_response_channels``. A top-level mention of agent X
opens X's auto-thread. Without this gate the parent's free-response entry also made that thread
free for the default agent, so the default agent answered the owner's unmentioned follow-up and X,
held by ``thread_require_mention``, stayed silent. With the gate, in a project thread:

- the thread owner is this bot: a person's message needs no mention (also after a restart);
- the thread owner is another bot: only an explicit mention of this bot admits the message;
- the thread owner is not cached: a mention is required, unless the author opened the thread;
- otherwise (a person owns the thread, a bot author, a top-level message, a thread under another
  channel, the key unset): the base behaviour.
"""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
import plugins.platforms.discord.adapter as discord_platform
from plugins.platforms.discord.adapter import DiscordAdapter

PROJECT_CHANNEL = 1000
OTHER_CHANNEL = 1001
THREAD = 2000
DEFAULT_BOT = 999
BOT_X = 555
OWNER = 42


class FakeGuild:
    def __init__(self, members):
        self.id = 1
        self.name = "Server"
        self._members = {member.id: member for member in members}

    def get_member(self, user_id):
        return self._members.get(user_id)


class FakeTextChannel:
    def __init__(self, channel_id, guild):
        self.id = channel_id
        self.name = f"channel-{channel_id}"
        self.guild = guild
        self.topic = None

    def history(self, **_kwargs):
        async def _iter():
            return
            yield
        return _iter()


class FakeThread:
    def __init__(self, channel_id, *, parent, owner_id):
        self.id = channel_id
        self.name = "thread"
        self.parent = parent
        self.parent_id = parent.id
        self.guild = parent.guild
        self.owner_id = owner_id
        self.topic = None

    def history(self, **_kwargs):
        async def _iter():
            return
            yield
        return _iter()


class FakeDMChannel:
    pass


def _user(user_id, *, bot):
    return SimpleNamespace(id=user_id, bot=bot, display_name=f"user-{user_id}", name=f"user-{user_id}")


OWNER_USER = _user(OWNER, bot=False)
DEFAULT_USER = _user(DEFAULT_BOT, bot=True)
X_USER = _user(BOT_X, bot=True)
HUMAN_THREAD_OWNER = _user(43, bot=False)
GUILD = FakeGuild([OWNER_USER, DEFAULT_USER, X_USER, HUMAN_THREAD_OWNER])


@pytest.fixture(autouse=True)
def _discord_types(monkeypatch):
    monkeypatch.setattr(discord_platform.discord, "Thread", FakeThread, raising=False)
    monkeypatch.setattr(discord_platform.discord, "DMChannel", FakeDMChannel, raising=False)
    for var in (
        "DISCORD_REQUIRE_MENTION", "DISCORD_THREAD_REQUIRE_MENTION", "DISCORD_FREE_RESPONSE_CHANNELS",
        "DISCORD_FREE_RESPONSE_AUTO_THREAD", "DISCORD_AUTO_THREAD", "DISCORD_NO_THREAD_CHANNELS",
        "DISCORD_ALLOWED_CHANNELS", "DISCORD_IGNORED_CHANNELS", "DISCORD_HISTORY_BACKFILL",
        "DISCORD_ALLOW_BOTS", "DISCORD_IGNORE_NO_MENTION", "DISCORD_OWNER_THREAD_CHANNELS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DISCORD_HISTORY_BACKFILL", "false")


def _agent(self_user, *, free=(), project=(PROJECT_CHANNEL,), users=(OWNER_USER, DEFAULT_USER, X_USER)):
    """One agent's adapter, as the fleet runs them: mention required, also in threads."""
    extra = {"require_mention": True, "thread_require_mention": True, "allow_bots": "mentions",
             "free_response_channels": ",".join(str(channel) for channel in free)}
    if project is not None:
        extra["owner_thread_channels"] = [str(channel) for channel in project]
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake-token", extra=extra))
    known = {user.id: user for user in users}
    adapter._client = SimpleNamespace(user=self_user, get_user=known.get)
    adapter._is_allowed_user = lambda *_args, **_kwargs: True
    adapter._text_batch_delay_seconds = 0
    adapter._ready_event.set()
    adapter.handle_message = AsyncMock()
    return adapter


def _message(channel, *, author=OWNER_USER, mentions=(), msg_id=123):
    content = " ".join(f"<@{user.id}>" for user in mentions) + " what next?"

    async def create_thread(**_kwargs):
        return FakeThread(THREAD + 1, parent=channel, owner_id=author.id)

    return SimpleNamespace(
        id=msg_id, content=content.strip(), mentions=list(mentions), attachments=[], reference=None,
        created_at=datetime.now(UTC), channel=channel, author=author, guild=channel.guild,
        type=discord_platform.discord.MessageType.default, create_thread=create_thread,
    )


def _thread(owner_id, parent_id=PROJECT_CHANNEL):
    return FakeThread(THREAD, parent=FakeTextChannel(parent_id, GUILD), owner_id=owner_id)


def _top_level(channel_id=PROJECT_CHANNEL):
    return FakeTextChannel(channel_id, GUILD)


async def _live(adapter, message):
    await adapter._dispatch_discord_message(message)
    return adapter.handle_message.await_count == 1


async def _recovered(adapter, message):
    await adapter._dispatch_recovered_message(message, claim=True)
    return adapter.handle_message.await_count == 1


async def _both_agents(message_for, *, ingress=_live, **agent_kwargs):
    """(default agent answered, agent X answered) for the same message, each agent on its own gateway."""
    default_agent = _agent(DEFAULT_USER, free=(PROJECT_CHANNEL, OTHER_CHANNEL), **agent_kwargs)
    agent_x = _agent(X_USER, **agent_kwargs)
    return await ingress(default_agent, message_for()), await ingress(agent_x, message_for())


@pytest.mark.asyncio
async def test_unmentioned_owner_message_in_x_thread_goes_to_x_not_the_default_agent():
    assert await _both_agents(lambda: _message(_thread(BOT_X))) == (False, True)


@pytest.mark.asyncio
async def test_own_project_thread_needs_no_mention_after_a_restart():
    agent_x = _agent(X_USER)  # a fresh adapter: the participation tracker does not know the thread
    assert str(THREAD) not in agent_x._threads

    assert await _live(agent_x, _message(_thread(BOT_X))) is True


@pytest.mark.asyncio
async def test_own_project_thread_admits_a_message_that_mentions_a_person():
    # The admission gate drops a message that mentions only others outside a bot thread.
    agent_x = _agent(X_USER)

    assert await _live(agent_x, _message(_thread(BOT_X), mentions=[HUMAN_THREAD_OWNER])) is True


@pytest.mark.asyncio
async def test_mention_in_another_bots_project_thread_reaches_the_mentioned_agent():
    assert await _both_agents(lambda: _message(_thread(BOT_X), mentions=[DEFAULT_USER])) == (True, False)


@pytest.mark.asyncio
async def test_unmentioned_top_level_project_message_reaches_the_free_response_agent_only():
    assert await _both_agents(lambda: _message(_top_level())) == (True, False)


@pytest.mark.asyncio
async def test_top_level_mention_of_x_reaches_x_only_in_its_own_thread():
    default_agent = _agent(DEFAULT_USER, free=(PROJECT_CHANNEL,))
    agent_x = _agent(X_USER)

    answered = (await _live(default_agent, _message(_top_level(), mentions=[X_USER])),
                await _live(agent_x, _message(_top_level(), mentions=[X_USER])))

    assert answered == (False, True)
    assert agent_x.handle_message.await_args.args[0].source.chat_type == "thread"


@pytest.mark.asyncio
async def test_project_thread_with_an_uncached_owner_needs_a_mention(caplog):
    # The Server Members intent is off: after a restart the other agents' bot users are often not cached.
    caplog.set_level("DEBUG", logger="plugins.platforms.discord.adapter_owner_thread")
    uncached_bot = 777

    assert await _both_agents(lambda: _message(_thread(uncached_bot))) == (False, False)
    assert await _both_agents(lambda: _message(_thread(uncached_bot), mentions=[X_USER])) == (False, True)
    assert any(f"owner {uncached_bot} not cached" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_uncached_owner_writing_in_their_own_project_thread_keeps_the_base_gates():
    uncached_person = _user(778, bot=False)

    message_for = lambda: _message(_thread(uncached_person.id), author=uncached_person)

    assert await _both_agents(message_for) == (True, False)


@pytest.mark.asyncio
async def test_project_thread_a_person_opened_keeps_the_base_gates():
    assert await _both_agents(lambda: _message(_thread(HUMAN_THREAD_OWNER.id))) == (True, False)


@pytest.mark.asyncio
async def test_bot_author_in_own_project_thread_still_needs_a_mention():
    agent_x = _agent(X_USER)

    assert await _live(agent_x, _message(_thread(BOT_X), author=DEFAULT_USER)) is False


@pytest.mark.asyncio
async def test_thread_under_a_channel_that_is_not_a_project_channel_keeps_the_base_gates():
    message_for = lambda: _message(_thread(BOT_X, parent_id=OTHER_CHANNEL))

    assert await _both_agents(message_for) == (True, False)


@pytest.mark.asyncio
async def test_recovered_message_takes_the_same_decision():
    assert await _both_agents(lambda: _message(_thread(BOT_X)), ingress=_recovered) == (False, True)
    mentioned = lambda: _message(_thread(BOT_X), mentions=[DEFAULT_USER])
    assert await _both_agents(mentioned, ingress=_recovered) == (True, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("project", [None, []], ids=["unset", "empty"])
async def test_without_project_channels_the_base_gates_decide(project):
    assert await _both_agents(lambda: _message(_thread(BOT_X)), project=project) == (True, False)


def test_config_yaml_key_reaches_the_adapter_extra(monkeypatch):
    monkeypatch.setenv("DISCORD_OWNER_THREAD_CHANNELS", "")
    monkeypatch.delenv("DISCORD_OWNER_THREAD_CHANNELS")  # teardown removes what the bridge writes

    seeded = discord_platform._apply_yaml_config({}, {"owner_thread_channels": [PROJECT_CHANNEL, OTHER_CHANNEL]})

    assert seeded["owner_thread_channels"] == f"{PROJECT_CHANNEL},{OTHER_CHANNEL}"


def test_admission_takes_the_same_decision():
    # Admission runs before both dispatch paths and also sees a message that mentions only a person.
    default_agent = _agent(DEFAULT_USER, free=(PROJECT_CHANNEL,))
    agent_x = _agent(X_USER)
    to_person = _message(_thread(BOT_X), mentions=[HUMAN_THREAD_OWNER])

    assert default_agent._discord_message_admission(to_person, claim=False)[0] is False
    assert agent_x._discord_message_admission(to_person, claim=False)[0] is True
