"""The scheduler queues one normal turn on the same live messaging route."""

import asyncio
import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent.subagent_lifecycle import bind_subagent_parent
from approval import context, gate, schedule_card
from cron import jobs
from gateway.session_context import chat_agent, clear_session_vars, set_session_vars
from gateway.session_envelope import restore_native
from tests.gateway.test_automation_notification_category import _native_owner, _SOURCE
from tests.tools.cronjob_approval_support import _asking
from tools import cronjob_consent, terminal_tool
from tools.registry import registry


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["manual", "before_stop", "during_stop", "crash", "archived", "deleted", "disabled", "forum", "media", "reset", "compressed", "repeat"])
async def test_save_and_admit_to_same_thread(tmp_path, monkeypatch, when, caplog):
    runner, authority, adapter, source, meta = await _native_owner(
        tmp_path, monkeypatch, "input", dict(_SOURCE, chat_type="group", thread_id="9", parent_chat_id="8"))
    route, sid = meta["gateway_session_key"], meta["gateway_session_id"]
    rows = lambda: authority.persistence.admissions.list(session_id=sid, pending_only=False)
    first, = rows()
    event = restore_native(first.payload, runner)
    event._admission_id = first.admission_id
    event._starter = first.principal_id, first.request_id, route
    tokens = set_session_vars(platform="discord", chat_id=source.chat_id, thread_id=source.thread_id,
                              user_id=source.user_id, session_key=route, turn_event=event)
    agent = SimpleNamespace(_turn_user_request="Check later")
    cards = _asking(monkeypatch, "once" if when == "repeat" else "deny")
    schedule = "every 2h" if when == "repeat" else "in 30m"
    try:
        with chat_agent(agent), bind_subagent_parent(agent):
            result = json.loads(registry.dispatch("cronjob_manage", {
                "action": "create", "wake_me": True, "schedule": schedule, "prompt": "/stop"}))
        assert len(cards) == int(when == "repeat") and result["success"], result
        job = jobs.get_job(result["job_id"])
        from cron.reminders import dispatch, history
        due = datetime.fromisoformat(job["next_run_at"])
        clock = [due - timedelta(hours=1)]
        monkeypatch.setattr(jobs, "_hermes_now", lambda: clock[0])
        monkeypatch.setattr(dispatch, "now", lambda: clock[0])
        if when == "manual":
            assert json.loads(registry.dispatch("cronjob_manage", {"action": "run", "job_id": job["id"]}))["success"]
        adapter.gateway_runner = runner
        from tests.gateway.test_discord_archived_thread_status import FakeThread
        from plugins.platforms.discord import adapter as discord_adapter
        monkeypatch.setattr(discord_adapter.discord, "Thread", FakeThread)
        parent = SimpleNamespace(id=8, type={"forum": 15, "media": 16}.get(when, 0),
                                 send=AsyncMock(return_value=SimpleNamespace(id=10)), create_thread=AsyncMock())
        thread = FakeThread("9", archived=when in ("archived", "disabled", "forum", "media"),
                            locked=True, parent_id=8, parent=parent, edit=AsyncMock())
        adapter.config.extra["redirect_archived_thread_messages"] = when != "disabled"

        async def fetch(key):
            if key == 9 and when == "deleted":
                raise LookupError("deleted")
            return parent if key == 8 else thread

        monkeypatch.setattr(adapter, "_client", SimpleNamespace(fetch_channel=fetch,
                            get_channel=lambda key: parent if key == 8 else thread))
        assert job.get("wake_route") == route
        assert runner._session_key_for_source(runner._restored_source(runner.session_store.lookup_by_session_key(route))) == route
        loop = asyncio.get_running_loop()
        from cron.scheduler import tick
        async def run():
            await asyncio.to_thread(tick, adapters=runner.adapters, loop=loop)

        if when in ("before_stop", "during_stop"):
            clock[0] = due + timedelta(seconds=1 if when == "before_stop" else -1)
            runner._draining = True
            await run()
            assert len(rows()) == 1
            runner._draining = False
        if when != "manual":
            clock[0] = due + timedelta(days=3)
        if when == "reset":
            sid = runner.session_store.reset_session(route).session_id
        if when == "compressed":
            from persistence.conversation.lineage import CompressionChild
            from persistence.conversation.messages import NewMessage
            from tests.fixtures.storage_seed import seed_messages
            seed_messages(authority.persistence, sid, {"role": "user", "content": "Check"})
            authority.persistence.lineage.publish_compression_child(
                sid, CompressionChild(session_id=sid + "-tip", source="discord"),
                [NewMessage.from_live({"role": "user", "content": "summary"})], require_compression_lease=False)
            assert runner.session_store.advance_compression_session(route, sid, sid + "-tip") is not None
        if when == "crash":
            with monkeypatch.context() as scoped:
                def crash(*args, **kwargs):
                    raise OSError("simulated stop before bookkeeping")
                scoped.setattr(history, "finish", crash)
                await run()
            assert len(rows()) == 2 and jobs.get_job(job["id"])["enabled"]
            clock[0] += timedelta(days=1)
        if when in ("deleted", "disabled", "forum", "media"):
            await run()
            assert len(rows()) == 1 and not parent.send.called
            clock[0] += timedelta(minutes=61)
            await run()
            await run()
            assert len(rows()) == 1
            thread.send.assert_not_awaited()
            thread.edit.assert_not_awaited()
            parent.create_thread.assert_not_awaited()
            if when in ("forum", "media"):
                parent.send.assert_not_awaited()
                assert "failed without a writable parent" in caplog.text
            else:
                parent.send.assert_awaited_once()
                assert "/stop" in parent.send.await_args.kwargs["content"]
            row = history.records()[job["id"]]
            assert row["result"] == "failed" and row["text"] == "/stop"
            return
        await run()
        clock[0] += timedelta(days=7)
        await run()
        if when == "repeat":
            assert len(rows()) == 3 and rows()[1].request_id != rows()[2].request_id
            return
        if when == "reset":
            queued, = rows()
        else:
            human, queued = rows()
            assert human.admission_id == first.admission_id
        if when == "archived":
            assert (await adapter.send("9", "result", metadata={"thread_id": "9"})).success
            assert parent.send.await_args.kwargs["content"].startswith("<#9>")
            thread.send.assert_not_awaited()
            thread.edit.assert_not_awaited()
        wake = restore_native(queued.payload, runner)
        assert queued.status == "queued" and queued.principal_id == "automation:" + route
        assert wake.internal and not wake.is_command() and wake.turn_origin() == "self_reminder"
        assert wake.source.thread_id == "9" and "/stop" in wake.text and job["created_at"] in wake.text
        if when != "manual":
            assert "259200 seconds late" in wake.text
        assert history.records()[job["id"]]["result"] == "fired"
        clear_session_vars(tokens)
        tokens = set_session_vars(platform="discord", session_key=route, turn_event=wake)
        with bind_subagent_parent(agent):
            assert cronjob_consent.turn_user_request() is None
            assert not context._is_unattended_turn_approval_context()
            assert schedule_card.schedule_card_skip_reason(live=True) is None
            assert not gate.check_dangerous_command("rm -rf /tmp/stuff", "local")["approved"]
            assert len(cards) == 1
        assert jobs.get_job(job["id"])["state"] == "completed"
    finally:
        terminal_tool.set_approval_callback(None)
        clear_session_vars(tokens)
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize("due_before_stop", [True, False])
async def test_successor_fires_late_once(monkeypatch, due_before_stop):
    from cron.reminders import dispatch
    from cron.scheduler import tick
    from gateway.platforms.event import MessageEvent
    from gateway.run_runtime import recover_profile_native_sessions, settle_gateway_runtime
    from gateway.session import build_session_context
    from tests.gateway.test_wake_admitted_before_drain_authority import admissions, authority_route
    from tests.waiting import async_wait_until

    executed, saved = [], []
    runner, adapter, _, source = await authority_route(monkeypatch, "first", executed)
    original = runner._handle_message_with_agent

    async def turn(event, source, quick_key, run_generation):
        entry = runner.session_store.lookup_by_session_key(quick_key)
        session = build_session_context(source, runner.config, entry, event)
        agent = object()
        with runner._session_env_scope(session), chat_agent(agent), bind_subagent_parent(agent):
            saved.append(json.loads(registry.dispatch("cronjob_manage", {
                "action": "create", "wake_me": True, "schedule": "in 30m", "prompt": "Check later"})))
        return await original(event, source, quick_key, run_generation)

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    cards = _asking(monkeypatch, "deny")
    await adapter.handle_message(MessageEvent(text="A", source=source, message_id="A"))
    await async_wait_until(lambda: bool(executed), timeout=15, what="the inbound turn")
    assert not cards and saved[0].get("saved_without_card"), saved
    due = datetime.fromisoformat(saved[0]["next_run_at"])
    clock = [due + timedelta(seconds=1 if due_before_stop else -1)]
    monkeypatch.setattr(jobs, "_hermes_now", lambda: clock[0])
    monkeypatch.setattr(dispatch, "now", lambda: clock[0])
    runner._draining = True
    loop = asyncio.get_running_loop()
    await asyncio.to_thread(tick, adapters=runner.adapters, loop=loop, can_dispatch=lambda: False)
    await settle_gateway_runtime(runner)
    clock[0] = due + timedelta(days=2)
    successor, _, owner, _ = await authority_route(monkeypatch, "next", executed)
    try:
        await recover_profile_native_sessions(successor, owner)
        for _ in range(2):
            await asyncio.to_thread(tick, adapters=successor.adapters, loop=loop)
        await async_wait_until(lambda: admissions(successor, owner, source)[-1] == ("automation", "terminal", "completed"),
                               timeout=15, what="the successor to execute the reminder")
        assert len(executed) == 2 and executed[1][0] == "next" and "172800 seconds late" in executed[1][1]
    finally:
        terminal_tool.set_approval_callback(None)
        await settle_gateway_runtime(successor)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["command", "schedule"])
@pytest.mark.parametrize("private", [False, True])
async def test_parent_card_keeps_thread_authorization_and_request(monkeypatch, kind, private):
    from approval.gateway_wait import _ApprovalEntry
    from gateway.platforms.base_exec_approval import with_approval_kind
    from tests.gateway.test_discord_archived_thread_status import FakeThread
    from plugins.platforms.discord import adapter as discord_adapter
    from gateway.config import PlatformConfig
    monkeypatch.setattr(discord_adapter.discord, "Thread", FakeThread)
    adapter = discord_adapter.DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    message = SimpleNamespace(id=11, edit=AsyncMock(), embeds=[])
    parent = SimpleNamespace(id=8, send=AsyncMock(return_value=message))
    thread = FakeThread("9", archived=True, parent_id=8, parent=parent)
    thread.is_private = lambda: private
    thread.fetch_member = AsyncMock(side_effect=lambda uid: SimpleNamespace(id=42) if uid == 42 else None)
    adapter._client = SimpleNamespace(get_channel=lambda key: thread, fetch_channel=AsyncMock(return_value=thread))
    monkeypatch.setattr(adapter, "_current_gate_sets", lambda: ({"42", "43"}, set()))
    monkeypatch.setattr(adapter, "_is_sender_authorized",
                        lambda user, chat_type, chat_id, thread_id: private or user == "42" or thread_id != "9")
    entry = _ApprovalEntry({"request_id": "request", "command": "ls", "kind": kind})
    monkeypatch.setitem(gate._gateway_queues, "route", [entry])
    result = await with_approval_kind(kind, adapter.send_exec_approval(
        chat_id="9", command="ls", session_key="route", request_id="request", metadata={"thread_id": "9"}))
    assert result.success, result.error
    thread.send.assert_not_awaited()
    kwargs = parent.send.await_args.kwargs
    message.embeds = [kwargs["embed"]]
    view = kwargs["view"]
    assert view._message is message
    click = SimpleNamespace(message=message, channel_id=8, channel=parent, guild=object(),
                            user=SimpleNamespace(id=43, display_name="member"),
                            response=SimpleNamespace(send_message=AsyncMock(), edit_message=AsyncMock()))
    await view._resolve(click, "once", 2, "platform.discord.approval.resolved_once")
    assert entry.result != "once"
    click.user.id = 42
    await view._resolve(click, "once", 2, "platform.discord.approval.resolved_once")
    assert entry.result == "once"
    click.response.edit_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_archive_while_queued_with_redirect_off(monkeypatch):
    from gateway.config import PlatformConfig
    from gateway.platforms.event import MessageEvent
    from tests.gateway.test_discord_archived_thread_status import FakeThread
    from plugins.platforms.discord import adapter as discord_adapter
    monkeypatch.setattr(discord_adapter.discord, "Thread", FakeThread)
    adapter = discord_adapter.DiscordAdapter(PlatformConfig(enabled=True, token="***",
        extra={"redirect_archived_thread_messages": False}))
    cached = FakeThread("9", archived=False)
    current = FakeThread("9", archived=True)
    adapter._client = SimpleNamespace(get_channel=lambda key: cached, fetch_channel=AsyncMock(return_value=current))
    event = MessageEvent(text="Reminder", source=adapter.build_source(chat_id="9", chat_type="thread", thread_id="9"))
    event.set_turn_origin("self_reminder")
    from gateway.session_ingress import _adapter_turn
    with _adapter_turn(adapter, event):
        result = await adapter.send("9", "reply")
        cached.send.assert_not_awaited()
        current.send.assert_not_awaited()
        assert not result.success


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["unknown", "refused"])
async def test_archived_prompt_fails_closed(monkeypatch, failure):
    from gateway.config import PlatformConfig
    from gateway.relay.egress import declined_send
    from tests.gateway.test_discord_archived_thread_status import FakeThread
    from plugins.platforms.discord import adapter as discord_adapter
    monkeypatch.setattr(discord_adapter.discord, "Thread", FakeThread)
    adapter = discord_adapter.DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    parent = SimpleNamespace(id=8, send=AsyncMock(side_effect=PermissionError()))
    thread = FakeThread("9", archived=None if failure == "unknown" else True, parent=parent, parent_id=8)
    adapter._client = SimpleNamespace(get_channel=lambda key: thread, fetch_channel=AsyncMock(return_value=thread))
    result = await adapter.send_clarify("9", "Proceed?", ["Yes"], "question", "route")
    assert declined_send(result)
    thread.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_incidental_writes_skip_closed_thread(monkeypatch):
    from gateway.config import PlatformConfig
    from gateway.platforms.event import MessageEvent
    from tests.gateway.test_discord_archived_thread_status import FakeThread
    from plugins.platforms.discord import adapter as discord_adapter
    monkeypatch.setattr(discord_adapter.discord, "Thread", FakeThread)
    adapter = discord_adapter.DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    parent = SimpleNamespace(id=8, send=AsyncMock(return_value=SimpleNamespace(id=10)))
    thread = FakeThread("9", archived=True, parent_id=8, parent=parent, edit=AsyncMock())
    adapter._client = SimpleNamespace(get_channel=lambda key: thread, fetch_channel=AsyncMock(return_value=thread),
                                      http=SimpleNamespace(request=AsyncMock()))
    event = MessageEvent(text="Reminder", source=adapter.build_source(chat_id="9", chat_type="thread", thread_id="9"),
                         raw_message=SimpleNamespace(add_reaction=AsyncMock()))
    event.set_turn_origin("self_reminder")
    assert await adapter._reaction_target(event) is None
    await adapter.send_typing("9")
    await asyncio.wait_for(adapter._typing_tasks["9"], timeout=2)
    adapter._client.http.request.assert_not_awaited()
    assert not await adapter.rename_thread("9", "New title")
    assert not (await adapter.edit_message("9", "1", "update")).success
    assert (await adapter.send("9", "working", metadata={"non_conversational": True})).success
    parent.send.assert_not_awaited()
    assert (await adapter.send_clarify("9", "Proceed?", ["Yes"], "question", "route")).success
    parent.send.assert_awaited_once()
    thread.send.assert_not_awaited()
    thread.edit.assert_not_awaited()


@pytest.mark.asyncio
async def test_live_human_prompt_keeps_exception(monkeypatch):
    from gateway.config import PlatformConfig
    from gateway.platforms.event import MessageEvent
    from gateway.session_ingress import _adapter_turn
    from plugins.platforms.discord.archived_redirect import LiveReplyTrigger
    from tests.gateway.test_discord_archived_thread_status import FakeThread
    from plugins.platforms.discord import adapter as discord_adapter
    monkeypatch.setattr(discord_adapter.discord, "Thread", FakeThread)
    adapter = discord_adapter.DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    sent = datetime.now().astimezone()
    thread = FakeThread("9", archived=True, archive_timestamp=sent - timedelta(minutes=1))
    adapter._client = SimpleNamespace(get_channel=lambda key: thread, fetch_channel=AsyncMock(return_value=thread))
    source = adapter.build_source(chat_id="9", chat_type="thread", thread_id="9", user_id="42")
    event = MessageEvent(text="Help", source=source, message_id="11", timestamp=sent)
    event.reply_trigger = LiveReplyTrigger(adapter, "11", "9", "42", sent)
    with _adapter_turn(adapter, event):
        assert (await adapter.send_clarify("9", "Proceed?", ["Yes"], "question", "route")).success
    thread.send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason,state", [
    ("session", "open"), ("authority", "open"), ("refusal", "open"),
    ("input", "open"), ("timeout", "open"), ("exception", "open"),
    ("session", "archived"), ("session", "disabled"), ("session", "deleted"),
    ("timeout", "unreadable"), ("session", "forum"), ("session", "media"),
    ("approved", "forum"), ("missing", "media"), ("bookkeeping", "open"), ("storage", "open"),
    ("session", "unknown"), ("authority", "legacy"),
])
async def test_refusal_notice_uses_current_thread(tmp_path, monkeypatch, caplog, reason, state):
    from unittest.mock import Mock
    from cron.reminders import dispatch, history
    from persistence.core.errors import AuthorityRefusal
    from plugins.platforms.discord import adapter as discord_adapter
    from tests.gateway.test_discord_archived_thread_status import FakeThread

    runner, authority, adapter, source, meta = await _native_owner(
        tmp_path, monkeypatch, "input", dict(_SOURCE, chat_type="thread", chat_id="9", thread_id="9",
                                            parent_chat_id=None if state == "unknown" else "8"))
    route = meta["gateway_session_key"]
    row, = authority.persistence.admissions.list(session_id=meta["gateway_session_id"], pending_only=False)
    event = restore_native(row.payload, runner)
    event._admission_id = row.admission_id
    event._starter = row.principal_id, row.request_id, route
    tokens = set_session_vars(platform="discord", chat_id="9", thread_id="9", user_id=source.user_id,
                              session_key=route, turn_event=event)
    try:
        if reason == "approved":
            monkeypatch.setattr(history, "reserve", lambda job: False)
        cards = _asking(monkeypatch, "once" if reason == "approved" else "deny")
        agent = object()
        with chat_agent(agent), bind_subagent_parent(agent):
            result = json.loads(registry.dispatch("cronjob_manage", {
                "action": "create", "wake_me": True, "schedule": "in 30m", "prompt": "Check the build",
                "parent_chat_id": "77", "notice_parent": "77"}))
        assert bool(cards) == (reason == "approved") and result["success"], result
        if reason == "missing":
            history.path().unlink()
        job = jobs.get_job(result["job_id"])
        clock = [datetime.fromisoformat(job["next_run_at"])]
        monkeypatch.setattr(dispatch, "now", lambda: clock[0])
        monkeypatch.setattr(jobs, "_hermes_now", lambda: clock[0])
        adapter.gateway_runner = runner
        monkeypatch.setattr(discord_adapter.discord, "Thread", FakeThread)
        parent = SimpleNamespace(id=8, type={"forum": 15, "media": 16}.get(state, 0),
                                 send=AsyncMock(return_value=SimpleNamespace(id=10)), create_thread=AsyncMock())
        thread = FakeThread("9", archived=False, parent_id=8, parent=parent, edit=AsyncMock())
        adapter.config.extra["redirect_archived_thread_messages"] = state != "disabled"

        async def fetch(key):
            if key == 8:
                return parent
            assert key == 9
            if state in ("deleted", "legacy", "unknown"):
                raise LookupError("deleted")
            if state == "unreadable":
                raise PermissionError()
            return thread

        adapter._client = SimpleNamespace(fetch_channel=fetch, get_channel=lambda key: parent if key == 8 else thread)
        if state == "legacy":
            jobs.update_job(job["id"], {"origin": {k: v for k, v in job["origin"].items() if k != "parent_chat_id"}})
        if reason in ("session", "approved", "missing", "bookkeeping"):
            monkeypatch.setattr(runner.session_store, "lookup_by_session_key", lambda key: None)
        elif reason == "authority":
            monkeypatch.setattr(dispatch, "active_authority", lambda runner: None)
        elif reason in ("timeout", "exception"):
            error = TimeoutError() if reason == "timeout" else RuntimeError("stopped")
            monkeypatch.setattr(dispatch, "admit", AsyncMock(side_effect=error))
        else:
            error = AuthorityRefusal("queue_full") if reason == "refusal" else None
            monkeypatch.setattr(dispatch, "admit_route_wake", AsyncMock(side_effect=error, return_value=False))
        loop = asyncio.get_running_loop()
        await asyncio.to_thread(dispatch.fire, job, runner.adapters, loop)
        assert not thread.send.called and not parent.send.called
        thread.archived = state in ("archived", "disabled", "forum", "media")
        clock[0] += timedelta(hours=2)
        if reason == "storage":
            with monkeypatch.context() as patch:
                patch.setattr(history, "write", Mock(side_effect=OSError()))
                await asyncio.to_thread(dispatch.fire, job, runner.adapters, loop)
            thread.send.assert_not_awaited()
        if reason == "bookkeeping":
            with monkeypatch.context() as patch:
                patch.setattr(jobs, "mark_job_run", Mock(side_effect=OSError()))
                await asyncio.to_thread(dispatch.fire, job, runner.adapters, loop)
        for _ in range(2):
            await asyncio.to_thread(dispatch.fire, job, runner.adapters, loop)
        thread.edit.assert_not_awaited()
        parent.create_thread.assert_not_awaited()
        if state in ("unknown", "forum", "media"):
            assert not parent.send.called and not thread.send.called
            assert "failed without a writable parent" in caplog.text
        else:
            expected, other = (thread, parent) if state == "open" else (parent, thread)
            expected.send.assert_awaited_once()
            other.send.assert_not_awaited()
            text = expected.send.await_args.kwargs["content"]
            assert "Check the build" in text
            if state == "archived":
                assert text.startswith("<#9>")
        record = history.records()[job["id"]]
        assert record["result"] == "failed" and record["text"] == "Check the build"
    finally:
        terminal_tool.set_approval_callback(None)
        clear_session_vars(tokens)
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_reopened_human_thread_types_and_edits(monkeypatch):
    from gateway.config import PlatformConfig
    from plugins.platforms.discord import adapter as discord_adapter
    from tests.gateway.test_discord_archived_thread_status import FakeThread
    monkeypatch.setattr(discord_adapter.discord, "Thread", FakeThread)
    adapter = discord_adapter.DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    message = SimpleNamespace(edit=AsyncMock())
    stale = FakeThread("9", archived=True, get_partial_message=lambda key: message)
    live = FakeThread("9", archived=False)
    started = asyncio.Event()
    adapter._client = SimpleNamespace(get_channel=lambda key: stale, fetch_channel=AsyncMock(return_value=live),
                                      http=SimpleNamespace(request=AsyncMock(side_effect=lambda route: started.set())))
    await adapter.send_typing("9")
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        assert (await adapter.edit_message("9", "1", "stream")).success
        message.edit.assert_awaited_once_with(content="stream")
    finally:
        await adapter.stop_typing("9")
