"""Regression tests for Discord Gateway WebSocket liveness.

A Discord REST response and the Gateway WebSocket are independent transports.
A half-closed Gateway socket can leave ``Bot.start()`` alive while REST still
returns 200, so health must come from the active WebSocket's ready/open/ACK and
heartbeat-latency state rather than ``fetch_user()``.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

# Re-use the shared discord-stub bootstrap and FakeBot from the connect
# test module so this file doesn't duplicate the (large) mock surface.
from tests.gateway.test_discord_connect import (
    FakeBot,
    _ensure_discord_mock,
)

_ensure_discord_mock()

import plugins.platforms.discord.adapter as discord_platform
from gateway.config import Platform, PlatformConfig, load_gateway_config
from plugins.platforms.discord.adapter import DiscordAdapter


class _LiveBot(FakeBot):
    """A FakeBot whose ``start()`` stays pending like a real discord.py client.

    The default ``FakeBot.start()`` returns immediately, which would let the
    bot-task done callback fire and set a spurious fatal error.  Real clients
    keep ``start()`` running for the life of the connection; this models that
    so the liveness probe is the only thing that can trip a fatal error.
    """

    def __init__(self, *, intents, proxy=None, allowed_mentions=None, **_):
        super().__init__(intents=intents, allowed_mentions=allowed_mentions)
        self._never = asyncio.Event()
        self._closed = False
        self._gateway_ready = True
        self.latency = 0.05
        self.ws = _FakeWebSocket()

    def is_ready(self):
        return self._gateway_ready

    async def start(self, token):
        if "on_ready" in self._events:
            await self._events["on_ready"]()
        # Stay alive until close() is called — mirrors a real client.
        await self._never.wait()

    def is_closed(self):
        return self._closed

    async def close(self):
        self._closed = True
        self._never.set()


class _FakeKeepAlive:
    def __init__(self, *, ack_age: float = 0.0):
        self._last_ack = time.perf_counter() - ack_age


class _FakeWebSocket:
    def __init__(self, *, open: bool = True, ack_age: float = 0.0):
        self.open = open
        self._keep_alive = _FakeKeepAlive(ack_age=ack_age)


def _set_websocket_health(
    bot: _LiveBot,
    *,
    ready: bool = True,
    socket_open: bool = True,
    latency: float = 0.05,
    ack_age: float = 0.0,
) -> None:
    bot._gateway_ready = ready
    bot.latency = latency
    bot.ws = _FakeWebSocket(open=socket_open, ack_age=ack_age)


def _make_adapter(
    monkeypatch,
    *,
    interval=0.01,
    threshold=1,
    max_ack_age=1.0,
    max_latency=1.0,
    max_event_silence: float | None = None,
) -> DiscordAdapter:
    monkeypatch.setenv("HERMES_DISCORD_LIVENESS_INTERVAL_SECONDS", str(interval))
    monkeypatch.setenv("HERMES_DISCORD_LIVENESS_FAILURE_THRESHOLD", str(threshold))
    extra = {
        "websocket_heartbeat_ack_max_age_seconds": max_ack_age,
        "websocket_max_latency_seconds": max_latency,
    }
    # Only the event-silence tests pin this knob; everyone else keeps the adapter default.
    if max_event_silence is not None:
        extra["websocket_event_max_silence_seconds"] = max_event_silence
    return DiscordAdapter(PlatformConfig(enabled=True, token="test-token", extra=extra))


class _BrokenWebSocket:
    @property
    def open(self):
        raise RuntimeError("socket state unavailable")


@pytest.mark.parametrize(
    ("key", "attribute", "raw"),
    [
        ("websocket_liveness_interval_seconds", "_liveness_interval_seconds", "nan"),
        ("websocket_heartbeat_ack_max_age_seconds", "_heartbeat_ack_max_age_seconds", "inf"),
        ("websocket_max_latency_seconds", "_max_latency_seconds", "-inf"),
        ("websocket_max_latency_seconds", "_max_latency_seconds", True),
        ("websocket_max_latency_seconds", "_max_latency_seconds", "15s"),
        ("websocket_liveness_failure_threshold", "_liveness_failure_threshold", 2.5),
        ("websocket_liveness_failure_threshold", "_liveness_failure_threshold", float("inf")),
    ],
)
def test_nonfinite_liveness_config_disables_that_probe_dimension(monkeypatch, key, attribute, raw):
    adapter = DiscordAdapter(
        PlatformConfig(enabled=True, token="test-token", extra={key: raw})
    )

    assert getattr(adapter, attribute) == 0.0


def test_unusable_liveness_config_warns_instead_of_disabling_silently(caplog):
    """A knob value that can't be used must not disable the probe without a trace (#109521).

    Pre-fix, ``websocket_liveness_interval_seconds: 15s`` mapped to 0.0 with no log line —
    the watchdog was off and the only visible symptom was hours of Discord silence.
    """
    with caplog.at_level("WARNING", logger="plugins.platforms.discord.adapter"):
        adapter = DiscordAdapter(
            PlatformConfig(
                enabled=True,
                token="test-token",
                extra={
                    "websocket_liveness_interval_seconds": "15s",
                    "websocket_max_latency_seconds": True,
                    "websocket_liveness_failure_threshold": -1,
                    "websocket_heartbeat_ack_max_age_seconds": "nan",
                },
            )
        )

    assert adapter._liveness_interval_seconds == 0.0
    assert adapter._max_latency_seconds == 0.0
    assert adapter._liveness_failure_threshold == 0
    assert adapter._heartbeat_ack_max_age_seconds == 0.0
    warned = [r.getMessage() for r in caplog.records if "liveness knob" in r.getMessage()]
    assert len(warned) == 4


def test_explicit_zero_liveness_knob_disables_without_warning(caplog):
    """``0`` is the documented opt-out, not a config error: no warning."""
    with caplog.at_level("WARNING", logger="plugins.platforms.discord.adapter"):
        adapter = DiscordAdapter(
            PlatformConfig(
                enabled=True,
                token="test-token",
                extra={
                    "websocket_liveness_interval_seconds": 0,
                    "websocket_max_latency_seconds": "0",
                    "websocket_liveness_failure_threshold": 0,
                },
            )
        )

    assert adapter._liveness_interval_seconds == 0.0
    assert adapter._max_latency_seconds == 0.0
    assert adapter._liveness_failure_threshold == 0
    assert not [r for r in caplog.records if "liveness knob" in r.getMessage()]


def test_default_liveness_bounds_trigger_timed_recovery(monkeypatch):
    for key in (
        "HERMES_DISCORD_LIVENESS_INTERVAL_SECONDS",
        "HERMES_DISCORD_LIVENESS_FAILURE_THRESHOLD",
    ):
        monkeypatch.delenv(key, raising=False)

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="test-token"))

    assert adapter._liveness_interval_seconds > 0
    assert adapter._liveness_failure_threshold > 0
    assert adapter._heartbeat_ack_max_age_seconds > 0
    assert adapter._max_latency_seconds > 0


def test_platform_config_extra_overrides_process_liveness_bridge(monkeypatch):
    monkeypatch.setenv("HERMES_DISCORD_LIVENESS_INTERVAL_SECONDS", "99")
    monkeypatch.setenv("HERMES_DISCORD_LIVENESS_FAILURE_THRESHOLD", "9")

    adapter = DiscordAdapter(
        PlatformConfig(
            enabled=True,
            token="test-token",
            extra={
                "websocket_liveness_interval_seconds": 7,
                "websocket_liveness_failure_threshold": 2,
                "websocket_heartbeat_ack_max_age_seconds": 45,
                "websocket_max_latency_seconds": 12,
            },
        )
    )

    assert adapter._liveness_interval_seconds == 7
    assert adapter._liveness_failure_threshold == 2
    assert adapter._heartbeat_ack_max_age_seconds == 45
    assert adapter._max_latency_seconds == 12


def _live_bot_factory():
    """Stand-in for ``commands.Bot`` that yields a ``_LiveBot`` with a stubbed ``fetch_user``."""

    def factory(**kwargs):
        bot = _LiveBot(intents=kwargs["intents"], allowed_mentions=kwargs.get("allowed_mentions"))
        bot.fetch_user = AsyncMock()
        return bot

    return factory


async def _connect(adapter: DiscordAdapter, monkeypatch, bot_factory):
    monkeypatch.setattr(
        "gateway.status.acquire_scoped_lock",
        lambda scope, identity, metadata=None: (True, None),
    )
    monkeypatch.setattr("gateway.status_scoped_locks.release_scoped_lock", lambda scope, identity: None)
    intents = SimpleNamespace(
        message_content=False, dm_messages=False, guild_messages=False,
        members=False, voice_states=False,
    )
    monkeypatch.setattr(discord_platform.Intents, "default", lambda: intents)
    monkeypatch.setattr(discord_platform.commands, "Bot", bot_factory)
    monkeypatch.setattr(adapter, "_resolve_allowed_usernames", AsyncMock())
    assert await adapter.connect() is True


async def _wait_until(predicate, message: str, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            pytest.fail(message)
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_liveness_close_timeout_aborts_aiohttp_transport_before_fatal_notification(
    monkeypatch,
):
    """A close handshake timeout must abort the stale socket before reconnect."""
    adapter = _make_adapter(monkeypatch, interval=60, threshold=1, max_ack_age=1.0)
    handler = AsyncMock()
    adapter.set_fatal_error_handler(handler)

    close_started = asyncio.Event()
    release_close = asyncio.Event()

    async def hanging_close():
        close_started.set()
        while not release_close.is_set():
            try:
                await release_close.wait()
            except asyncio.CancelledError:
                # Model a close path that catches cancellation while unwinding.
                continue

    transport = Mock()
    replacement_transport = Mock()
    aiohttp_socket = SimpleNamespace(
        close=hanging_close,
        # aiohttp clears response.connection while cancellation unwinds close(),
        # but its WebSocket writer still owns the underlying transport.
        _response=SimpleNamespace(connection=None),
        _conn=None,
        _writer=SimpleNamespace(transport=transport),
    )
    gateway_websocket = SimpleNamespace(socket=aiohttp_socket)
    replacement_websocket = SimpleNamespace(
        socket=SimpleNamespace(
            _response=SimpleNamespace(connection=None),
            _conn=None,
            _writer=SimpleNamespace(transport=replacement_transport),
        )
    )

    class _StickyCloseClient:
        def __init__(self):
            self.ws = gateway_websocket
            self._closing_task = None
            self.close_attempts = 0

        async def close(self):
            if self._closing_task is not None:
                return await self._closing_task

            async def _close():
                self.close_attempts += 1
                if self.close_attempts == 1:
                    # The library may publish a replacement WebSocket while the
                    # old close handshake is still stuck. Recovery must never
                    # abort the replacement transport.
                    self.ws = replacement_websocket
                    await hanging_close()

            self._closing_task = asyncio.create_task(_close())
            return await self._closing_task

    client = _StickyCloseClient()

    adapter._set_fatal_error(
        "discord_websocket_health_stale",
        "Discord Gateway WebSocket health check failed: socket_closed",
        retryable=True,
    )
    notify_task = asyncio.create_task(adapter._notify_liveness_fatal_error(client))

    await asyncio.wait_for(close_started.wait(), timeout=0.5)
    done, _pending = await asyncio.wait({notify_task}, timeout=1.5)
    finished_within_bound = notify_task in done
    release_close.set()
    if not notify_task.done():
        await asyncio.wait_for(notify_task, timeout=0.5)

    assert finished_within_bound is True
    transport.abort.assert_called_once_with()
    replacement_transport.abort.assert_not_called()
    handler.assert_awaited_once()
    assert client._closing_task is None
    await client.close()
    assert client.close_attempts == 2


@pytest.mark.asyncio
async def test_disconnect_cancels_liveness_task(monkeypatch):
    """``disconnect()`` must cancel the probe so the gateway can shut down
    cleanly without leaking a background task."""
    adapter = _make_adapter(monkeypatch, interval=60, threshold=3)

    await _connect(adapter, monkeypatch, _live_bot_factory())
    task = adapter._liveness_task
    assert task is not None and not task.done()

    await adapter.disconnect()
    assert task.done()
    assert adapter._liveness_task is None


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["socket_closed", "client_closed"])
async def test_closed_transport_first_strike_forces_reconnect(monkeypatch, caplog, reason):
    """A closed client or a socket with grace disabled must reconnect on strike 1 (#118487).

    Pre-fix, the first ``socket_closed`` strike logged ``1/2`` and waited for a
    confirming strike that never came: discord.py swaps in a fresh socket while
    resuming, the next transport-side sample reads healthy, and the counter
    silently resets while a resumed-but-deaf session stays event-starved until
    the multi-hour event-silence default elapses.
    """
    adapter = _make_adapter(monkeypatch, interval=0.01, threshold=2)
    if reason == "socket_closed":
        adapter.config.extra["websocket_resume_grace_seconds"] = 0
        adapter = DiscordAdapter(adapter.config)
    handler = AsyncMock()
    adapter.set_fatal_error_handler(handler)

    calls = 0

    def _probe(client):
        nonlocal calls
        calls += 1
        return False, reason

    monkeypatch.setattr(adapter, "_read_websocket_health", _probe)

    with caplog.at_level("INFO", logger="plugins.platforms.discord.adapter"):
        await _connect(adapter, monkeypatch, _live_bot_factory())
        await _wait_until(
            lambda: handler.called,
            f"fatal handler not called after first {reason} strike",
        )

    assert calls == 1, f"first {reason} strike must escalate without a confirming strike"
    assert adapter._disconnecting is True
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert any("forcing reconnect" in m and reason in m for m in errors)

    await adapter.disconnect()


@pytest.mark.asyncio
async def test_recovery_after_unhealthy_streak_is_logged(monkeypatch, caplog):
    """A counter reset must leave a trace (#118487).

    Pre-fix, ``failures = 0`` on a healthy sample was silent, so an incident log
    showing one strike and then nothing was indistinguishable between "probe
    turned healthy again" and "probe task died".
    """
    adapter = _make_adapter(monkeypatch, interval=0.01, threshold=3)
    handler = AsyncMock()
    adapter.set_fatal_error_handler(handler)

    calls = 0

    def _probe(client):
        nonlocal calls
        calls += 1
        # One soft unhealthy sample, then healthy forever: far below the threshold.
        return (False, "ack_stale") if calls == 1 else (True, "healthy")

    monkeypatch.setattr(adapter, "_read_websocket_health", _probe)

    with caplog.at_level("INFO", logger="plugins.platforms.discord.adapter"):
        await _connect(adapter, monkeypatch, _live_bot_factory())
        await _wait_until(
            lambda: any(
                "healthy again after 1 unhealthy sample" in r.getMessage()
                for r in caplog.records
            ),
            "counter reset after an unhealthy streak was never logged",
        )

    handler.assert_not_called()

    await adapter.disconnect()


@pytest.mark.asyncio
async def test_probe_exit_after_mark_disconnected_is_logged_at_info(monkeypatch, caplog):
    """The probe must say why it stopped, even on a benign exit (#118487, #118504).

    Reached through a *production* setter (``_mark_disconnected`` flips
    ``_running``) rather than by poking adapter internals, so this pins the
    unconditional INFO log at the loop's exit guard.
    """
    adapter = _make_adapter(monkeypatch, interval=0.01, threshold=3)
    handler = AsyncMock()
    adapter.set_fatal_error_handler(handler)

    samples = 0

    def _probe(client):
        nonlocal samples
        samples += 1
        return True, "healthy"

    monkeypatch.setattr(adapter, "_read_websocket_health", _probe)

    with caplog.at_level("INFO", logger="plugins.platforms.discord.adapter"):
        await _connect(adapter, monkeypatch, _live_bot_factory())
        task = adapter._liveness_task
        assert task is not None
        await _wait_until(lambda: samples >= 1, "probe never took a sample")

        adapter._mark_disconnected()
        await _wait_until(task.done, "probe did not exit after _mark_disconnected()")

    assert not task.cancelled()
    exits = [
        r for r in caplog.records
        if "probe exiting (running=False" in r.getMessage()
    ]
    assert len(exits) == 1
    assert exits[0].levelname == "INFO"
    handler.assert_not_called()

    await adapter.disconnect()


class _ProbeClock:
    """Advance only the adapter's sample timer, leaving the bot task on asyncio."""

    def __init__(self, monkeypatch):
        self.now = time.perf_counter()
        self.delays = []
        self.wake = asyncio.Event()
        module = SimpleNamespace(**vars(asyncio))
        module.sleep = self.sleep
        monkeypatch.setattr(discord_platform, "asyncio", module)
        monkeypatch.setattr(discord_platform, "time", Mock(wraps=time, perf_counter=lambda: self.now))

    async def sleep(self, delay):
        self.delays.append(delay)
        await self.wake.wait()
        self.wake.clear()

    async def tick(self, seconds):
        self.now += seconds
        self.wake.set()
        await asyncio.sleep(0)


@asynccontextmanager
async def _closed_probe(monkeypatch, interval=15, adapter=None):
    if adapter is None:
        adapter = _make_adapter(monkeypatch, interval=interval, threshold=2, max_ack_age=600)
    fatal = AsyncMock()
    adapter.set_fatal_error_handler(fatal)
    monkeypatch.setattr(adapter, "_run_post_connect_initialization", AsyncMock())
    await _connect(adapter, monkeypatch, _live_bot_factory())
    await adapter._cancel_liveness_task()
    bot = adapter._client
    bot.ws.open = False
    clock = _ProbeClock(monkeypatch)
    adapter._start_liveness_probe()
    try:
        await clock.tick(interval)
        yield adapter, bot, clock, fatal
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_r1_closed_sample_then_resumed_one_second_later(monkeypatch):
    async with _closed_probe(monkeypatch, interval=1) as (adapter, bot, clock, fatal):
        clock.now += 1
        _set_websocket_health(bot)
        await bot._events["on_socket_event_type"]("RESUMED")
        await clock.tick(0)
        await clock.tick(30)
        assert not adapter._liveness_task.done(), adapter.fatal_error_message
        fatal.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("event", [None, "MESSAGE_CREATE", "READY", "old", "swapped", "unhealthy"])
async def test_r2_recovery_requires_resumed_on_the_healthy_replacement(monkeypatch, event):
    async with _closed_probe(monkeypatch) as (adapter, bot, clock, fatal):
        if event == "old":
            await bot._events["on_socket_event_type"]("RESUMED")
        _set_websocket_health(bot)
        if event in ("swapped", "unhealthy"):
            await bot._events["on_socket_event_type"]("RESUMED")
            if event == "swapped":
                _set_websocket_health(bot)
            else:
                bot._gateway_ready = False
        elif event and event != "old":
            await bot._events["on_socket_event_type"](event)
        await clock.tick(15)
        assert not adapter.has_fatal_error
        await clock.tick(15)
        assert adapter.fatal_error_message == "Discord Gateway WebSocket health check failed: socket_closed"
        await _wait_until(lambda: fatal.called, "no reconnect after grace")
        assert bot.is_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("interval", [10, 23, 60])
async def test_r3_deadline_caps_sleep_and_survives_soft_samples(monkeypatch, interval):
    async with _closed_probe(monkeypatch, interval) as (adapter, bot, clock, fatal):
        elapsed = 0
        while elapsed < 30:
            delay = min(interval, 30 - elapsed)
            assert clock.delays[-1] == pytest.approx(delay)
            _set_websocket_health(bot, ready=elapsed != 0)
            bot.ws._keep_alive = None
            elapsed += delay
            await clock.tick(delay)
            assert adapter.has_fatal_error == (elapsed == 30)
        assert adapter.fatal_error_code == "discord_websocket_health_stale"
        assert adapter.fatal_error_message == "Discord Gateway WebSocket health check failed: socket_closed"
        await _wait_until(lambda: fatal.called, "no fatal notification")
        fatal.assert_awaited_once()


@pytest.mark.asyncio
async def test_r4_client_closed_is_immediate_even_when_not_ready_in_grace(monkeypatch):
    adapter = _make_adapter(monkeypatch, interval=15, threshold=4)
    async with _closed_probe(monkeypatch, adapter=adapter) as (adapter, bot, clock, _):
        bot._closed = True
        bot._gateway_ready = False
        await clock.tick(15)
        assert adapter.fatal_error_message == "Discord Gateway WebSocket health check failed: client_closed"


@pytest.mark.asyncio
async def test_r5_second_close_preserves_deadline_and_invalidates_proof(monkeypatch):
    async with _closed_probe(monkeypatch, interval=10) as (adapter, bot, clock, _):
        _set_websocket_health(bot)
        await bot._events["on_socket_event_type"]("RESUMED")
        await clock.tick(10)
        _set_websocket_health(bot, socket_open=False)
        await clock.tick(10)
        assert not adapter.has_fatal_error
        _set_websocket_health(bot)
        await bot._events["on_socket_event_type"]("RESUMED")
        bot.ws.open = False
        await clock.tick(10)
        bot.ws.open = True
        await clock.tick(10)
        assert not adapter.has_fatal_error
        await clock.tick(10)
        assert adapter.fatal_error_message == "Discord Gateway WebSocket health check failed: socket_closed"


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", ["cancel", "connect", "disconnect"])
async def test_r6_restart_discards_window_and_old_client_events(monkeypatch, restart):
    async with _closed_probe(monkeypatch) as (adapter, old, clock, _):
        _set_websocket_health(old, ready=False)
        await old._events["on_socket_event_type"]("RESUMED")
        await clock.tick(15)
        if restart == "cancel":
            await adapter._cancel_liveness_task()
            adapter._start_liveness_probe()
        else:
            if restart == "disconnect":
                await adapter.disconnect()
            await _connect(adapter, monkeypatch, _live_bot_factory())
        bot = adapter._client
        _set_websocket_health(bot, socket_open=False)
        await clock.tick(15)
        assert not adapter.has_fatal_error
        _set_websocket_health(bot)
        if old is not bot:
            await old._events["on_socket_event_type"]("RESUMED")
        await clock.tick(15)
        assert not adapter.has_fatal_error
        await clock.tick(15)
        assert adapter.fatal_error_message == "Discord Gateway WebSocket health check failed: socket_closed"


@pytest.mark.asyncio
async def test_r7_one_warning_then_recovery_or_original_error(monkeypatch, caplog):
    with caplog.at_level("INFO", logger=discord_platform.__name__):
        async with _closed_probe(monkeypatch) as (_adapter, bot, clock, _):
            _set_websocket_health(bot)
            clock.now += 1
            await bot._events["on_socket_event_type"]("RESUMED")
            await clock.tick(14)
            bot.ws.open = False
            await clock.tick(15)
            await clock.tick(15)
            await clock.tick(15)
            messages = [(r.levelname, r.getMessage()) for r in caplog.records
                        if "Discord Gateway WebSocket" in r.getMessage()]
            assert [level for level, _ in messages] == ["WARNING", "INFO", "WARNING", "ERROR"]
            assert "RESUMED" in messages[1][1] and "15.0s" in messages[1][1]
            assert messages[-1][1] == (
                "[Discord] Discord Gateway WebSocket transport closed (socket_closed, 1/2); forcing reconnect"
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, "bad", -1, True, ".inf", 45])
async def test_r8_yaml_grace_controls_only_closed_socket_wait(monkeypatch, tmp_path, caplog, value):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        f"discord:\n  websocket_resume_grace_seconds: {value}\n", encoding="utf-8"
    )
    extra = load_gateway_config().platforms[Platform.DISCORD].extra
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="test-token", extra=extra))
    async with _closed_probe(monkeypatch, adapter=adapter) as (adapter, _bot, clock, _):
        assert ("websocket_resume_grace_seconds" in caplog.text) == (value not in (0, 45))
        if value == 45:
            await clock.tick(15)
            await clock.tick(15)
            assert not adapter.has_fatal_error
            await clock.tick(15)
        assert adapter.fatal_error_message == "Discord Gateway WebSocket health check failed: socket_closed"


@pytest.mark.asyncio
async def test_ready_then_resume_cannot_recover_the_original_session(monkeypatch):
    async with _closed_probe(monkeypatch) as (adapter, bot, clock, _):
        _set_websocket_health(bot)
        await bot._events["on_socket_event_type"]("READY")
        bot.ws.open = False
        await clock.tick(15)
        _set_websocket_health(bot)
        await bot._events["on_socket_event_type"]("RESUMED")
        await clock.tick(15)
        assert adapter.fatal_error_message == "Discord Gateway WebSocket health check failed: socket_closed"


@pytest.mark.asyncio
async def test_connect_stops_inflight_resume_before_starting_another_bot(monkeypatch):
    async with _closed_probe(monkeypatch) as (adapter, old, _clock, _):
        old_task = adapter._bot_task
        # A handshake in progress can outlive close() on the previous socket.
        old.close = AsyncMock()
        try:
            await _connect(adapter, monkeypatch, _live_bot_factory())
            assert old_task.done()
        finally:
            old._never.set()
            await asyncio.gather(old_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_unreadable_socket_cannot_kill_the_probe_during_grace(monkeypatch):
    async with _closed_probe(monkeypatch) as (adapter, _bot, clock, fatal):
        def unavailable(_bot):
            raise RuntimeError("socket unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(_LiveBot, "ws", property(unavailable), raising=False)
            await clock.tick(15)
            await clock.tick(15)
            await _wait_until(lambda: fatal.called, "no reconnect after socket lookup failed")
        assert adapter.fatal_error_message == "Discord Gateway WebSocket health check failed: socket_closed"


@pytest.mark.asyncio
async def test_late_resume_before_delayed_timer_callback_is_rejected(monkeypatch):
    async with _closed_probe(monkeypatch, interval=60) as (adapter, bot, clock, _):
        clock.now += 31
        _set_websocket_health(bot)
        await bot._events["on_socket_event_type"]("RESUMED")
        await clock.tick(0)
        assert adapter.fatal_error_message == "Discord Gateway WebSocket health check failed: socket_closed"


@pytest.mark.asyncio
async def test_soft_failures_after_recovery_still_need_two_samples(monkeypatch):
    async with _closed_probe(monkeypatch) as (adapter, bot, clock, _):
        _set_websocket_health(bot)
        await bot._events["on_socket_event_type"]("RESUMED")
        await clock.tick(15)
        bot._gateway_ready = False
        await clock.tick(15)
        assert not adapter.has_fatal_error
        await clock.tick(15)
        assert adapter.fatal_error_message == "Discord Gateway WebSocket health check failed: not_ready"
