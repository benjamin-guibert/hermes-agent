"""Host routing for ``PluginContext.inject_message``: classic CLI REPL, Ink TUI / desktop, messaging
gateway (existing ``session_key`` or a new session at ``origin``)."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from typing import Any, Optional

logger = logging.getLogger("hermes_cli.plugins")


class InjectionResult:
    """One verdict shared by the caller and scheduler, including synchronous refusal."""

    def __init__(self, callback: Callable[[bool], None], loop: asyncio.AbstractEventLoop | None):
        self.callback: Callable[[bool], None] | None = callback
        self.loop = loop

    def __call__(self, accepted: bool) -> None:
        # A concurrent future can finish before its caller attaches the done callback.
        loop = self.loop
        if loop is not None and loop.is_running():
            try:
                current = asyncio.get_running_loop()
            except RuntimeError:
                current = None
            if current is not loop:
                try:
                    loop.call_soon_threadsafe(self._notify, accepted)
                    return
                except RuntimeError:  # loop closed during submission
                    pass
        self._notify(accepted)

    def _notify(self, accepted: bool) -> None:
        # The gateway and caller can both observe a scheduling failure. Consume the callback
        # on the owning loop before invoking plugin code, even when that code raises.
        callback, self.callback = self.callback, None
        if callback is not None:
            try:
                callback(accepted)
            except (Exception, asyncio.CancelledError):
                logger.warning("Plugin message injection result callback failed", exc_info=True)


def inject_plugin_message(
    ctx: Any, content: str, role: str, *, session_key: Optional[str],
    origin: Optional[Mapping[str, Any]], on_result: Callable[[bool], None] | None = None,
) -> bool:
    manager = ctx._manager

    if on_result is not None:
        registered = manager._gateway_message_injector
        loop = getattr(registered[0], "_gateway_loop", None) if registered else None
        on_result = InjectionResult(on_result, loop)

    def finish(accepted: bool) -> bool:
        if on_result is not None:
            on_result(accepted)
        return accepted

    msg = content if role == "user" else f"[{role}] {content}"
    cli = manager._cli_ref
    # An origin names a messaging chat; the local REPL is never that chat.
    if cli is not None and origin is None:
        queue_ = cli._interrupt_queue if getattr(cli, "_agent_running", False) else cli._pending_input
        from hermes_cli.cli_loops_mixin import AutomaticPrompt
        queue_.put(AutomaticPrompt(msg))
        return finish(True)
    if session_key and origin is not None:
        logger.warning("inject_message: pass session_key or origin, not both")
        return finish(False)
    # Neither: the live gateway picks the chat (gateway/plugin_keyless_inject.py) from the session this
    # call works for, read here on the caller's own context; no gateway keeps main's refusal.
    keyless = not session_key and origin is None
    if keyless and not manager.has_gateway_message_injector:
        logger.warning("inject_message: gateway mode requires an existing session_key or an origin")
        return finish(False)
    if origin is not None and not isinstance(origin, Mapping):
        logger.warning("inject_message: origin must be a mapping in the SessionSource.to_dict() shape")
        return finish(False)
    if not ctx._gateway_injection_allowed():
        logger.warning("inject_message: gateway injection denied for plugin %s; set "
                       "plugins.entries.%s.allow_gateway_injection: true to allow it",
                       ctx.plugin_id, ctx.plugin_id)
        return finish(False)
    # TUI/desktop host is a different slot. It accepts only when it owns this
    # session_key; a miss falls through so a co-resident messaging gateway
    # still receives its own keys. An exception fails closed — do not also
    # hand the same text to the gateway.
    if session_key and manager.has_tui_message_injector:
        try:
            if manager.inject_tui_message(session_key=session_key, content=msg, plugin_id=ctx.plugin_id):
                return finish(True)
        except Exception:
            logger.warning("inject_message: TUI scheduling failed for plugin %s", ctx.plugin_id, exc_info=True)
            return finish(False)
    if not manager.has_gateway_message_injector:
        logger.warning("inject_message: no live gateway is available")
        return finish(False)
    # The manager's immutable home is the plugin's profile: the gateway creates an origin's session
    # there or nowhere, and a keyed local session must belong to it (never the ambient HERMES_HOME
    # of whatever thread called us).
    if keyless:
        from gateway.session_context import bound_session_key
        target: dict[str, Any] = {"keyless": True, "calling_session_key": bound_session_key(),
                                  "plugin_home": manager.home_path}
    elif origin is None:
        target = {"session_key": session_key, "plugin_home": manager.home_path}
    else:
        target = {"origin": dict(origin), "plugin_home": manager.home_path}
    if on_result is not None:
        target["on_result"] = on_result
    try:
        scheduled = manager.inject_gateway_message(**target, content=msg, plugin_id=ctx.plugin_id)
    except Exception:
        logger.warning("inject_message: gateway scheduling failed for plugin %s", ctx.plugin_id, exc_info=True)
        return finish(False)
    return True if scheduled else finish(False)
