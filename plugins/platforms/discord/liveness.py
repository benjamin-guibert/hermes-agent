"""Discord Gateway sample decisions. Each probe owns its own recovery evidence."""

import logging
from typing import Any


class WebsocketProbe:
    def __init__(self, name: str, logger: logging.Logger, threshold: int, grace: float):
        self.name = name
        self.logger = logger
        self.threshold = threshold
        self.grace = grace
        self.failures = 0
        self.deadline: float | None = None
        self.closed: Any = None
        self.resumed: Any = None
        self.new_session = False

    def delay(self, interval: float, now: float) -> float:
        if self.deadline is None:
            return interval
        return max(0, min(interval, self.deadline - now))

    def dispatch(self, socket: Any, event: str, now: float) -> None:
        if self.deadline is None or now > self.deadline or socket is self.closed:
            return
        # READY can reuse an unfinished backfill that already scanned the gap's channel.
        if event == "RESUMED" and not self.new_session:
            self.resumed = socket
        elif event == "READY":
            self.new_session = True
            self.resumed = None

    def sample(self, socket: Any, healthy: bool, reason: str, now: float) -> str | None:
        """Return a strike for the threshold check, or keep sampling. Transport alone cannot prove recovery (#118487)."""
        if self.deadline is not None and reason != "client_closed":
            if reason == "socket_closed":
                self.closed = socket
                self.resumed = None
            if healthy and self.resumed is not None and self.resumed is socket:
                self.logger.info(
                    "[%s] Discord Gateway WebSocket recovered after %.1fs (RESUMED)",
                    self.name, now - (self.deadline - self.grace),
                )
                self.deadline = self.closed = self.resumed = None
                self.failures = 0
                return None
            if now < self.deadline:
                return None
            return "socket_closed"
        if healthy:
            if self.failures:
                self.logger.info(
                    "[%s] Discord Gateway WebSocket healthy again after %d unhealthy sample(s)",
                    self.name, self.failures,
                )
            self.failures = 0
            return None
        self.failures += 1
        if reason == "socket_closed" and self.grace:
            self.logger.warning(
                "[%s] Discord Gateway WebSocket unhealthy (%s, %d/%d), waiting up to %gs for RESUMED",
                self.name, reason, self.failures, self.threshold, self.grace,
            )
            self.deadline = now + self.grace
            self.closed = socket
            return None
        self.logger.warning(
            "[%s] Discord Gateway WebSocket unhealthy (%s, %d/%d)",
            self.name, reason, self.failures, self.threshold,
        )
        return reason
