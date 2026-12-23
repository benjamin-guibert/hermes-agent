"""The tracked background process (``ProcessSession``) and the fields its crash checkpoint keeps.

Below ``process_registry`` and its checkpoint and receipt modules, which all import it.
"""

import subprocess
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.redaction.cut import CONTEXT_CHARS, LONG_RUN_CHARS
from agent.redaction.exact_stream import ExactValueStreamScrubber

MAX_OUTPUT_CHARS = 200_000      # rolling output buffer


@dataclass
class ProcessSession:
    """A tracked background process with output buffering."""
    id: str                                     # "proc_xxxxxxxxxxxx"
    command: str
    task_id: str = ""                           # Task/sandbox isolation key (CONTAINER key,
                                                # may be collapsed by _resolve_container_task_id)
    owner_task_id: str = ""                     # RAW spawning task id ("sa-..."); ownership
                                                # checks must use this, not task_id
    sandbox_key: str = ""                       # hosted agent whose sandbox it runs in ("" = local activity);
                                                # only that agent's scope can see it (sandbox_scope)
    owner_home: str = ""                        # profile that started it, process_owner ("" = not recorded)
    session_key: str = ""                       # Gateway session key (reset protection)
    pid: Optional[int] = None
    process: Optional[subprocess.Popen] = None  # Popen handle (local only)
    env_ref: Any = None                         # Environment object (sandbox spawns)
    cwd: Optional[str] = None
    started_at: float = 0.0                     # time.time() of spawn
    host_start_time: Optional[int] = None       # kernel start ticks (/proc/<pid>/stat f22) — PID-reuse guard
    exited: bool = False
    exited_at: float = 0.0                      # time.time() of the FIRST move to finished (0 = unknown)
    exit_code: Optional[int] = None             # None while running
    completion_reason: str = "exited"           # exited|killed|lost
    termination_source: str = ""                # process.kill|kill_all|backend_lost|env_closed
    output_buffer: str = ""                     # Rolling tail (last max_output_chars)
    output_dropped: str = field(default="", repr=False)  # what stood right before it: see ``raw_output_tail``
    max_output_chars: int = MAX_OUTPUT_CHARS
    detached: bool = False                      # Recovered from checkpoint (no pipe)
    pid_scope: str = "host"                     # "host" for local/PTY PIDs, "sandbox" for env-local PIDs
    systemd_unit: str = ""                      # transient scope unit name when spawned under systemd-run
    wsl_chain: bool = False                     # spawned via wsl[.exe]: the host PID is the short-lived
                                                # launcher; Linux-side workers outlive it (#120546)
    handoff_note: str = ""                      # why a subagent handed this process to its parent (rides the notice)
    persist_on_release: bool = False           # opt out of agent-lifecycle cleanup (release()/turn-abandon kill
                                                # sweeps), per terminal(background=true, persist_on_release=true) (#41225)
    output_log: str = ""                        # file the process writes to (worker spawns; no pipe to lose)
    pty_fallback: str = ""                      # why a pty=true local spawn runs in pipe mode instead
    # Watcher/notification routing (persisted for crash recovery)
    watcher_platform: str = ""
    watcher_chat_id: str = ""
    watcher_user_id: str = ""
    watcher_user_name: str = ""
    watcher_thread_id: str = ""
    watcher_message_id: str = ""                # Triggering message id — reply anchor for topic routing
    watcher_private_to: str = ""                # Asker of the private turn that started it
    watcher_borrowed_sender: str = ""           # "1": watcher_user_id did not ask for the turn that started it
    watcher_interval: int = 0                   # 0 = no watcher configured
    # Session-db id of the spawning conversation: /new closes it, and its completions must not reach the NEW one.
    parent_session_id: str = ""
    notify_on_complete: bool = False            # Queue agent notification on exit
    completion_output_chars: int = 0            # Output chars the completion carries; 0 = COMPLETION_OUTPUT_CHARS
    watch_patterns: list[str] = field(default_factory=list)
    heartbeat_seconds: int = 0                  # 0 = off; else a "heartbeat" event every N s while running
    total_output_chars: int = 0                 # Chars ever ingested (the buffer is a rolling tail)
    _heartbeat_last: float = field(default=0.0, repr=False)          # time of the last heartbeat (or spawn)
    _heartbeat_total_at_last: int = field(default=0, repr=False)     # total_output_chars at that moment
    _heartbeat_seq: int = field(default=0, repr=False)
    _watch_hits: int = field(default=0, repr=False)          # total matches delivered
    _watch_suppressed: int = field(default=0, repr=False)    # matches dropped by rate limit
    _watch_disabled: bool = field(default=False, repr=False) # permanently killed after strike limit
    # Rate-limit window state (see WATCH_*). A strike is a WINDOW with drops, not a drop.
    _watch_cooldown_until: float = field(default=0.0, repr=False)
    _watch_strike_candidate: bool = field(default=False, repr=False)
    _watch_consecutive_strikes: int = field(default=0, repr=False)
    _completion_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _finish_claimed: bool = field(default=False, repr=False)
    _receipt_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    # The last stop of ``systemd_unit`` failed, so its descendants may still be alive; bulk
    # cleanup retries the stop even after the session finished.
    _scope_stop_pending: bool = field(default=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    # Readers cut ``output_buffer``; a cut through a registered secret leaves a fragment no exact scrub
    # matches, so values are masked on the way in. Built in the spawning tool's profile, not the reader's.
    _scrubber: ExactValueStreamScrubber = field(default_factory=ExactValueStreamScrubber, repr=False)
    _reader_thread: Optional[threading.Thread] = field(default=None, repr=False)
    _reader_finish_requested: threading.Event = field(default_factory=threading.Event, repr=False)
    _reader_selectable: bool = field(default=False, repr=False)
    _pipe_drained: bool = field(default=False, repr=False)  # stdout now belongs to drain_leftover_pipe
    _pty: Any = field(default=None, repr=False)  # ptyprocess handle (use_pty=True)
    _owned_pgid: Optional[int] = field(default=None, repr=False)  # see ProcessOwnershipMixin
    _retained_result: bool = field(default=False, repr=False)

    def __post_init__(self):
        # A session built without an explicit owner is owned by its own task, so ownership checks compare
        # ``owner_task_id`` alone instead of repeating an ``or task_id`` fallback at every call site.
        if not self.owner_task_id:
            self.owner_task_id = self.task_id

    def append_output(self, text: str) -> None:
        """Append to the rolling output buffer under the session lock, keeping the tail."""
        with self._lock:
            self._append_locked(text)

    def append_output_if_running(self, text: str) -> bool:
        """Append unless the session has exited. Decided under the lock a kill holds while it
        snapshots the output and sets ``exited``, so a chunk is either in the kill's receipt or
        dropped, never added after it."""
        with self._lock:
            if self.exited:
                return False
            self._append_locked(text)
        return True

    def _append_locked(self, text: str, *, final: bool = False) -> None:
        text = self._scrubber.feed(text) + (self._scrubber.flush() if final else "")  # final: stream ended
        self.output_buffer += text
        self.total_output_chars += len(text)
        if len(self.output_buffer) > self.max_output_chars:
            cut = len(self.output_buffer) - self.max_output_chars
            self.output_dropped = (self.output_dropped + self.output_buffer[:cut])[-CONTEXT_CHARS - LONG_RUN_CHARS:]
            self.output_buffer = self.output_buffer[cut:]

    def mark_exited(self, exit_code, reason: str = "exited", source: str = "") -> bool:
        """Record an exit unless one is already recorded: the first observer's result (a raced kill,
        an env-close settlement, a reconcile) stands. Returns whether it recorded. Hold ``self._lock``."""
        if self.exited:
            return False
        self._append_locked("", final=True)
        self.exited, self.exit_code, self.completion_reason = True, exit_code, reason
        self.termination_source = source or self.termination_source
        return True


# Watcher routing fields, in event-dict key order (``watcher_<key>`` on the session).
_WATCHER_ROUTE_KEYS = ("platform", "chat_id", "user_id", "user_name", "thread_id", "message_id", "private_to", "borrowed_sender")
# Session fields persisted verbatim in the crash-recovery checkpoint (plus ``session_id``; ``command`` is redacted, ``owner_task_id`` defaulted).
_CHECKPOINT_FIELDS = (
    "command", "pid", "pid_scope", "host_start_time", "systemd_unit", "wsl_chain", "cwd",
    "started_at", "task_id", "owner_task_id", "owner_home", "session_key",
    *(f"watcher_{k}" for k in _WATCHER_ROUTE_KEYS), "watcher_interval",
    "parent_session_id", "notify_on_complete", "completion_output_chars", "watch_patterns",
    "heartbeat_seconds", "persist_on_release", "output_log")
_CHECKPOINT_DEFAULTS = {
    f.name: ([] if f.name == "watch_patterns" else f.default)
    for f in ProcessSession.__dataclass_fields__.values()
    if f.name in _CHECKPOINT_FIELDS
}
