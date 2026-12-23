"""Bounded, profile-local receipts for completed terminal processes.

Receipts are read through process_manage and never adopted as live PIDs. Each
producer writes its own file so independent one-shot parents cannot overwrite each
other's results in the running-PID checkpoint.

A receipt is also the only durable trace of a gateway notice it still owes: the
completion queue and the watcher live in memory, and the checkpoint holds live PIDs
only. ``notify_pending`` marks a completion a gateway watcher has not settled;
``interrupt_notice_state="pending"`` marks a lifecycle kill (or a death found at
boot) of a ``notify_on_complete`` / ``persist_on_release`` process. Gateway startup
re-arms one watcher per owed receipt (``restore_pending_notifications``) and the
watcher settles it. Gate: ``gateway.process_notice_replay``.
"""

import json
import logging
import math
import re
import time
from hermes_dir_acl import make_user_dir

from agent.redaction.as_read import strip_codes
from agent.redaction.cut import CONTEXT_CHARS, LONG_RUN_CHARS, Hide, seal
from gateway.session_detached import detached_key
from hermes_cli import config as hermes_config
from hermes_constants import assert_named_profile_home_live
from hermes_cli.config_backend import ConfigBackendUnavailable
from persistence import STORE_FAILURES
from gateway.session_context import get_session_env
from terminal_backends.process_session import ProcessSession
from utils import atomic_json_write
from persistence_assembly import open_persistence_reader, profile_scope
from terminal_backends.process_owner import conversation_home, record_directory
from session_rules.automation import admits_identity, encode_completion_identity, process_completion_identity

logger = logging.getLogger("terminal_backends.process_registry")

RESULT_RETENTION_SECONDS = 7 * 24 * 60 * 60
MAX_RETAINED_RESULTS = 64
# Tail of the output a completion notification carries. Right for a build log; a spawner whose
# output IS the payload (a bot DM's reply) asks for more per process (completion_output_chars).
COMPLETION_OUTPUT_CHARS = 2000
_RESULT_FIELDS = (
    "id", "command", "cwd", "task_id", "owner_task_id", "session_key",
    "parent_session_id", "started_at", "exit_code", "completion_reason",
    "termination_source", "notify_on_complete",
)
# Restored when present: receipts written before they existed keep loading.
_REPLAY_FIELDS = (
    "watcher_platform", "watcher_chat_id", "watcher_user_id", "watcher_user_name",
    "watcher_thread_id", "watcher_message_id", "watcher_private_to", "watcher_borrowed_sender", "watcher_interval", "exited_at", "persist_on_release",
)
# Past this age a replayed notice would start a turn nobody waits on; the receipt stays
# readable through process_manage. Matches the async delegation replay cap.
MAX_NOTIFICATION_REPLAY_AGE_SECONDS = 48 * 60 * 60
# Lifecycle kills that owe the owner a death notice. ``gateway_turn_timeout`` and an explicit
# ``process.kill`` are deliberate stops and stay silent.
INTERRUPT_KILL_SOURCES = frozenset({"agent_close", "kill_all", "gateway_shutdown"})
_INTERRUPT_REASONS = {"killed": INTERRUPT_KILL_SOURCES, "lost": frozenset({"gateway_downtime"})}


def process_notice_replay_enabled() -> bool:
    """The ``gateway.process_notice_replay`` gate (default on) of the active profile."""
    try:
        value = (hermes_config.load_config_readonly().get("gateway") or {}).get("process_notice_replay", True)
    except Exception:
        # An unreadable config keeps the default, as gateway.delivery_ledger does.
        logger.debug("Could not read gateway.process_notice_replay", exc_info=True)
        return True
    return value.strip().lower() not in {"false", "0", "no", "off"} if isinstance(value, str) else bool(value)


def needs_interrupt_notice(session) -> bool:
    """A lifecycle kill or a boot-found death of a process that carried a completion contract."""
    if not (getattr(session, "notify_on_complete", False) or getattr(session, "persist_on_release", False)):
        return False
    reason = getattr(session, "completion_reason", "") or ""
    return getattr(session, "termination_source", "") in _INTERRUPT_REASONS.get(reason, ())


def secret_hider(command: str | None, *, force: bool = False) -> Hide:
    """What hides secrets in *command*'s output."""
    from agent.redact import redact_terminal_output  # health: allow PLC0415 -- as on main: not loaded with this module
    return lambda text: redact_terminal_output(text, command or "", force=force)


def chat_hider(session, for_chat: Hide) -> Hide:
    """What a chat notice hides in *session*'s output: the terminal rules, then the chat's own."""
    hide = secret_hider(getattr(session, "command", ""))
    return lambda text: for_chat(hide(text))


def raw_output_tail(session, n: int, hide: Hide | None = None) -> str:
    """Last *n* chars of a session's output, fewer when a secret crosses that cut. Registered values are
    masked as the buffer fills (``ProcessSession._append_locked``); any other secret can only be recognized
    whole, so its rest must not start the tail. *hide* when the reader hides more than the process tool."""
    text = getattr(session, "output_dropped", "") + session.output_buffer
    start = len(text) - min(n, len(session.output_buffer))
    if not 0 < start < len(text):
        return text[start:]
    before = text[max(0, start - CONTEXT_CHARS - LONG_RUN_CHARS):start]
    return seal(before, text[start:], "", hide or secret_hider(getattr(session, "command", "")))


def output_tail(session, n: int, hide: Hide | None = None) -> str:
    """``raw_output_tail`` with ANSI sequences stripped."""
    return plain_output(session, raw_output_tail(session, n, hide))


def plain_output(session, text: str) -> str:
    """*text*, output of *session*, without its control codes."""
    return strip_codes(text, secret_hider(getattr(session, "command", "")))


def _completion_output(session) -> dict:
    """``output`` sized by the session's ``completion_output_chars`` plus ``output_cut`` when trimmed.

    Shared by the completion notification AND the wait/poll/kill snapshots: a bot in an api_server
    or one-shot session cannot receive notifications and polls instead, so the polled result must
    carry the same whole reply and the same cut marker (#115334)."""
    limit = session.completion_output_chars or COMPLETION_OUTPUT_CHARS
    output = raw_output_tail(session, limit)
    cut = len(session.output_buffer) - len(output) if len(session.output_buffer) > limit else 0
    return {"output": plain_output(session, output), **({"output_cut": cut} if cut > 0 else {})}


def _completion_routes(db, owner: str, route: str):
    """A job can start on the chat and finish detached after /new, or the reverse after /resume."""
    yield route
    conversation = db.sessions.get(owner)
    if conversation and conversation.session_key:
        chat = conversation.session_key
        detached = detached_key(chat, owner)
        if route == chat:
            yield detached
        elif route == detached:
            yield chat


def completion_handoff(session) -> dict:
    """Admission is evidence of a handoff, not of delivery. A missing row never authorizes replay."""
    started = session.started_at
    known_start = type(started) in (int, float) and started > 0 and math.isfinite(started)
    identity = process_completion_identity(session.id, started) if known_start else None
    result = {"parent_session_id": session.parent_session_id, "producer_identity": identity, "admission": "unknown"}
    if not identity or not isinstance(session.session_key, str) or not session.session_key:
        return result
    encoded = encode_completion_identity(identity)
    try:
        with open_persistence_reader(profile_scope().profile_dir, patience_s=0.1, record_init_error=False) as db:
            lineage = db.lineage.lineage(session.parent_session_id)
            if not lineage:
                return result
            owner = db.bindings.lineage_owner(lineage[0])
            for route in _completion_routes(db, owner, session.session_key):
                principal = "automation:" + route
                row = db.admissions.find(session_id=owner, principal_id=principal, request_id=encoded)
                # A batch's row is keyed by its primary alone; a sibling is found only in the row's identities.
                rows = [row] if row else db.admissions.match(session_id=owner, principal_id=principal)
                if any(admits_identity(item.payload, encoded) for item in rows):
                    result["admission"] = "recorded"
                    break
    except (ConfigBackendUnavailable, OSError, ValueError, TypeError, *STORE_FAILURES):
        logger.debug("Could not inspect completion admission for %s", session.id, exc_info=True)
    return result


def _result_directory(record: str):
    """Where the profile *record* names keeps its receipts; None once it is gone."""
    home = record_directory(record)
    return home and home / "logs" / "process-results"


def _result_paths(directory=None):
    """Prune by completion time, not start time (jobs can take days)."""
    directory = directory or _result_directory(conversation_home())
    if directory is None:
        return []
    cutoff = time.time() - RESULT_RETENTION_SECONDS
    retained = []
    for path in directory.glob("proc_*.json"):
        try:
            modified = path.stat().st_mtime
            if modified < cutoff:
                path.unlink(missing_ok=True)
            else:
                retained.append((modified, path))
        except FileNotFoundError:
            continue  # Another producer pruned it.
    retained.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    for _, path in retained[MAX_RETAINED_RESULTS:]:
        path.unlink(missing_ok=True)
    return [path for _, path in retained[:MAX_RETAINED_RESULTS]]


def save_completed_result(session) -> None:
    """Retain *session*'s completion receipt under the logs of the profile that started it, also when
    another profile's caller ended it (a shutdown sweep) or ran it (a routed subagent). Where it lies says
    whose it is: a recorded directory id would lose it when the home is copied or moved. A hosted agent's
    process has none on this host: its command and output are the tenant's, kept in the live registry only."""
    if session.sandbox_key:
        return
    from terminal_backends.process_registry import MAX_OUTPUT_CHARS

    with session._receipt_lock:
        with session._lock:
            record = {key: getattr(session, key) for key in (*_RESULT_FIELDS, *_REPLAY_FIELDS)}
            record["output"] = raw_output_tail(session, MAX_OUTPUT_CHARS, secret_hider(session.command, force=True))
        # A gateway watcher owes this completion a notice until it settles.
        record["notify_pending"] = bool(record["notify_on_complete"] and record["watcher_interval"])
        record["interrupt_notice_state"] = "pending" if needs_interrupt_notice(session) else ""
        record["completed_at"] = time.time()
        # Live-output opt-out must not persist raw credentials in durable receipts.
        from agent.redact import redact_sensitive_text, redact_terminal_output  # health: allow PLC0415 -- as on main: not loaded with this module
        record["output"] = redact_terminal_output(record["output"], record["command"], force=True)
        record["command"] = redact_sensitive_text(record["command"], code_file=True, force=True)
        directory = _result_directory(getattr(session, "owner_home", ""))
        if directory is None:  # never into another profile's logs
            logger.warning("Completed process result %s not retained: its profile is gone", session.id)
            return
        try:
            assert_named_profile_home_live(directory)
            make_user_dir(directory, mode=0o700, parents=True, exist_ok=True)
            atomic_json_write(directory / f"{session.id}.json", record, mode=0o600)
            _result_paths(directory)
        except OSError:
            # Preserve live delivery on disk failure, but never silently claim durability.
            logger.warning("Could not retain completed process result %s", session.id, exc_info=True)


def _owns_result(owner: str, parent: str | None) -> bool:
    if not parent:
        return False
    if owner == parent:
        return True
    # Pure lineage read on the hot path of every retained-result load; a writable open here
    # was one more writer handle per call inside the gateway (#100896).
    with open_persistence_reader(profile_scope().profile_dir) as persistence:
        return persistence.lineage.tip(parent) == owner


def continued_result(receipt, session, task_id, session_key) -> bool:
    """Whether ``session`` lists as the compression continuation of its receipt.

    ``receipt`` must come from load_completed_results, which already proved the
    current session is the receipt's parent or its compression tip. A process id
    can be reused, so the entry must also be that exited run (same start and
    parent), and the caller's task or session key must be the current session
    where the run's own key named the parent.
    """
    if (receipt is None or not session.exited or receipt.started_at != session.started_at
            or receipt.parent_session_id != session.parent_session_id):
        return False

    owner = get_session_env("HERMES_SESSION_ID", "")
    parent = receipt.parent_session_id
    return bool(owner and (
        (task_id == owner and session.owner_task_id == receipt.owner_task_id == parent)
        or (session_key == owner and session.session_key == receipt.session_key == parent)
    ))


def _session_from_record(record: dict):
    """Read-only exited snapshot: no process handle or PID, so nothing can be re-run or signalled."""
    session = ProcessSession(
        **{key: record[key] for key in _RESULT_FIELDS},
        **{key: record[key] for key in _REPLAY_FIELDS if key in record},
        # Receipts written before processes carried a sandbox are a local activity's.
        sandbox_key=record.get("sandbox_key", ""), exited=True, output_buffer=record["output"],
    )
    session._completion_event.set()
    return session


def load_completed_results(prefix: str = "") -> dict:
    """Restore read-only snapshots; no process handles, watchers, or queue events."""
    from terminal_backends.hosted_scope import hosted_scope

    owner = get_session_env("HERMES_SESSION_ID", "")
    # A hosted agent's processes leave no receipt here and it sees no local one: never read or prune them.
    if not owner or hosted_scope() is not None:
        return {}
    results = {}
    try:
        paths = _result_paths()
    except OSError:
        logger.warning("Could not read retained process results", exc_info=True)
        return results
    withheld, failure = [], None
    for path in paths:
        if not path.stem.startswith(prefix):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if record["id"] != path.stem or not re.fullmatch(r"proc_[\w]+", record["id"]):
                continue
            parent = record.get("parent_session_id")
            # Stop proving after one failure: this profile's config or store is not answering, so later proofs
            # would wait and likely fail; the withheld receipts are proved again on the next read.
            if failure is not None and parent and parent != owner:
                withheld.append(path.stem)
                continue
            try:
                owned = _owns_result(owner, parent)
            except (ConfigBackendUnavailable, OSError, ValueError, *STORE_FAILURES) as exc:
                # A failed proof (an unsupported persistence.provider raises ValueError) withholds, not skips.
                failure = exc
                withheld.append(path.stem)
                continue
            if not owned:
                continue
            session = _session_from_record(record)
            session._retained_result = True
            results[session.id] = session
        except (OSError, ValueError, KeyError, TypeError):
            logger.debug("Skipping unreadable process result %s", path.name, exc_info=True)
    if withheld:
        # Withheld, not dropped: without proof of the parent the receipts stay on disk for the next read.
        logger.warning("Could not verify access to %d retained process result(s) (%s): %s. Retry once the config "
                       "backend and session store answer; if state.db is missing or corrupt, run `hermes doctor`.",
                       len(withheld), failure, ", ".join(withheld))
    return results


def _owes_notice(record: dict, cutoff: float) -> bool:
    owed = record.get("notify_pending") or record.get("interrupt_notice_state") == "pending"
    # A notice needs a gateway route: a CLI receipt replayed by a gateway would invent one.
    return bool(owed and record.get("watcher_platform") and record["completed_at"] >= cutoff)


def pending_notification_results() -> list:
    """This profile's exited sessions that still owe a gateway notice, oldest first.

    Startup-only, so not ownership-filtered: no session owns anything yet, and the receipt
    carries its own route. Over-age receipts are skipped, not replayed.
    """
    cutoff = time.time() - MAX_NOTIFICATION_REPLAY_AGE_SECONDS
    pending = []
    try:
        paths = _result_paths()
    except OSError:
        logger.warning("Could not read retained process results", exc_info=True)
        return pending
    for path in paths:
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if record["id"] != path.stem or not re.fullmatch(r"proc_[\w]+", record["id"]):
                continue
            if _owes_notice(record, cutoff):
                pending.append((record["completed_at"], record["id"], _session_from_record(record)))
        except (OSError, ValueError, KeyError, TypeError):
            logger.debug("Skipping unreadable process result %s", path.name, exc_info=True)
    return [session for *_, session in sorted(pending, key=lambda item: item[:2])]


def mark_result_notified(session_id: str) -> bool:
    """Settle every notice a receipt owes, so no later startup replays it. True iff one was owed."""
    directory = _result_directory(conversation_home())
    if directory is None:
        return False
    path = directory / f"{session_id}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        if not (record.get("notify_pending") or record.get("interrupt_notice_state") == "pending"):
            return False
        record["notify_pending"] = False
        if record.get("interrupt_notice_state") == "pending":
            record["interrupt_notice_state"] = "delivered"
        atomic_json_write(path, record, mode=0o600)
        return True
    except FileNotFoundError:
        return False  # No durable receipt (disk failure at exit, or a receipt-less test session).
    except (OSError, ValueError):
        # The next startup re-arms it: one duplicate notice, never a lost one.
        logger.warning("Could not settle the notice on process result %s", session_id, exc_info=True)
        return False
