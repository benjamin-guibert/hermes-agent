"""The change record: every text change of a saved job, one private file each, written before the save.

A row is ``<time>-<random>.pending.json`` from just before the jobs file is replaced, and loses ``.pending`` just
after. A process that dies between the two leaves a pending row. The jobs file then says what happened: it holds the
new text (saved), the old one (not saved: the row goes) or neither (kept, and shown as ``uncertain``). Every save
settles the rows it finds before it changes anything; readers judge them the same way and write nothing.
"""

import contextlib
import json
import logging
import os
import secrets
from collections.abc import Generator
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from agent.session_client_env import cron_origin_env
from cron.text_edits.clearance import os_user
from utils import atomic_write_text, fsync_directory
from utils.files import preserve_file_owner, probe_atomic_write, restore_file_owner, unlink_files_older_than

logger = logging.getLogger(__name__)

Source = Literal["tool", "command line", "API", "plugin", "restore", "other"]
KEEP_DAYS = 90
_PENDING = ".pending.json"
# ``(source, a person allowed it on a card, nobody could be asked)``.
_writer: ContextVar[tuple[Source, bool, bool]] = ContextVar("cron_text_writer", default=("other", False, False))
# ``(job id, old text, new text)`` of a change that may only be saved together with exactly this row.
_required: ContextVar[Optional[tuple[str, str, str]]] = ContextVar("cron_text_required", default=None)

# For a caller that must not see a path of this machine.
NOT_RECORDED = "The change record of the cron job texts cannot be written, so nothing was saved."


class TextChangeNotRecorded(RuntimeError):
    """The change record cannot be written, so the text change is not saved."""


@contextlib.contextmanager
def written_by(source: Source, *, asked: bool = False, unattended: bool = False) -> Generator[None]:
    """Name who makes the saves inside, whether a person allowed the change on a card, and whether nobody could be
    asked. A save inside a scheduled run counts as unattended without being told (``_write``)."""
    token = _writer.set((source, asked, unattended))
    try:
        yield
    finally:
        _writer.reset(token)


@contextlib.contextmanager
def only_with_row(job_id: str, old: str, new: str) -> Generator[None]:
    """A save inside raises ``TextChangeNotRecorded`` unless it writes this row: the jobs file may have been taken
    away since it was read, and a job that is not in it counts as a new one, which has no old text."""
    token = _required.set((job_id, old, new))
    try:
        yield
    finally:
        _required.reset(token)


def folder(cron_dir: Path) -> Path:
    return cron_dir / "text_changes"


def _texts(jobs: Optional[list[Any]]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for job in jobs or ():
        if isinstance(job, dict) and job.get("id"):
            found.setdefault(str(job["id"]), []).append(str(job.get("prompt") or ""))
    return found


def _changed(before: dict[str, list[str]], jobs: list[dict[str, Any]]) -> list[tuple[dict[str, Any], str, str]]:
    """``(job, old text, new text)`` of each job that is in both and whose text differs. A new or deleted job
    is not a text change."""
    left = {job_id: iter(texts) for job_id, texts in before.items()}
    rows = []
    for job in jobs:
        old = next(left.get(str(job.get("id")), iter(())), None)
        new = str(job.get("prompt") or "")
        if old is not None and old != new:
            rows.append((job, old, new))
    return rows


def _verdict(row: dict[str, Any], live: dict[str, list[str]]) -> str:
    texts = live.get(row["job_id"], [])
    if row["new"] in texts:
        return "saved"
    return "dropped" if row["old"] in texts else "uncertain"


def _settle(path: Path, live: dict[str, list[str]]) -> None:
    final = _final(path)
    try:
        row = json.loads(path.read_text(encoding="utf-8-sig"))
        verdict = _verdict(row, live)
    except (ValueError, KeyError, TypeError):  # damaged by hand: kept for a person, never in the way of a save
        verdict = "unreadable"
    if verdict == "dropped":
        path.unlink()
        return
    if verdict == "uncertain":
        atomic_write_text(path, _dump({**row, "result": verdict}), mode=0o600, preserve_mode=True)
    path.rename(final)


def _final(pending: Path) -> Path:
    return pending.with_name(pending.name.removesuffix(_PENDING) + ".json")


def _dump(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=True)  # ASCII: a lone surrogate in a text must not stop its record


def _user() -> str:
    try:
        return os_user(os.geteuid())  # windows-footgun: ok — its AttributeError is caught here
    except (ImportError, AttributeError, KeyError):  # Windows, or a container whose uid has no name
        return str(getattr(os, "geteuid", lambda: os.environ.get("USERNAME", "unknown"))())


def _hand_over(path: Path, jobs_file: Path) -> None:
    """Root that writes for the agent must not lock it out: *path* goes to the owner of the jobs file. Nobody else
    may or needs to call chown."""
    owner = preserve_file_owner(jobs_file)
    if getattr(os, "geteuid", lambda: None)() == 0 and owner != preserve_file_owner(path):
        restore_file_owner(path, owner)


def _open_folder(jobs_file: Path) -> Path:
    target = folder(jobs_file.parent)
    if not target.is_dir():
        target.mkdir(mode=0o700)
        fsync_directory(target.parent)
    _hand_over(target, jobs_file)
    return target


def _write(jobs_file: Path, job: dict[str, Any], old: str, new: str) -> Path:
    """The pending row, on disk for good when this returns."""
    now = datetime.now(UTC)
    source, asked, unattended = _writer.get()
    # Also true for a command that a run starts in its terminal, and for a job's own script.
    unattended = not asked and (unattended or bool(cron_origin_env()))
    path = _open_folder(jobs_file) / f"{now:%Y%m%dT%H%M%S.%fZ}-{secrets.token_hex(4)}{_PENDING}"
    row = {"at": now.isoformat(), "user": _user(), "job_id": str(job["id"]), "job_name": str(job.get("name") or ""),
           "source": source, "asked": asked, "unattended": unattended, "result": "saved", "old": old, "new": new}
    atomic_write_text(path, _dump(row), mode=0o600, fsync_dir=True)
    _hand_over(path, jobs_file)
    return path


@contextlib.contextmanager
def recorded(jobs_file: Path, before: Optional[list[Any]], jobs: list[dict[str, Any]]) -> Generator[None]:
    """Wrap the replace of *jobs_file*, which holds *before*, by *jobs*. Caller holds the jobs lock. Raises
    ``TextChangeNotRecorded`` before anything is saved when a text would change with no record of it."""
    live, cron_dir = _texts(before), jobs_file.parent
    changed = _changed(live, jobs) if before is not None else []
    required = _required.get()
    if required is not None and required not in [(str(job["id"]), old, new) for job, old, new in changed]:
        raise TextChangeNotRecorded("The cron job store changed while it was written; nothing was saved.")
    if before is None:  # no readable old text: only a repair of a broken file writes over one
        yield
        return
    pending: list[Path] = []
    try:
        for path in sorted(folder(cron_dir).glob("*" + _PENDING)):
            _settle(path, live)
        pending += [_write(jobs_file, *change) for change in changed]
    except OSError as exc:
        if changed:
            raise TextChangeNotRecorded(
                f"The change record in {folder(cron_dir)} cannot be written ({exc}); nothing was saved.") from exc
        logger.warning("Old rows of the cron text change record wait for the next save: %s", exc)
    yield
    for path in pending:
        # Saved already: a row left pending still reads as saved, and the next save settles it.
        with contextlib.suppress(OSError):
            path.rename(_final(path))
    if pending:
        unlink_files_older_than(folder(cron_dir), "*.json", KEEP_DAYS * 86400)


def check_writable(jobs_file: Path) -> None:
    """Raise ``OSError`` when a change could not be recorded now."""
    probe_atomic_write(_open_folder(jobs_file) / "probe")


def _read(path: Path) -> Optional[dict[str, Any]]:
    """One row, also when its save finishes while this reads; None when it is gone."""
    for name in (path, _final(path)):
        try:
            row = json.loads(name.read_text(encoding="utf-8-sig"))
            return {"pending": name.name.endswith(_PENDING), **row} if "at" in row else {"result": "unreadable", "file": name.name}
        except FileNotFoundError:
            continue
        except (ValueError, TypeError):
            return {"result": "unreadable", "file": name.name}
    return None


def rows(cron_dir: Path, read_jobs: Callable[[], Optional[list[Any]]], since: timedelta) -> list[dict[str, Any]]:
    """The saved text changes of the last *since*, oldest first. Writes nothing and takes no lock, so another
    user who may read the files can list them. A damaged row is always listed, never passed over."""
    try:  # not glob: it reads a folder this user may not open as an empty one
        names = sorted(name for name in os.listdir(folder(cron_dir)) if name.endswith(".json"))
    except FileNotFoundError:
        names = []
    found = [row for name in names if (row := _read(folder(cron_dir) / name)) is not None]
    jobs = read_jobs()  # after the rows: a save that ends in between then reads as saved
    live = _texts(jobs)
    cutoff = datetime.now(UTC) - since
    kept = []
    for row in found:
        if row["result"] != "unreadable":
            if row.pop("pending"):
                row["result"] = "uncertain" if jobs is None else _verdict(row, live)
            if row["result"] == "dropped" or datetime.fromisoformat(row["at"]) < cutoff:
                continue
        kept.append(row)
    return kept
