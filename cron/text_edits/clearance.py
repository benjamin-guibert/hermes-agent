"""The list of jobs a person cleared as outside the excluded classes, in one file only root can write."""

import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

from cron.text_edits.record import record_hash


def clearance_file(platform: str) -> Path:
    """Fixed on purpose: config, environment and tool arguments are all things an agent can write. macOS has its own
    path because ``/etc`` is a link there, and ``read_trusted_file`` follows none."""
    if platform == "darwin":
        return Path("/private/etc/hermes/cron-text-clearance.json")
    return Path("/etc/hermes/cron-text-clearance.json")


CLEARANCE_FILE = clearance_file(sys.platform)
_MAX_BYTES = 1024 * 1024


class NotTrusted(ValueError):
    """A file or folder on the way that somebody else than the trusted owner could change."""


def _check(fd: int, name: str, owner: int, kind) -> os.stat_result:
    info = os.fstat(fd)
    if not kind(info.st_mode) or info.st_uid != owner or info.st_mode & 0o022:
        raise NotTrusted(f"{name} is not owned by uid {owner} or others can write it")
    return info


def read_trusted_file(path: Path, *, owner: int = 0, top: Path = Path("/")) -> bytes:
    """The content of *path* when *owner* alone can change it and each folder from *top* down to it. Every step is
    opened from the one before without following a link, and checked on the open handle."""
    folder_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    folder = os.open(top, folder_flags)
    try:
        _check(folder, str(top), owner, stat.S_ISDIR)
        *parents, leaf = path.relative_to(top).parts
        for name in parents:
            inner = os.open(name, folder_flags, dir_fd=folder)
            os.close(folder)
            folder = inner
            _check(folder, name, owner, stat.S_ISDIR)
        # O_NONBLOCK: a pipe in its place must fail the type check, not hang the open.
        leaf_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        with open(leaf, "rb", opener=lambda name, _flags: os.open(name, leaf_flags, dir_fd=folder)) as handle:
            if _check(handle.fileno(), leaf, owner, stat.S_ISREG).st_size > _MAX_BYTES:
                raise NotTrusted(f"{leaf} is larger than {_MAX_BYTES} bytes")
            content = handle.read(_MAX_BYTES + 1)
    finally:
        os.close(folder)
    if len(content) > _MAX_BYTES:
        raise NotTrusted(f"{leaf} is larger than {_MAX_BYTES} bytes")
    return content


def os_user(uid: int) -> str:
    import pwd  # health: allow PLC0415 -- POSIX only, and this module loads on Windows too
    return pwd.getpwuid(uid).pw_name


def is_cleared(job: dict[str, Any]) -> bool:
    """Whether the list names this OS user, this job id and what the job is now. Raises on any file it cannot
    read or trust; the caller then asks."""
    uid = os.geteuid()  # windows-footgun: ok — raises there, and the caller then asks
    if uid == 0:
        return False  # root could write the list itself, so the list proves nothing
    data = json.loads(read_trusted_file(CLEARANCE_FILE))
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("entries"), list):
        raise NotTrusted("the clearance list does not have the expected form")
    wanted = {"user": os_user(uid), "job_id": job["id"], "hash": record_hash(job)}
    return any(isinstance(entry, dict) and all(entry.get(key) == value for key, value in wanted.items())
               for entry in data["entries"])


def list_entries(store: Path, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One ready entry for each job of *store*, for the person who writes the list. A job whose script cannot be
    read gets an ``error`` in place of its hash. The user is the one who owns the store, so root can run this."""
    user = os_user(store.stat().st_uid)
    rows = []
    for job in jobs:
        row = {"user": user, "job_id": job.get("id"), "job_name": job.get("name")}
        try:
            rows.append({**row, "hash": record_hash(job), "cleared_by": "", "cleared_at": ""})
        except (OSError, ValueError) as exc:
            rows.append({**row, "error": f"a script of this job cannot be read: {exc}"})
    return rows
