"""Wake field constraints and rollback-safe job encoding."""


def stored_job(job):
    # Old builds ignore wake_me. Disable the timer and make even a forced
    # run hit their script-only guard with no script. This is a wire encoding,
    # never a model option or part of the executable record.
    if job.get("wake_me") is True:
        return dict(job, enabled=False, no_agent=True, wake_enabled=job["enabled"])
    return job


def conflict(args):
    for key in ("script", "monitor", "monitor_script", "monitor_url", "enabled_toolsets", "skill",
                "skills", "context_from", "workdir", "model", "provider", "base_url", "owner_plugin",
                "interpreter", "reasoning_effort"):
        if args.get(key) is not None:
            return key
    for key in ("no_agent", "pinned", "continuity", "attach_to_session"):
        if args.get(key):
            return key
    for key in ("deliver", "failure_deliver"):
        if args.get(key) not in (None, "origin"):
            return key
    return None
