"""Pytest plugin that replays many test sequences from one collected session.

Collection happens once. Each requested sequence then runs in a forked child,
so in-memory changes made by one sequence never reach the next. Files on disk
are shared, which is why callers should re-check baselines (see roles.py).

Usage:  pytest -p flint.forkserver --flint-jobs jobs.jsonl --flint-results out.jsonl
Each job line is {"id": ..., "nodes": [nodeid, ...]}; the last node is observed.
"""
import json
import os
import select
import signal
import sys
import time

import pytest


def pytest_addoption(parser):
    group = parser.getgroup("flint")
    group.addoption("--flint-jobs", default=None)
    group.addoption("--flint-results", default=None)
    group.addoption("--flint-timeout", type=float, default=20.0)
    group.addoption("--flint-stop", action="store_true",
                    help="stop after the first sequence whose last test fails")


def _run_child(items, session, fd):
    null = os.open(os.devnull, os.O_RDWR)
    for stream in (0, 1, 2):
        os.dup2(null, stream)
    outcomes = {}
    seconds = []

    class Recorder:
        @pytest.hookimpl(tryfirst=True)
        def pytest_runtest_logreport(self, report):
            if report.when == "call" or report.outcome != "passed":
                outcomes.setdefault(report.nodeid, []).append(
                    (report.when, report.outcome)
                )

    session.config.pluginmanager.register(Recorder(), "flint-recorder")
    session.shouldstop = session.shouldfail = False
    for index, item in enumerate(items):
        following = items[index + 1] if index + 1 < len(items) else None
        start = time.perf_counter()
        item.config.hook.pytest_runtest_protocol(item=item, nextitem=following)
        seconds.append(round(time.perf_counter() - start, 5))
    events = outcomes.get(items[-1].nodeid, [])
    # ignore teardown errors
    relevant = [outcome for when, outcome in events if when in ("setup", "call")]
    if "failed" in relevant:
        status = "FAIL"
    elif "passed" in relevant:
        status = "PASS"
    else:
        status = "SKIP"
    os.write(fd, json.dumps({"status": status, "seconds": seconds}).encode())


def replay(items, session, timeout):
    read_fd, write_fd = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        code = 1
        try:
            os.setsid()
            signal.alarm(int(timeout) + 2)
            _run_child(items, session, write_fd)
            code = 0
        finally:
            os._exit(code)
    os.close(write_fd)
    deadline = time.monotonic() + timeout
    payload = b""
    timed_out = False
    while True:
        left = deadline - time.monotonic()
        if left <= 0 or not select.select([read_fd], [], [], left)[0]:
            timed_out = True
            break
        chunk = os.read(read_fd, 65536)
        if not chunk:
            break
        payload += chunk
        try:
            json.loads(payload.decode())
            break
        except ValueError:
            continue
    os.close(read_fd)
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    os.waitpid(pid, 0)
    if timed_out:
        return {"status": "TIMEOUT", "seconds": []}
    try:
        return json.loads(payload.decode())
    except ValueError:
        return {"status": "ERROR", "seconds": []}


@pytest.hookimpl(tryfirst=True)
def pytest_runtestloop(session):
    jobs = session.config.getoption("--flint-jobs")
    if not jobs:
        return None
    items = {item.nodeid: item for item in session.items}
    timeout = session.config.getoption("--flint-timeout")
    with open(session.config.getoption("--flint-results"), "w") as sink:
        sink.write(json.dumps({"collected": list(items)}) + "\n")
        with open(jobs) as source:
            for line in source:
                job = json.loads(line)
                if any(node not in items for node in job["nodes"]):
                    result = {"status": "MISSING", "seconds": []}
                else:
                    result = replay([items[n] for n in job["nodes"]], session, timeout)
                sink.write(json.dumps({"id": job["id"], **result}) + "\n")
                sink.flush()
                if result["status"] == "FAIL" and session.config.getoption("--flint-stop"):
                    break
    return True
