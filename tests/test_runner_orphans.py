"""Killing the runner must not leave its workers running.

It did, for the whole project. Workers are spawned, non-daemon processes with
their own job lists, and their command line names nothing about the run, so
`pkill -f <runner args>` killed only the parent. One set of orphans ran for more
than two days; another kept writing a misplaced arm's results after it had been
"stopped"; and every pgrep for seedvii.runner missed them.

These tests reproduce that in miniature with real processes: a parent spawns
children the way the runner does, the parent is killed, and the children must
be gone. The control shows the bug is real without the fix.
"""
import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from seedvii.runner import _parent_gone  # noqa: E402

PARENT = textwrap.dedent('''
    import multiprocessing as mp, os, sys, time
    sys.path.insert(0, {src!r})
    from seedvii.runner import _parent_gone, _reap_on_signal

    def watcher(parent_pid, flag):
        while True:
            if _parent_gone(parent_pid):
                open(flag, "w").write("stopped")
                return
            time.sleep(0.05)

    def sleeper():
        time.sleep(120)

    if __name__ == "__main__":
        mode, flag = sys.argv[1], sys.argv[2]
        ctx = mp.get_context("spawn")
        if mode == "orphan":
            procs = [ctx.Process(target=watcher, args=(os.getpid(), flag))]
        else:
            procs = [ctx.Process(target=sleeper) for _ in range(2)]
            if mode == "reap":
                _reap_on_signal(procs)
        for p in procs:
            p.start()
        print(" ".join(str(p.pid) for p in procs), flush=True)
        for p in procs:
            p.join()
''')


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_gone(pid, seconds=15.0):
    end = time.time() + seconds
    while time.time() < end and _alive(pid):
        time.sleep(0.1)
    return not _alive(pid)


def _launch(tmp_path, mode):
    script = tmp_path / "parent.py"
    script.write_text(PARENT.format(src=SRC))
    flag = tmp_path / "flag"
    proc = subprocess.Popen([sys.executable, str(script), mode, str(flag)],
                            stdout=subprocess.PIPE, text=True)
    pids = [int(x) for x in proc.stdout.readline().split()]
    time.sleep(1.0)                      # let the children import and settle
    return proc, pids, flag


def test_no_parent_pid_never_reads_as_gone():
    assert _parent_gone(None) is False


def test_the_real_parent_is_not_gone():
    assert _parent_gone(os.getppid()) is False


def test_a_different_parent_reads_as_gone():
    assert _parent_gone(os.getppid() + 987_654) is True


def test_an_orphaned_worker_stops_when_its_runner_is_sigkilled(tmp_path):
    """SIGKILL cannot be caught, so only the worker-side check can catch it --
    exactly how the two-day orphans were left behind."""
    proc, pids, flag = _launch(tmp_path, "orphan")
    proc.kill()
    proc.wait(timeout=10)
    end = time.time() + 20
    while time.time() < end and not flag.exists():
        time.sleep(0.1)
    assert flag.exists(), "the worker kept running after its runner was killed"
    assert _wait_gone(pids[0])


def test_sigterm_to_the_runner_takes_its_workers_with_it(tmp_path):
    proc, pids, _ = _launch(tmp_path, "reap")
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=20)
    assert proc.returncode == 128 + signal.SIGTERM
    for pid in pids:
        assert _wait_gone(pid), f"worker {pid} outlived its runner"


def test_without_the_reaper_workers_outlive_their_runner(tmp_path):
    """The control. Same parent, same SIGTERM, no reaper: the children survive.
    If this ever fails, the two tests above are no longer proving anything."""
    proc, pids, _ = _launch(tmp_path, "noreap")
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=20)
        time.sleep(0.5)
        assert all(_alive(p) for p in pids), "control expected orphans to survive"
    finally:
        for p in pids:
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
