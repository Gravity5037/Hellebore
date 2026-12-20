"""Shared isolation helpers for the process-spawning test suites.

Why this exists. The suites used fixed ports (5000, 8765, 8188, 11434) and
treated "something answered" as "my child answered". On a machine that has a
real Ollama on 11434 and leftovers from an earlier run, that produces tests
that talk to the wrong process, hang waiting for a port an orphan still holds,
or leave their own children running behind them.

What these helpers give a test:

  * ports the OS chose (FakeServer binds port 0 and reports it back; for a
    child that cannot report, unused_ports() reserves and releases first)
  * proof of identity: a FakeServer writes a per-run nonce, and a spawned
    engine echoes one as its node id, so a stale responder cannot pass
  * every wait loop polls the child it is waiting on and fails fast, with the
    exit code, instead of sleeping through a dead process
  * teardown of the whole process tree the test started, and only that tree:
    taskkill /T on Windows (terminate() kills one process and Windows does not
    kill its children), a process group elsewhere

The one remaining race is unused_ports(): the port is free when reserved and
could be taken before the child binds it. The engine path detects that (the
child exits, or answers with the wrong identity) instead of hiding it.
"""

import atexit
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid

HOST = "127.0.0.1"


def unused_ports(count=1):
    """`count` distinct ports that were free a moment ago.

    Every socket is held until all ports are chosen, so the ports differ.
    """
    socks = []
    try:
        for _ in range(count):
            s = socket.socket()
            s.bind((HOST, 0))
            socks.append(s)
        return [s.getsockname()[1] for s in socks]
    finally:
        for s in socks:
            s.close()


def unused_port():
    return unused_ports(1)[0]


class OwnedChild:
    """A child process this test started, and is responsible for ending."""

    def __init__(self, argv, env=None, cwd=None):
        kwargs = {}
        if os.name != "nt":
            kwargs["start_new_session"] = True  # own process group, for killpg
        self.proc = subprocess.Popen(argv, env=env, cwd=cwd, **kwargs)
        self.extra_pids = set()  # other pids of ours, e.g. a server behind a launcher
        self._stopped = False

    def exited(self):
        return self.proc.poll() is not None

    def stop(self, grace=8.0):
        """End the child and everything it started. Safe to call twice."""
        if self._stopped:
            return
        self._stopped = True
        if os.name == "nt":
            # Only while the child we spawned is still running. Once it has
            # exited, its pid, and any pid recorded behind it, may belong to an
            # unrelated process by now, and taskkill /T would kill that tree.
            # The price: orphans of a child that already died are left alone.
            if self.proc.poll() is None:
                for pid in {self.proc.pid} | set(self.extra_pids):
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(pid)],
                        capture_output=True, timeout=15,
                    )
            try:
                self.proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
            return

        if self.proc.poll() is None:
            self._signal_group(signal.SIGTERM)
            try:
                self.proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                pass
        # Whatever is left in the group, after a clean exit or not. This is
        # safe after the leader is gone: the kernel does not reuse a pid while
        # it is still a live process group id.
        self._signal_group(signal.SIGKILL)
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    def _signal_group(self, sig):
        try:
            os.killpg(self.proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass


class FakeServer(OwnedChild):
    """A fake backend script that binds port 0 and reports {pid, port, nonce}.

    The script reads <prefix>_PORT, <prefix>_READY_FILE and <prefix>_NONCE
    (see tests/fake_comfy.py and tests/fake_ollama.py) and writes the ready
    file after it has bound.
    """

    def __init__(self, script, prefix, extra_env=None):
        self.dir = tempfile.mkdtemp(prefix="orbtest_ready_")  # per-user temp
        self.ready = os.path.join(self.dir, "ready.json")
        self.nonce = uuid.uuid4().hex
        self.port = None
        self.server_pid = None
        env = dict(os.environ)
        env.update(extra_env or {})
        env[f"{prefix}_PORT"] = "0"
        env[f"{prefix}_READY_FILE"] = self.ready
        env[f"{prefix}_NONCE"] = self.nonce
        super().__init__([sys.executable, script], env=env)

    @property
    def url(self):
        return f"http://{HOST}:{self.port}"

    def wait_ready(self, timeout=15.0):
        """(True, "") once the child answers on its own port, else (False, why)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.exited():
                return False, f"fake exited during startup, code {self.proc.returncode}"
            try:
                with open(self.ready) as fh:
                    info = json.load(fh)
            except (OSError, ValueError):
                time.sleep(0.1)
                continue
            if info.get("nonce") != self.nonce:
                return False, "ready file carries a different nonce"
            try:
                socket.create_connection((HOST, info["port"]), timeout=1).close()
            except OSError:
                time.sleep(0.1)
                continue
            self.port = info["port"]
            self.server_pid = info.get("pid")
            if self.server_pid and self.server_pid != self.proc.pid:
                self.extra_pids.add(self.server_pid)  # a launcher sits in front
            return True, ""
        return False, f"not ready after {timeout:g}s"

    def stop(self, grace=8.0):
        super().stop(grace)
        shutil.rmtree(self.dir, ignore_errors=True)


def wait_http_identity(child, port, nonce, timeout=30.0, path="/api/ping", key="node"):
    """Wait until OUR child answers `path` on `port` with {key: nonce}.

    A 200 from anything else (a stale engine, another program) does not count.
    Returns (True, "") or (False, why); why names what was seen instead.
    """
    url = f"http://{HOST}:{port}{path}"
    deadline = time.time() + timeout
    seen = None
    while time.time() < deadline:
        if child.exited():
            return False, f"child exited during startup, code {child.proc.returncode}"
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                body = json.loads(resp.read().decode())
            if body.get(key) == nonce:
                return True, ""
            seen = f"port {port} answered with {key}={body.get(key)!r}, not ours"
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(0.25)
    return False, seen or f"nothing answered on port {port} within {timeout:g}s"


def wait_port(child, port, timeout=10.0):
    """True once `port` accepts a connection while `child` is still alive."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if child.exited():
            return False
        try:
            socket.create_connection((HOST, port), timeout=1).close()
            return True
        except OSError:
            time.sleep(0.2)
    return False


def temp_base(name):
    """Create a per-run test root under the OS temp dir and clean it on exit.

    On Windows this lands in %TEMP% (per-user ACLs instead of world-writable
    C:\\tmp) and gives every run a unique directory. Set ORBITAL_TEST_KEEP=1
    to keep the directory on disk after the test exits.
    """
    path = tempfile.mkdtemp(prefix=f"orbtest_{name}_")

    def _cleanup():
        if os.environ.get("ORBITAL_TEST_KEEP", "").strip().lower() in ("1", "true", "yes"):
            return
        shutil.rmtree(path, ignore_errors=True)

    atexit.register(_cleanup)
    return path


def within(path, root):
    """(True, path) if `path` is at or inside `root`, else (False, detail).

    Normalizes with realpath + normcase and checks containment via
    os.path.commonpath(), handling Windows drive letters, case differences,
    dot/dotdot segments, and sibling prefix traps without crashing on
    cross-drive or invalid paths.
    """
    if not path or not root:
        return False, f"{path!r} vs {root!r}: empty path"
    try:
        rp = os.path.normcase(os.path.realpath(path))
        rr = os.path.normcase(os.path.realpath(root))
        if os.path.commonpath([rp, rr]) == rr:
            return True, str(path)
        return False, f"{rp} is not under {rr}"
    except (ValueError, OSError) as exc:
        return False, f"{path} vs {root}: {exc}"


def is_within(path, root):
    """Boolean shorthand for within(path, root)[0]."""
    return within(path, root)[0]
