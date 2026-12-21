"""Tests for the isolation helpers in tests/_isolation.py.

The suites that spawn processes depend on these helpers being right: if
wait_http_identity accepted a stale responder, or stop() left a child's
children running, every other suite would misreport. This suite pins that
down using only throwaway processes, so it needs no core imports.
"""

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tests._isolation import (  # noqa: E402
    FakeServer, OwnedChild, is_within, temp_base, unused_ports,
    wait_http_identity, wait_port, within,
)

results = []

SLEEPER = "import time; time.sleep(120)"

# Starts a grandchild, records its pid in the file named by argv[1], then
# sleeps: a two-level tree, like supervisor -> engine.
PARENT = """import subprocess, sys, time
g = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
with open(sys.argv[1], "w") as fh:
    fh.write(str(g.pid))
time.sleep(120)
"""


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


def pid_alive(pid):
    """Is this pid a running process? A zombie counts as gone."""
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True, timeout=15,
        ).stdout
        return re.search(rf"\b{pid}\b", out) is not None
    try:
        with open(f"/proc/{pid}/stat") as fh:
            if fh.read().rsplit(")", 1)[1].split()[0] == "Z":
                return False
    except (OSError, IndexError):
        pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def read_pid(path, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with open(path) as fh:
                return int(fh.read().strip())
        except (OSError, ValueError):
            time.sleep(0.1)
    return None


class Decoy(BaseHTTPRequestHandler):
    """Answers /api/ping like an engine, with whatever node id is set."""

    node = "stale-engine"

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"ok": True, "node": Decoy.node}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def listening(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
        return True
    except OSError:
        return False


def containment_checks():
    """Verify temp_base(), within(), and is_within() across edge cases."""
    root = temp_base("contain")
    nested = os.path.join(root, "sub", "clip.webm")
    sibling = root + "_sibling"
    outside = os.path.join(root, "..", "outside_dir")

    ok, detail = within(root, root)
    check("within() accepts the root itself", ok is True, detail)
    ok, detail = within(os.path.join(root, "."), root)
    check("within() accepts dot-suffixed root", ok is True, detail)
    ok, detail = within(nested, root)
    check("within() accepts a nested path", ok is True and is_within(nested, root), detail)

    ok, detail = within(sibling, root)
    check("within() rejects a sibling prefix trap",
          ok is False and not is_within(sibling, root)
          and os.path.basename(sibling).lower() in detail.lower()
          and os.path.basename(root).lower() in detail.lower(),
          detail)

    ok, detail = within(outside, root)
    check("within() rejects parent traversal",
          ok is False and "outside_dir" in detail.lower()
          and os.path.basename(root).lower() in detail.lower(),
          detail)

    ok, detail = within("", root)
    check("within() rejects an empty path without crashing", ok is False, detail)

    if os.name == "nt":
        ok, detail = within(nested.upper(), root.lower())
        check("within() handles Windows case differences", ok is True, detail)

        drive = os.path.splitdrive(os.path.realpath(root))[0].upper()
        other_drive = "Z:\\elsewhere\\clip.webm" if drive != "Z:" else "C:\\elsewhere\\clip.webm"
        ok, detail = within(other_drive, root)
        check("within() handles Windows cross-drive paths without crashing",
              ok is False and other_drive in detail and root in detail, detail)

    check("temp_base() creates its directory under the OS temp dir",
          is_within(root, tempfile.gettempdir()), root)

    # Verify atexit cleanup vs ORBITAL_TEST_KEEP=1 in child processes.
    probe_code = (
        f"import sys; sys.path.insert(0, {ROOT!r}); "
        "from tests._isolation import temp_base; print(temp_base('probe'))"
    )
    env_clean = dict(os.environ)
    env_clean.pop("ORBITAL_TEST_KEEP", None)
    r_clean = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=env_clean, capture_output=True, text=True, timeout=15,
    )
    clean_dir = r_clean.stdout.strip()
    check("temp_base() removes its directory on normal exit",
          r_clean.returncode == 0 and bool(clean_dir) and not os.path.exists(clean_dir),
          clean_dir or r_clean.stderr.strip())

    env_keep = dict(os.environ)
    env_keep["ORBITAL_TEST_KEEP"] = "1"
    r_keep = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=env_keep, capture_output=True, text=True, timeout=15,
    )
    keep_dir = r_keep.stdout.strip()
    try:
        check("ORBITAL_TEST_KEEP=1 preserves temp_base() after exit",
              r_keep.returncode == 0 and bool(keep_dir) and os.path.isdir(keep_dir),
              keep_dir or r_keep.stderr.strip())
    finally:
        if keep_dir and os.path.exists(keep_dir):
            shutil.rmtree(keep_dir, ignore_errors=True)


def main():
    decoy = HTTPServer(("127.0.0.1", 0), Decoy)
    decoy_port = decoy.server_address[1]
    threading.Thread(target=decoy.serve_forever, daemon=True).start()

    try:
        # ---------------------------------------------------- identity
        live = OwnedChild([sys.executable, "-c", SLEEPER])
        try:
            Decoy.node = "stale-engine"
            ok, why = wait_http_identity(live, decoy_port, "mine", timeout=1.5)
            check("a responder with the wrong node id is rejected", ok is False, why)
            check("the rejection names what answered",
                  "stale-engine" in why and str(decoy_port) in why, why)

            Decoy.node = "mine"
            ok, why = wait_http_identity(live, decoy_port, "mine", timeout=5)
            check("a responder with the right node id is accepted", ok is True, why)
        finally:
            live.stop()

        # -------------------------------------------------- early exit
        dead = OwnedChild([sys.executable, "-c", "import sys; sys.exit(7)"])
        dead.proc.wait(timeout=10)  # it has exited before the wait begins
        Decoy.node = "mine"  # even a perfect answer must not hide a dead child
        started = time.time()
        ok, why = wait_http_identity(dead, decoy_port, "mine", timeout=20)
        took = time.time() - started
        check("a child that exits at startup fails the wait quickly",
              ok is False and took < 5, f"{took:.1f}s")
        check("the failure carries the exit code", "code 7" in why, why)
        check("wait_port gives up on an exited child",
              wait_port(dead, decoy_port, timeout=5) is False)
        dead.stop()

        crash_dir = tempfile.mkdtemp(prefix="orbtest_crash_")
        crash = os.path.join(crash_dir, "crash.py")
        with open(crash, "w") as fh:
            fh.write("import sys; sys.exit(3)\n")
        fs = FakeServer(crash, "FAKE_X")
        try:
            ok, why = fs.wait_ready(timeout=10)
            check("FakeServer reports a script that exits before binding",
                  ok is False and "code 3" in why, why)
        finally:
            fs.stop()
            os.remove(crash)
            os.rmdir(crash_dir)

        # ------------------------------------------------- tree teardown
        pid_file = os.path.join(tempfile.mkdtemp(prefix="orbtest_pid_"), "gc.pid")
        parent = OwnedChild([sys.executable, "-c", PARENT, pid_file])
        grandchild = read_pid(pid_file)
        check("the test child started a grandchild", grandchild is not None,
              f"parent {parent.proc.pid}, grandchild {grandchild}")
        check("both are running before stop()",
              pid_alive(parent.proc.pid) and grandchild is not None
              and pid_alive(grandchild))
        parent.stop()
        time.sleep(0.5)  # the OS needs a moment to reap on a busy host
        check("stop() ends the child", not pid_alive(parent.proc.pid))
        check("stop() ends the child's children too",
              grandchild is not None and not pid_alive(grandchild),
              f"grandchild {grandchild}")
        check("a listener stop() does not own is untouched", listening(decoy_port))
        parent.stop()
        check("stop() is safe to call twice", True)
        os.remove(pid_file)
        os.rmdir(os.path.dirname(pid_file))

        # ------------------------------------- never kill what we don't own
        bystander = OwnedChild([sys.executable, "-c", SLEEPER])
        gone = OwnedChild([sys.executable, "-c", "pass"])
        gone.proc.wait(timeout=10)
        # Model a stale pid: a child that has already exited, with another
        # process's pid recorded behind it. stop() must not touch that pid.
        gone.extra_pids.add(bystander.proc.pid)
        gone.stop()
        check("stop() on an exited child leaves other processes alone",
              pid_alive(bystander.proc.pid), f"pid {bystander.proc.pid}")
        bystander.stop()
        check("the bystander is still stopped by its own owner",
              not pid_alive(bystander.proc.pid))

        # ----------------------------------------- a real fake, port 0
        fake = FakeServer(os.path.join(ROOT, "tests", "fake_ollama.py"), "FAKE_OLLAMA")
        try:
            ok, why = fake.wait_ready()
            check("fake_ollama starts on a port the OS chose",
                  ok and fake.port not in (None, 11434, 0), why or f"port {fake.port}")
            if ok:
                with urllib.request.urlopen(fake.url + "/api/tags", timeout=5) as resp:
                    models = json.loads(resp.read().decode()).get("models", [])
                check("the fake answers on that port", bool(models), str(models)[:60])
        finally:
            port = fake.port
            fake.stop()
        check("FakeServer.stop() frees the port",
              port is not None and not listening(port))
        check("FakeServer.stop() removes its ready-file directory",
              not os.path.exists(fake.dir))

        a, b = unused_ports(2)
        check("unused_ports returns distinct ports", a != b, f"{a}, {b}")

        containment_checks()
    finally:
        decoy.shutdown()
        decoy.server_close()

    passed = sum(1 for _, ok in results if ok)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
