"""Full-stack test: supervisor brings up engine + mesh, both answer.

This is the closest thing to "does Orbital actually boot" that can run
without a Windows host.
"""

import json
import os
import shutil
import sys
import urllib.error
import urllib.request
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tests._isolation import (  # noqa: E402
    FakeServer, OwnedChild, unused_ports, wait_http_identity, wait_port,
)

BASE = "/tmp/orbtest_full"
PORTS = {}  # filled in by main(): the ports this run really uses
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


def get(path, token=None):
    r = urllib.request.Request(f"http://127.0.0.1:{PORTS['engine']}{path}")
    if token:
        r.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(r, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, {}
    except Exception as e:
        return 0, {"_err": str(e)}


def main():
    shutil.rmtree(BASE, ignore_errors=True)
    os.makedirs(BASE, exist_ok=True)

    # The test process itself must use the same data root as the supervisor
    # it spawns, otherwise it reads a different token file and log dir.
    os.environ["ORBITAL_BASE"] = BASE

    env = dict(os.environ)
    env["ORBITAL_BASE"] = BASE
    env["ORBITAL_QUIET"] = "1"
    env["ORBITAL_PEERS"] = ""  # no peers; we just need the listener up

    # Ports the OS chose, and an identity only this run's engine can answer
    # with: /api/ping reports the node id, so a stale engine from an earlier
    # run (or any other program) cannot satisfy the wait below.
    PORTS["engine"], PORTS["mesh"] = unused_ports(2)
    nonce = uuid.uuid4().hex
    env["ORBITAL_ENGINE_PORT"] = str(PORTS["engine"])
    env["ORBITAL_MESH_PORT"] = str(PORTS["mesh"])
    env["ORBITAL_NODE_ID"] = nonce

    fake = FakeServer(os.path.join(ROOT, "tests", "fake_ollama.py"), "FAKE_OLLAMA")
    sup = None

    try:
        fake_up, fake_why = fake.wait_ready()
        if not fake_up:
            raise SystemExit(f"the fake Ollama did not start: {fake_why}")
        env["ORBITAL_OLLAMA"] = fake.url

        sup = OwnedChild([sys.executable, "-m", "core.supervisor"], cwd=ROOT, env=env)

        up, up_why = wait_http_identity(sup, PORTS["engine"], nonce, timeout=30)
        check("supervisor brought the engine up", up, up_why)

        from core import auth

        token = auth.get_token()
        st, body = get("/api/telemetry", token)
        check("telemetry answers through the supervisor",
              st == 200 and "cpu_pct" in body, f"status={st}")

        st, body = get("/api/logs?name=engine", token)
        check("log endpoint returns real lines",
              st == 200 and len(body.get("lines", [])) > 0,
              f"{len(body.get('lines', []))} lines")

        # mesh listener
        import socket

        reachable = wait_port(sup, PORTS["mesh"], timeout=10)
        check("mesh listener is up", reachable, f"port {PORTS['mesh']}")

        # engine bound to loopback only
        s = socket.socket()
        s.settimeout(2)
        try:
            s.connect(("127.0.0.1", PORTS["engine"]))
            loopback = True
        except Exception:
            loopback = False
        finally:
            s.close()
        check("engine is reachable on loopback", loopback)

    finally:
        # The whole tree, ours only. SIGTERM on Windows kills just the
        # supervisor, which never runs its own shutdown, and leaves the
        # engine and mesh holding their ports.
        for child in (sup, fake):
            if child is not None:
                child.stop()

    passed = sum(1 for _, ok in results if ok)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
