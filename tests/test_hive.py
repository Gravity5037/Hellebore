"""End-to-end Private Hive tests: auth gates, SSRF guard, multi-node relay & sync.

Spawns two real engine nodes (node-hub and node-phone) on OS-chosen ports with
isolated temp roots and a shared ORBITAL_MESH_SECRET, then proves:
  1. Private-host SSRF guard & Tailscale origin validation
  2. Admin/owner login gate (unauthenticated -> 401, member -> 403, owner -> 200)
  3. Node-to-node X-Hive-Secret authentication (wrong -> 401, valid -> 200)
  4. Live multi-node roster with device telemetry
  5. Cross-node prompt execution (/api/hive/ask -> /api/hive/exec)
  6. Cross-node messaging (/api/hive/message -> /api/hive/inbox)
  7. Cross-node CRDT state sync (/api/hive/sync -> /api/hive/state)
  8. Hive UI panel present behind owner login
"""

import http.cookiejar
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tests._isolation import (  # noqa: E402
    OwnedChild, temp_base, unused_ports, wait_http_identity,
)

os.environ["ORBITAL_BASE"] = temp_base("hive_unit")
os.environ["ORBITAL_QUIET"] = "1"

from core import hive  # noqa: E402

SECRET = "hive-test-secret-998877"
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


def http_req(base_url, path, method="GET", body=None, headers=None, opener=None):
    url = base_url + path
    data = None
    hdrs = dict(headers or {})
    if body is not None:
        if isinstance(body, bytes):
            data = body
        elif isinstance(body, str):
            data = body.encode("utf-8")
        else:
            data = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
    r = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    open_fn = opener.open if opener is not None else urllib.request.urlopen
    try:
        with open_fn(r, timeout=15) as resp:
            raw = resp.read()
            ct = resp.headers.get("Content-Type", "")
            parsed = json.loads(raw.decode("utf-8") or "{}") if "json" in ct else raw.decode("utf-8", errors="replace")
            return resp.status, parsed, dict(resp.headers)
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            parsed = json.loads(raw.decode("utf-8") or "{}")
        except ValueError:
            parsed = raw.decode("utf-8", errors="replace")
        return exc.code, parsed, dict(exc.headers)


def login_opener(base_url, username, password):
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    form = urllib.parse.urlencode({"username": username, "password": password}).encode("utf-8")
    req = urllib.request.Request(
        base_url + "/login",
        data=form,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    with opener.open(req, timeout=10) as resp:
        resp.read()
    return opener


def main():
    # --------------------------------------------------- 1. SSRF & origin guards
    check("normalize_peer_url accepts Tailscale IP",
          hive.normalize_peer_url("100.106.101.72:5000") == "http://100.106.101.72:5000")
    check("normalize_peer_url accepts .ts.net host",
          hive.normalize_peer_url("https://bigbitch.tail123.ts.net") == "https://bigbitch.tail123.ts.net:443")
    check("normalize_peer_url accepts LAN IP",
          hive.normalize_peer_url("http://192.168.1.151:5000") == "http://192.168.1.151:5000")
    check("normalize_peer_url accepts loopback",
          hive.normalize_peer_url("http://127.0.0.1:5000") == "http://127.0.0.1:5000")

    for bad in ("https://evil.example", "http://8.8.8.8:5000", "file:///etc/passwd", ""):
        try:
            hive.normalize_peer_url(bad)
            check(f"normalize_peer_url rejects {bad!r}", False, "no exception")
        except ValueError:
            check(f"normalize_peer_url rejects {bad!r}", True)

    check("Tailscale IP origin is allowed", hive.is_allowed_hive_origin("http://100.92.104.7:5000"))
    check("Tailscale .ts.net origin is allowed", hive.is_allowed_hive_origin("https://bigbitch.tail99.ts.net"))
    check("Public foreign origin is rejected", not hive.is_allowed_hive_origin("https://evil.example"))

    # --------------------------------------------------- 2. Two live engine nodes
    port_a, port_b = unused_ports(2)
    base_a = temp_base("hive_node_a")
    base_b = temp_base("hive_node_b")
    url_a = f"http://127.0.0.1:{port_a}"
    url_b = f"http://127.0.0.1:{port_b}"

    dead_ollama = f"http://127.0.0.1:{unused_ports(1)[0]}"
    dead_comfy = f"http://127.0.0.1:{unused_ports(1)[0]}"

    def node_env(base, port, node_id):
        env = dict(os.environ)
        env["ORBITAL_BASE"] = base
        env["ORBITAL_ENGINE_HOST"] = "127.0.0.1"
        env["ORBITAL_ENGINE_PORT"] = str(port)
        env["ORBITAL_NODE_ID"] = node_id
        env["ORBITAL_MESH_SECRET"] = SECRET
        env["ORBITAL_OLLAMA"] = dead_ollama
        env["ORBITAL_COMFY"] = dead_comfy
        env["ORBITAL_PEERS"] = ""
        env["ORBITAL_HIVE_PEERS"] = ""
        env["ORBITAL_QUIET"] = "1"
        return env

    node_a = OwnedChild([sys.executable, "-m", "core.engine"], cwd=ROOT, env=node_env(base_a, port_a, "node-hub"))
    node_b = OwnedChild([sys.executable, "-m", "core.engine"], cwd=ROOT, env=node_env(base_b, port_b, "node-phone"))

    try:
        up_a, why_a = wait_http_identity(node_a, port_a, "node-hub", timeout=30)
        up_b, why_b = wait_http_identity(node_b, port_b, "node-phone", timeout=30)
        check("node-hub came up", up_a, why_a)
        check("node-phone came up", up_b, why_b)
        if not (up_a and up_b):
            return 1

        # Create owner + member accounts on node-hub to test admin login gate.
        st1, b1, _ = http_req(
            url_a, "/signup", "POST",
            body=urllib.parse.urlencode({"username": "jayowner", "password": "OwnerPassword123!"}),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        check("owner account created on node-hub", st1 == 200 and b1.get("username") == "jayowner", str(b1)[:60])

        st2, b2, _ = http_req(
            url_a, "/signup", "POST",
            body=urllib.parse.urlencode({"username": "guestmem", "password": "MemberPassword123!"}),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        check("member account created on node-hub", st2 == 200 and b2.get("username") == "guestmem", str(b2)[:60])

        # Auth gate checks on /api/hive/nodes
        st, _, _ = http_req(url_a, "/api/hive/nodes")
        check("unauthenticated hive request returns 401", st == 401, f"got {st}")

        st, _, _ = http_req(url_a, "/api/hive/nodes", headers={"X-Hive-Secret": "wrong-secret"})
        check("wrong X-Hive-Secret returns 401", st == 401, f"got {st}")

        member_op = login_opener(url_a, "guestmem", "MemberPassword123!")
        st, _, _ = http_req(url_a, "/api/hive/nodes", opener=member_op)
        check("logged-in member is refused hive control (403)", st == 403, f"got {st}")

        owner_op = login_opener(url_a, "jayowner", "OwnerPassword123!")
        st, body, hdrs = http_req(
            url_a, "/api/hive/nodes",
            headers={"Origin": "http://100.92.104.7:5000"},
            opener=owner_op,
        )
        check("logged-in owner accesses hive roster (200)", st == 200 and body.get("self") == "node-hub", f"got {st}")
        check("Tailscale Origin gets CORS header",
              hdrs.get("Access-Control-Allow-Origin") == "http://100.92.104.7:5000",
              str(hdrs.get("Access-Control-Allow-Origin")))

        st, _, hdrs_bad = http_req(
            url_a, "/api/hive/nodes",
            headers={"Origin": "https://evil.example"},
            opener=owner_op,
        )
        check("foreign Origin gets no CORS header", "Access-Control-Allow-Origin" not in hdrs_bad)

        st, card, _ = http_req(url_b, "/api/hive/card", headers={"X-Hive-Secret": SECRET})
        check("valid X-Hive-Secret reads peer card",
              st == 200 and card.get("node_id") == "node-phone" and isinstance(card.get("device"), dict),
              str(card.get("device", {}).get("label")))

        # Owner UI contains Hive panel + secret pairing + update + login controls
        st, html, _ = http_req(url_a, "/", opener=owner_op)
        check("authenticated owner UI injects Hive panel",
              st == 200 and 'id="hive-panel"' in html and 'id="hive-open"' in html
              and 'id="hive-secret-input"' in html and 'id="hive-update-btn"' in html
              and 'id="hive-login-btn"' in html)

        # GET /login renders the login/signup page directly (works even before accounts exist)
        st_login, login_html, _ = http_req(url_b, "/login")
        check("GET /login serves login/signup page before accounts exist",
              st_login == 200 and 'id="signup"' in login_html and 'id="signin"' in login_html,
              f"got {st_login}")

        # Hive secret update gate
        st, _, _ = http_req(url_a, "/api/hive/secret", "POST", body={"secret": "short"}, opener=owner_op)
        check("short hive secret is rejected (400)", st == 400, f"got {st}")
        st, _, _ = http_req(url_a, "/api/hive/secret", "POST", body={"secret": SECRET}, opener=member_op)
        check("member cannot change hive secret (403)", st == 403, f"got {st}")
        st, sec_res, _ = http_req(url_a, "/api/hive/secret", "POST", body={"secret": SECRET}, opener=owner_op)
        check("owner can save hive secret without echoing it",
              st == 200 and sec_res.get("ok") is True and SECRET not in json.dumps(sec_res),
              str(sec_res))

        # Add node-phone as peer of node-hub and inspect roster
        st, add_res, _ = http_req(url_a, "/api/hive/peers/add", "POST", body={"url": url_b}, opener=owner_op)
        check("owner adds node-phone peer", st == 200 and add_res.get("ok") is True, str(add_res))

        st, roster_res, _ = http_req(url_a, "/api/hive/nodes?force=1", opener=owner_op)
        node_map = {n["node_id"]: n for n in roster_res.get("nodes", [])}
        check("roster sees both node-hub and online node-phone",
              "node-hub" in node_map and "node-phone" in node_map and node_map["node-phone"].get("online") is True,
              str(list(node_map)))

        # Cross-node ask (node-hub -> node-phone)
        st, ask_res, _ = http_req(
            url_a, "/api/hive/ask", "POST",
            body={"target": "node-phone", "prompt": "hello from hub", "llm": False},
            opener=owner_op,
        )
        check("cross-node /api/hive/ask executes on node-phone",
              st == 200 and ask_res.get("local") is False and ask_res.get("node") == "node-phone"
              and ask_res.get("meta", {}).get("kind") == "echo",
              str(ask_res)[:90])

        # Cross-node broadcast message
        st, msg_res, _ = http_req(
            url_a, "/api/hive/message", "POST",
            body={"target": "all", "text": "sync check"},
            opener=owner_op,
        )
        check("cross-node broadcast delivers to node-phone",
              st == 200 and "node-phone" in (msg_res.get("delivered") or []),
              str(msg_res))

        st, inbox_b, _ = http_req(url_b, "/api/hive/messages", headers={"X-Hive-Secret": SECRET})
        texts = [m.get("text") for m in inbox_b.get("messages", [])]
        check("node-phone inbox received broadcast note", "sync check" in texts, str(texts))

        # Seed a message on node-phone and sync it into node-hub
        st, _, _ = http_req(
            url_b, "/api/hive/exec", "POST",
            body={"from": "phone-user", "prompt": "remote memory item", "llm": False},
            headers={"X-Hive-Secret": SECRET},
        )
        # Also write directly via /api/chat on node-phone using its bearer token
        tok_b = open(os.path.join(base_b, "state", "engine.token"), "r", encoding="utf-8").read().strip()
        http_req(
            url_b, "/api/chat", "POST",
            body={"prompt": "phone-only memory", "llm": False},
            headers={"Authorization": f"Bearer {tok_b}"},
        )
        st, sync_res, _ = http_req(
            url_a, "/api/hive/sync", "POST",
            body={"target": "node-phone", "strategy": "merge"},
            opener=owner_op,
        )
        check("cross-node CRDT state sync merges records from node-phone",
              st == 200 and sync_res.get("after", 0) > sync_res.get("before", 0),
              str(sync_res)[:90])

    finally:
        for child in (node_a, node_b):
            child.stop()

    passed = sum(1 for _, ok in results if ok)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
