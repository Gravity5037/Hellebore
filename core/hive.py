"""Private Hive — multi-node discovery, telemetry roster, relay, and state sync.

Connects Hellebore / Orbital nodes across any Wi-Fi or cellular network over
Tailscale (100.64.0.0/10) or private LAN, authenticated by a shared hive secret
(ORBITAL_MESH_SECRET) for node-to-node calls and owner/admin login for browser
control.

Pure Python standard library only. Never proxies arbitrary public internet URLs:
peer URLs are restricted to loopback, RFC 1918 LAN, Tailscale CGNAT, or .ts.net.
"""

import concurrent.futures
import hmac
import ipaddress
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from . import config, device, logutil

log = logutil.get_logger("hive")

MAX_MESSAGES = 100
ROSTER_TTL = 5.0

_LOCK = threading.RLock()
_MESSAGES = []  # bounded ring buffer of cross-node messages
_ROSTER_CACHE = {"ts": 0.0, "nodes": None}


def peers_file():
    return os.path.join(config.STATE_DIR, "hive_peers.json")


def secret_file():
    return os.path.join(config.STATE_DIR, "hive.secret")


def mesh_peers_file():
    return os.path.join(config.STATE_DIR, "mesh_peers.json")


def hive_secret(create=False):
    """Return the shared private-hive secret (env ORBITAL_MESH_SECRET or state file)."""
    env = os.environ.get("ORBITAL_MESH_SECRET", "").strip()
    if env:
        return env
    path = secret_file()
    if os.path.exists(path):
        try:
            val = open(path, "r", encoding="utf-8").read().strip()
            if val:
                return val
        except OSError:
            pass
    if not create:
        return ""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    val = secrets.token_hex(24)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(val + "\n")
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return val


def set_secret(raw_secret):
    """Persist a new shared private-hive secret (0o600) and refresh roster cache."""
    val = str(raw_secret or "").strip()
    if len(val) < 8:
        raise ValueError("hive secret must be at least 8 characters")
    path = secret_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(val + "\n")
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    os.environ["ORBITAL_MESH_SECRET"] = val
    with _LOCK:
        _ROSTER_CACHE["ts"] = 0.0
    return True


def check_secret(candidate):
    """Constant-time check for X-Hive-Secret header."""
    expected = hive_secret(create=False)
    if not expected or not candidate:
        return False
    return hmac.compare_digest(str(candidate).strip(), expected)


def is_private_hive_host(host):
    """Allow only loopback, RFC 1918 LAN, Tailscale CGNAT, or *.ts.net hosts."""
    if not host:
        return False
    h = str(host).strip().lower().rstrip(".")
    if h == "localhost" or h.endswith(".ts.net"):
        return True
    try:
        addr = ipaddress.ip_address(h)
    except ValueError:
        return False
    if addr.is_loopback or addr.is_private:
        return True
    if isinstance(addr, ipaddress.IPv4Address) and device.is_tailscale_ip(str(addr)):
        return True
    return False


def is_allowed_hive_origin(origin):
    """True when a browser Origin belongs to a Tailscale node (100.64/10 or *.ts.net)."""
    if not origin:
        return False
    try:
        parsed = urllib.parse.urlparse(origin)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return False
    if host.endswith(".ts.net"):
        return True
    return device.is_tailscale_ip(host)


def normalize_peer_url(raw):
    """Validate and normalize a peer engine HTTP URL, or raise ValueError."""
    text = str(raw or "").strip().rstrip("/")
    if not text:
        raise ValueError("peer URL is empty")
    if "://" not in text:
        text = "http://" + text
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported scheme '{parsed.scheme}'; use http or https")
    host = parsed.hostname
    if not host or not is_private_hive_host(host):
        raise ValueError(
            f"refusing non-private hive host {host!r}; use a Tailscale (100.x / .ts.net), LAN, or loopback address"
        )
    port = parsed.port or (443 if parsed.scheme == "https" else config.ENGINE_PORT)
    return f"{parsed.scheme}://{host}:{port}"


def _derive_from_ws_peers():
    """Turn ws://host:8765 entries in ORBITAL_PEERS into http://host:ENGINE_PORT."""
    out = []
    for raw in config.peers():
        try:
            p = urllib.parse.urlparse(raw)
            if p.hostname and is_private_hive_host(p.hostname):
                scheme = "https" if p.scheme == "wss" else "http"
                out.append(f"{scheme}://{p.hostname}:{config.ENGINE_PORT}")
        except ValueError:
            continue
    return out


def load_saved_peers():
    path = peers_file()
    if not os.path.exists(path):
        return []
    try:
        data = json.load(open(path, "r", encoding="utf-8"))
        if isinstance(data, list):
            return [str(x) for x in data if isinstance(x, str)]
        if isinstance(data, dict) and isinstance(data.get("peers"), list):
            return [str(x) for x in data["peers"] if isinstance(x, str)]
    except (OSError, ValueError):
        pass
    return []


def _save_peers(urls):
    path = peers_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"peers": urls}, fh, indent=2)
    os.replace(tmp, path)


def configured_peers():
    """Return deduplicated list of normalized private-hive peer HTTP URLs."""
    raw_list = []
    env_raw = os.environ.get("ORBITAL_HIVE_PEERS", "").strip()
    if env_raw:
        raw_list.extend(x.strip() for x in env_raw.split(",") if x.strip())
    raw_list.extend(_derive_from_ws_peers())
    raw_list.extend(load_saved_peers())

    seen = []
    for item in raw_list:
        try:
            norm = normalize_peer_url(item)
        except ValueError:
            continue
        if norm not in seen:
            seen.append(norm)
    return seen


def add_peer(raw_url):
    """Validate and persist a peer URL into state/hive_peers.json."""
    norm = normalize_peer_url(raw_url)
    with _LOCK:
        saved = load_saved_peers()
        if norm not in saved:
            saved.append(norm)
            _save_peers(saved)
        _ROSTER_CACHE["ts"] = 0.0
    return norm


def remove_peer(raw_url):
    """Remove a saved peer URL from state/hive_peers.json."""
    target = str(raw_url or "").strip().rstrip("/")
    try:
        target = normalize_peer_url(target)
    except ValueError:
        pass
    with _LOCK:
        saved = load_saved_peers()
        after = [u for u in saved if u.rstrip("/") != target]
        removed = len(after) != len(saved)
        if removed:
            _save_peers(after)
            _ROSTER_CACHE["ts"] = 0.0
    return removed


def load_mesh_peers():
    """Read live WebSocket peers recorded by core/mesh.py (if running)."""
    path = mesh_peers_file()
    if not os.path.exists(path):
        return {}
    try:
        data = json.load(open(path, "r", encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("peers"), dict):
            return data["peers"]
    except (OSError, ValueError):
        pass
    return {}


def self_card(telemetry_data=None):
    """Build this node's private-hive identity & capability card."""
    if telemetry_data is None:
        from . import engine as engine_mod

        telemetry_data = engine_mod.telemetry()

    dev = telemetry_data.get("device") or device.summary(gpu_summary=telemetry_data.get("gpu"))
    gpu_info = telemetry_data.get("gpu") or {}
    nuc = telemetry_data.get("nucleus") or {}
    ts_ip = dev.get("tailscale_ip")
    lan_ips = dev.get("lan_ips") or []
    host = ts_ip or (lan_ips[0] if lan_ips else config.ENGINE_HOST)
    url = f"http://{host}:{config.ENGINE_PORT}"

    return {
        "node_id": config.node_id(),
        "self": True,
        "online": True,
        "url": url,
        "device": dev,
        "gpu": gpu_info,
        "nucleus": nuc,
        "resources": {
            k: telemetry_data.get(k)
            for k in ("ram_pct", "ram_used_gb", "ram_total_gb", "cpu_pct", "battery")
            if telemetry_data.get(k) is not None
        },
        "capabilities": {
            "llm": bool(nuc.get("reachable")),
            "gpu": bool(gpu_info.get("detected")),
            "shell": bool(config.SHELL_ENABLED),
        },
        "ts": time.time(),
    }


def _http_json(url, method="GET", body=None, timeout=3.0):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    sec = hive_secret(create=False)
    if sec:
        req.add_header("X-Hive-Secret", sec)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8") or "{}")


def probe_peer(peer_url, timeout=2.5):
    """Fetch a peer node's /api/hive/card over Tailscale/LAN."""
    t0 = time.time()
    try:
        status, card = _http_json(f"{peer_url}/api/hive/card", method="GET", timeout=timeout)
        if status == 200 and isinstance(card, dict):
            card["self"] = False
            card["online"] = True
            card["url"] = peer_url
            card["latency_ms"] = round((time.time() - t0) * 1000, 1)
            return card
        return {
            "node_id": urllib.parse.urlparse(peer_url).hostname or peer_url,
            "self": False,
            "online": False,
            "url": peer_url,
            "error": f"HTTP {status}",
        }
    except urllib.error.HTTPError as exc:
        return {
            "node_id": urllib.parse.urlparse(peer_url).hostname or peer_url,
            "self": False,
            "online": False,
            "url": peer_url,
            "error": f"HTTP {exc.code}",
        }
    except Exception as exc:
        return {
            "node_id": urllib.parse.urlparse(peer_url).hostname or peer_url,
            "self": False,
            "online": False,
            "url": peer_url,
            "error": str(exc)[:120],
        }


def roster(force=False, telemetry_data=None):
    """Return this node + all configured HTTP peers + live mesh-only peers."""
    now = time.time()
    with _LOCK:
        if not force and _ROSTER_CACHE["nodes"] is not None and (now - _ROSTER_CACHE["ts"]) < ROSTER_TTL:
            return list(_ROSTER_CACHE["nodes"])

    me = self_card(telemetry_data=telemetry_data)
    peers = configured_peers()
    my_ips = {me["device"].get("tailscale_ip"), "127.0.0.1", "localhost"} | set(me["device"].get("lan_ips") or [])
    filtered = []
    for u in peers:
        p = urllib.parse.urlparse(u)
        if p.hostname in my_ips and (p.port or config.ENGINE_PORT) == config.ENGINE_PORT:
            continue
        filtered.append(u)

    nodes = [me]
    if filtered:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(filtered))) as pool:
            futs = [pool.submit(probe_peer, u) for u in filtered]
            for f in futs:
                nodes.append(f.result())

    # Merge in any WebSocket-only mesh peers not already represented.
    known_ids = {n.get("node_id") for n in nodes}
    for peer_id, info in load_mesh_peers().items():
        if peer_id in known_ids:
            continue
        nodes.append({
            "node_id": peer_id,
            "self": False,
            "online": True,
            "url": info.get("url") or "",
            "device": info.get("device") or {"form_factor": "unknown", "role": "node"},
            "transport": "mesh",
            "ts": info.get("ts") or now,
        })

    with _LOCK:
        _ROSTER_CACHE["ts"] = now
        _ROSTER_CACHE["nodes"] = list(nodes)
    return nodes


def find_node(target, force=False):
    """Look up a node in the roster by node_id or URL."""
    t = str(target or "").strip()
    if not t:
        return None
    for node in roster(force=force):
        if node.get("node_id") == t or node.get("url") == t.rstrip("/"):
            return node
    # Case-insensitive fallback on node_id.
    low = t.lower()
    for node in roster(force=force):
        if str(node.get("node_id", "")).lower() == low:
            return node
    return None


def record_message(sender, target, text, kind="note", meta=None):
    """Append a cross-node message to the bounded local hive inbox."""
    entry = {
        "id": secrets.token_hex(6),
        "ts": time.time(),
        "from": str(sender or "unknown"),
        "to": str(target or config.node_id()),
        "kind": str(kind or "note"),
        "text": str(text or ""),
        "meta": meta or {},
    }
    with _LOCK:
        _MESSAGES.append(entry)
        if len(_MESSAGES) > MAX_MESSAGES:
            del _MESSAGES[: len(_MESSAGES) - MAX_MESSAGES]
    return entry


def list_messages(limit=50):
    with _LOCK:
        return list(_MESSAGES[-max(1, int(limit)):])


def clear_messages():
    with _LOCK:
        _MESSAGES.clear()


def ask_node(target, prompt, use_llm=True, timeout=60.0):
    """Send a prompt to a target hive node (local or remote) and return its reply."""
    node = find_node(target)
    if node is None:
        # Allow targeting a raw private URL directly if valid.
        try:
            url = normalize_peer_url(target)
            node = {"node_id": target, "self": False, "online": True, "url": url}
        except ValueError as exc:
            raise ValueError(f"unknown hive node {target!r}: {exc}")

    if node.get("self"):
        from . import engine as engine_mod

        reply, meta = engine_mod.handle_prompt(prompt, use_llm=use_llm)
        return {
            "node": node["node_id"],
            "response": reply,
            "meta": meta,
            "local": True,
        }

    if not node.get("url"):
        raise RuntimeError(f"node {node['node_id']!r} has no HTTP endpoint")

    status, body = _http_json(
        f"{node['url']}/api/hive/exec",
        method="POST",
        body={
            "from": config.node_id(),
            "prompt": prompt,
            "llm": bool(use_llm),
        },
        timeout=timeout,
    )
    if status != 200:
        raise RuntimeError(body.get("error") or f"remote HTTP {status}")
    return {
        "node": body.get("node") or node["node_id"],
        "response": body.get("response", ""),
        "meta": body.get("meta") or {},
        "local": False,
    }


def send_message(target, text, kind="note", timeout=5.0):
    """Deliver a cross-node note to one peer, 'all' online peers, or self."""
    sender = config.node_id()
    if str(target).strip().lower() == "all":
        delivered = []
        failed = []
        record_message(sender, "all", text, kind=kind)
        for node in roster():
            if node.get("self") or not node.get("online") or not node.get("url"):
                continue
            try:
                _http_json(
                    f"{node['url']}/api/hive/inbox",
                    method="POST",
                    body={"from": sender, "to": node["node_id"], "text": text, "kind": kind},
                    timeout=timeout,
                )
                delivered.append(node["node_id"])
            except Exception as exc:
                failed.append({"node": node["node_id"], "error": str(exc)[:80]})
        return {"delivered": delivered, "failed": failed}

    node = find_node(target)
    if node is None:
        raise ValueError(f"unknown hive node {target!r}")
    if node.get("self"):
        msg = record_message(sender, node["node_id"], text, kind=kind)
        return {"delivered": [node["node_id"]], "failed": [], "message": msg}
    if not node.get("url"):
        raise RuntimeError(f"node {node['node_id']!r} has no HTTP endpoint")
    _http_json(
        f"{node['url']}/api/hive/inbox",
        method="POST",
        body={"from": sender, "to": node["node_id"], "text": text, "kind": kind},
        timeout=timeout,
    )
    record_message(sender, node["node_id"], text, kind=kind)
    return {"delivered": [node["node_id"]], "failed": []}


def sync_from_node(target, strategy="merge", timeout=15.0):
    """Pull a peer's OOSTATE.BIN snapshot and merge it into the local store."""
    node = find_node(target)
    if node is None:
        raise ValueError(f"unknown hive node {target!r}")
    if node.get("self"):
        return {"node": node["node_id"], "skipped": True, "reason": "cannot sync from self"}
    if not node.get("url"):
        raise RuntimeError(f"node {node['node_id']!r} has no HTTP endpoint")

    req = urllib.request.Request(f"{node['url']}/api/hive/state", method="GET")
    sec = hive_secret(create=False)
    if sec:
        req.add_header("X-Hive-Secret", sec)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()

    from . import engine as engine_mod

    st = engine_mod.store()
    before = len(st.messages)
    report = st.import_bytes(raw, strategy=strategy)
    engine_mod.save_state()
    after = len(st.messages)
    return {
        "node": node["node_id"],
        "bytes": len(raw),
        "before": before,
        "after": after,
        "report": report,
    }


def bind_host():
    """Choose the engine listen host: explicit env, or Tailscale IP when ORBITAL_HIVE=1."""
    explicit = os.environ.get("ORBITAL_ENGINE_HOST", "").strip()
    if explicit:
        return explicit
    if os.environ.get("ORBITAL_HIVE", "").strip().lower() in ("1", "true", "yes"):
        ts_ip = device.summary().get("tailscale_ip")
        if ts_ip:
            return ts_ip
    return config.ENGINE_HOST
