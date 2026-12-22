"""Device and private-hive network self-identification.

Reports which machine Hellebore / Orbital is running on (desktop GPU hub,
laptop workstation, Android/Termux phone, or Linux node) plus its Tailscale
private-hive IPv4 address (100.64.0.0/10) and LAN IPv4s.

Pure Python standard library only. Never raises out of summary(); hardware
identity is cached so repeated /api/telemetry polls stay fast.
"""

import ipaddress
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import threading
import time

from . import config, logutil

log = logutil.get_logger("device")

TAILSCALE_NET = ipaddress.IPv4Network("100.64.0.0/10")
CACHE_TTL = 60.0

_LAPTOP_CHASSIS_TYPES = {8, 9, 10, 11, 14, 30, 31, 32}
_LAPTOP_KEYWORDS = (
    "laptop", "notebook", "convertible", "x360", "thinkpad", "macbook",
    "zenbook", "vivobook", "surface", "spectre", "envy", "xps ", "ideapad",
    "yoga", "inspiron", "latitude", "elitebook", "probook", "gram",
)

_LOCK = threading.Lock()
_CACHE = {"ts": 0.0, "data": None}


def clear_cache():
    """Drop the cached device summary (primarily for tests)."""
    with _LOCK:
        _CACHE["ts"] = 0.0
        _CACHE["data"] = None


def _run(argv, timeout=5):
    try:
        res = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=0x08000000 if os.name == "nt" else 0,
        )
        return res.stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""


def is_tailscale_ip(ip):
    """True when `ip` is a valid IPv4 address inside Tailscale's CGNAT block."""
    if not ip:
        return False
    try:
        addr = ipaddress.IPv4Address(str(ip).strip())
        return addr in TAILSCALE_NET
    except ValueError:
        return False


def is_lan_ip(ip):
    """True for usable non-loopback, non-link-local, non-Tailscale IPv4s."""
    if not ip:
        return False
    try:
        addr = ipaddress.IPv4Address(str(ip).strip())
    except ValueError:
        return False
    if (
        addr.is_loopback
        or addr.is_link_local
        or addr.is_unspecified
        or addr.is_multicast
        or addr.is_reserved
    ):
        return False
    octets = addr.packed
    if octets[0] == 255 or octets[3] == 255:
        return False
    if addr in TAILSCALE_NET:
        return False
    return True


def _extract_ipv4s(text):
    seen = []
    for match in re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text or ""):
        try:
            ip = str(ipaddress.IPv4Address(match))
        except ValueError:
            continue
        if ip not in seen:
            seen.append(ip)
    return seen


def _extract_inet_ipv4s(text):
    """Extract only interface addresses ('inet <ip>' / 'inet addr:<ip>'), ignoring netmasks/broadcast."""
    seen = []
    for match in re.findall(r"\binet(?:\s+addr:|\s+)((?:\d{1,3}\.){3}\d{1,3})\b", text or ""):
        try:
            ip = str(ipaddress.IPv4Address(match))
        except ValueError:
            continue
        if ip not in seen:
            seen.append(ip)
    return seen


def _detect_network_ips(extra_ips=None):
    """Return (tailscale_ip, lan_ips) without making external network calls."""
    env_ts = os.environ.get("ORBITAL_TAILSCALE_IP", "").strip()
    ts_ip = env_ts if is_tailscale_ip(env_ts) else None

    candidates = list(extra_ips or [])

    if ts_ip is None and shutil.which("tailscale"):
        out = _run(["tailscale", "ip", "-4"], timeout=2)
        for ip in _extract_ipv4s(out):
            if is_tailscale_ip(ip):
                ts_ip = ip
                break

    if not candidates and os.name != "nt":
        if shutil.which("ip"):
            candidates.extend(_extract_inet_ipv4s(_run(["ip", "-4", "addr", "show"], timeout=2)))
        elif shutil.which("ifconfig"):
            candidates.extend(_extract_inet_ipv4s(_run(["ifconfig"], timeout=2)))

    if not candidates:
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                candidates.append(info[4][0])
        except OSError:
            pass

    lan_ips = []
    for ip in candidates:
        if ts_ip is None and is_tailscale_ip(ip):
            ts_ip = ip
        elif is_lan_ip(ip) and ip not in lan_ips:
            lan_ips.append(ip)

    return ts_ip, lan_ips


def classify_windows_payload(payload):
    """Pure parser for the Windows CIM JSON probe."""
    manufacturer = str(payload.get("manufacturer") or "").strip()
    model = str(payload.get("model") or "").strip()
    pc_type = payload.get("pc_system_type")
    try:
        pc_type = int(pc_type) if pc_type is not None else 0
    except (TypeError, ValueError):
        pc_type = 0

    battery_count = payload.get("battery_count")
    try:
        has_battery = int(battery_count) > 0 if battery_count is not None else None
    except (TypeError, ValueError):
        has_battery = None

    model_low = f"{manufacturer} {model}".lower()
    if pc_type == 2 or has_battery is True or any(k in model_low for k in _LAPTOP_KEYWORDS):
        form_factor = "laptop"
    elif pc_type in (1, 3, 4, 5, 6, 7) or manufacturer or model:
        form_factor = "desktop"
    else:
        form_factor = "unknown"

    raw_ips = payload.get("ips") or []
    if isinstance(raw_ips, str):
        raw_ips = [raw_ips]
    ips = [str(x).strip() for x in raw_ips if str(x).strip()]

    return {
        "manufacturer": manufacturer,
        "model": model,
        "form_factor": form_factor,
        "has_battery": has_battery,
        "ips": ips,
    }


def _probe_windows():
    ps = (
        "$cs = Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue | Select-Object -First 1; "
        "$bat = @(Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue).Count; "
        "$ips = @(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | "
        "Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' } | "
        "Select-Object -ExpandProperty IPAddress); "
        "[PSCustomObject]@{ manufacturer = if($cs){$cs.Manufacturer}else{''}; "
        "model = if($cs){$cs.Model}else{''}; "
        "pc_system_type = if($cs){$cs.PCSystemType}else{0}; "
        "battery_count = $bat; ips = $ips } | ConvertTo-Json -Compress"
    )
    out = _run(["powershell", "-NoProfile", "-Command", ps], timeout=5)
    if not out.strip():
        return {"manufacturer": "", "model": "", "form_factor": "unknown", "has_battery": None, "ips": []}
    try:
        payload = json.loads(out)
    except ValueError:
        return {"manufacturer": "", "model": "", "form_factor": "unknown", "has_battery": None, "ips": []}
    return classify_windows_payload(payload)


def is_android_env(env=None, build_prop_exists=None):
    """True when running on Android (e.g. inside Termux or Chaquopy APK)."""
    env = os.environ if env is None else env
    if (
        env.get("TERMUX_VERSION")
        or env.get("ANDROID_ROOT")
        or env.get("ANDROID_DATA")
        or env.get("ORBITAL_ANDROID_APK")
    ):
        return True
    if build_prop_exists is None:
        return os.path.exists("/system/build.prop")
    return bool(build_prop_exists)


def read_apk_telemetry(env=None):
    """Read native Android telemetry written by the Hellebore APK (if present)."""
    env = os.environ if env is None else env
    raw = env.get("ORBITAL_ANDROID_TELEMETRY", "").strip()
    if raw:
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
        except ValueError:
            pass
    path = env.get("ORBITAL_ANDROID_TELEMETRY_FILE", "").strip()
    if path and os.path.exists(path):
        try:
            data = json.load(open(path, "r", encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
    return {}


def parse_proc_meminfo(text):
    """Parse Linux/Android /proc/meminfo into {ram_total_gb, ram_used_gb, ram_pct}."""
    values = {}
    for line in (text or "").splitlines():
        parts = line.split(":")
        if len(parts) != 2:
            continue
        key = parts[0].strip()
        num = parts[1].strip().split()
        if num and num[0].isdigit():
            values[key] = int(num[0])  # kB
    total_kb = values.get("MemTotal")
    if not total_kb:
        return {}
    avail_kb = values.get("MemAvailable")
    if avail_kb is None:
        avail_kb = values.get("MemFree", 0) + values.get("Buffers", 0) + values.get("Cached", 0)
    used_kb = max(0, total_kb - avail_kb)
    return {
        "ram_total_gb": round(total_kb / (1024 ** 2), 2),
        "ram_used_gb": round(used_kb / (1024 ** 2), 2),
        "ram_pct": round((used_kb / total_kb) * 100.0, 1),
    }


def read_battery():
    """Read Android battery telemetry via APK bridge or Termux:API (best-effort)."""
    apk = read_apk_telemetry()
    if isinstance(apk.get("battery"), dict) and apk["battery"]:
        return apk["battery"]
    if shutil.which("termux-battery-status"):
        out = _run(["termux-battery-status"], timeout=3)
        if out.strip():
            try:
                raw = json.loads(out)
                return {
                    "pct": raw.get("percentage"),
                    "status": raw.get("status"),
                    "plugged": raw.get("plugged"),
                    "temp_c": raw.get("temperature"),
                }
            except ValueError:
                pass
    return None


def system_resources(base_dir=None):
    """Stdlib RAM and storage probe (fallback when psutil is absent, e.g. Android/Termux)."""
    info = {}
    if os.path.exists("/proc/meminfo"):
        info.update(parse_proc_meminfo(_read_text("/proc/meminfo")))
    target = base_dir or config.BASE_DIR
    try:
        du = shutil.disk_usage(target)
        if du.total > 0:
            info["storage_total_gb"] = round(du.total / (1024 ** 3), 2)
            info["storage_free_gb"] = round(du.free / (1024 ** 3), 2)
            info["storage_pct"] = round(((du.total - du.free) / du.total) * 100.0, 1)
    except OSError:
        pass
    bat = read_battery()
    if bat:
        info["battery"] = bat
    return info


def classify_android_props(manufacturer="", model="", market_name="", device_name="", android_version="", sdk=""):
    """Pure classifier for Android getprop / Build values."""
    manufacturer = (manufacturer or "").strip()
    model = (market_name or model or device_name or "").strip()
    return {
        "manufacturer": manufacturer,
        "model": model,
        "android_version": str(android_version or "").strip(),
        "android_sdk": str(sdk or "").strip(),
        "form_factor": "phone",
        "has_battery": True,
        "ips": [],
    }


def _probe_android():
    apk = read_apk_telemetry()

    def gp(prop):
        if not shutil.which("getprop"):
            return ""
        return _run(["getprop", prop], timeout=2).strip()

    hw = classify_android_props(
        manufacturer=apk.get("manufacturer") or gp("ro.product.manufacturer"),
        model=apk.get("model") or gp("ro.product.model"),
        market_name=apk.get("market_name") or gp("ro.product.marketname") or gp("ro.vendor.product.marketname"),
        device_name=apk.get("device") or gp("ro.product.device"),
        android_version=apk.get("android_version") or gp("ro.build.version.release"),
        sdk=apk.get("android_sdk") or gp("ro.build.version.sdk"),
    )
    if isinstance(apk.get("ips"), list):
        hw["ips"] = [str(x) for x in apk["ips"] if x]
    return hw


def _read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def _probe_unix():
    sys_name = platform.system()
    if sys_name == "Darwin":
        model = _run(["sysctl", "-n", "hw.model"], timeout=2).strip()
        is_lap = "macbook" in model.lower()
        return {
            "manufacturer": "Apple",
            "model": model,
            "form_factor": "laptop" if is_lap else "desktop",
            "has_battery": is_lap,
            "ips": [],
        }

    manufacturer = _read_text("/sys/class/dmi/id/sys_vendor")
    model = _read_text("/sys/class/dmi/id/product_name")
    chassis_raw = _read_text("/sys/class/dmi/id/chassis_type")
    try:
        chassis = int(chassis_raw)
    except ValueError:
        chassis = 0

    has_battery = None
    ps_dir = "/sys/class/power_supply"
    if os.path.isdir(ps_dir):
        try:
            entries = os.listdir(ps_dir)
            has_battery = any(e.upper().startswith("BAT") for e in entries)
        except OSError:
            has_battery = None

    low = f"{manufacturer} {model}".lower()
    if chassis in _LAPTOP_CHASSIS_TYPES or has_battery is True or any(k in low for k in _LAPTOP_KEYWORDS):
        form_factor = "laptop"
    elif manufacturer or model:
        form_factor = "desktop"
    else:
        form_factor = "linux-node"

    return {
        "manufacturer": manufacturer,
        "model": model,
        "form_factor": form_factor,
        "has_battery": has_battery,
        "ips": [],
    }


def classify_role(form_factor, gpu_summary=None, env=None):
    """Infer a node's hive role from its form factor and GPU capability."""
    env = os.environ if env is None else env
    override = env.get("ORBITAL_NODE_ROLE", "").strip()
    if override:
        return override

    if form_factor == "phone":
        return "mobile"

    has_strong_gpu = False
    if isinstance(gpu_summary, dict) and gpu_summary.get("detected"):
        top_vram = gpu_summary.get("vram_total_gb") or 0
        if top_vram >= 4.0:
            has_strong_gpu = True
        for g in gpu_summary.get("devices") or gpu_summary.get("gpus") or []:
            vram = g.get("vram_total_gb") or 0
            if g.get("source") in ("nvidia-smi", "torch") or vram >= 4.0:
                has_strong_gpu = True
                break

    if form_factor == "desktop" and has_strong_gpu:
        return "gpu-hub"
    if form_factor == "laptop":
        return "workstation"
    if form_factor == "desktop":
        return "desktop"
    return "node"


def _build_label(node_id, form_factor, manufacturer, model):
    hw = " ".join(part for part in (manufacturer, model) if part).strip()
    if hw:
        return f"{node_id} ({form_factor} — {hw})"
    return f"{node_id} ({form_factor})"


def detect(gpu_summary=None):
    """Run a fresh device + private-hive network probe (uncached)."""
    if is_android_env():
        hw = _probe_android()
        os_name = "Android"
    elif os.name == "nt":
        hw = _probe_windows()
        os_name = "Windows"
    else:
        hw = _probe_unix()
        os_name = platform.system()

    ts_ip, lan_ips = _detect_network_ips(extra_ips=hw.get("ips"))
    node_id = config.node_id()
    form_factor = hw.get("form_factor") or "unknown"
    role = classify_role(form_factor, gpu_summary=gpu_summary)
    manufacturer = hw.get("manufacturer") or ""
    model = hw.get("model") or ""

    res = {
        "hostname": socket.gethostname(),
        "node_id": node_id,
        "os": os_name,
        "arch": platform.machine(),
        "manufacturer": manufacturer,
        "model": model,
        "form_factor": form_factor,
        "role": role,
        "has_battery": hw.get("has_battery"),
        "tailscale_ip": ts_ip,
        "tailscale_online": ts_ip is not None,
        "lan_ips": lan_ips,
        "label": _build_label(node_id, form_factor, manufacturer, model),
    }
    if hw.get("android_version"):
        res["android_version"] = hw["android_version"]
    if hw.get("android_sdk"):
        res["android_sdk"] = hw["android_sdk"]
    bat = read_battery()
    if bat:
        res["battery"] = bat
    return res


def summary(gpu_summary=None, force=False):
    """Cached device summary for /api/telemetry and hive handshakes."""
    now = time.time()
    with _LOCK:
        if not force and _CACHE["data"] is not None and (now - _CACHE["ts"]) < CACHE_TTL:
            cached = dict(_CACHE["data"])
            if gpu_summary is not None:
                cached["role"] = classify_role(cached["form_factor"], gpu_summary=gpu_summary)
            return cached

    data = detect(gpu_summary=gpu_summary)
    with _LOCK:
        _CACHE["ts"] = now
        _CACHE["data"] = dict(data)
    return data


def main():
    from . import gpu as gpu_mod

    try:
        gpu_info = gpu_mod.summary()
    except Exception:
        gpu_info = None
    print(json.dumps(summary(gpu_summary=gpu_info, force=True), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
