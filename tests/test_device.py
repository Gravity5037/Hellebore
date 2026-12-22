"""Tests for core/device.py (device self-identification & Tailscale IP detection)."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tests._isolation import temp_base  # noqa: E402

BASE = temp_base("device")
os.environ["ORBITAL_BASE"] = BASE
os.environ["ORBITAL_QUIET"] = "1"

from core import device, engine  # noqa: E402

results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


def main():
    # --------------------------------------------------- Tailscale & LAN IP helpers
    for ip in ("100.64.0.1", "100.106.101.72", "100.122.103.64", "100.92.104.7", "100.127.255.254"):
        check(f"is_tailscale_ip accepts {ip}", device.is_tailscale_ip(ip))

    for ip in ("100.63.255.255", "100.128.0.1", "192.168.1.151", "127.0.0.1", "", "not-an-ip"):
        check(f"is_tailscale_ip rejects {ip!r}", not device.is_tailscale_ip(ip))

    check("is_lan_ip accepts private LAN IP", device.is_lan_ip("192.168.1.151"))
    check("is_lan_ip accepts 10.x IP", device.is_lan_ip("10.0.0.5"))
    check("is_lan_ip rejects loopback", not device.is_lan_ip("127.0.0.1"))
    check("is_lan_ip rejects link-local", not device.is_lan_ip("169.254.10.2"))
    check("is_lan_ip rejects Tailscale CGNAT", not device.is_lan_ip("100.106.101.72"))
    check("is_lan_ip rejects netmasks", not device.is_lan_ip("255.255.255.0"))
    check("is_lan_ip rejects broadcast", not device.is_lan_ip("10.0.0.255"))

    ifconfig_sample = (
        "wlan0: flags=4163<UP,BROADCAST,RUNNING>\n"
        "        inet 10.0.0.195  netmask 255.255.255.0  broadcast 10.0.0.255\n"
        "tun0: flags=4305<UP,POINTOPOINT,RUNNING>\n"
        "        inet 100.92.104.7  netmask 255.255.255.255\n"
    )
    parsed_inet = device._extract_inet_ipv4s(ifconfig_sample)
    check("_extract_inet_ipv4s ignores netmask and broadcast",
          parsed_inet == ["10.0.0.195", "100.92.104.7"], str(parsed_inet))

    mem_sample = "MemTotal:       12288000 kB\nMemFree:         2048000 kB\nMemAvailable:    6144000 kB\n"
    mem = device.parse_proc_meminfo(mem_sample)
    check("parse_proc_meminfo computes RAM GB and pct",
          mem.get("ram_total_gb") == 11.72 and mem.get("ram_pct") == 50.0, str(mem))

    apk_data = device.read_apk_telemetry(env={
        "ORBITAL_ANDROID_TELEMETRY": '{"manufacturer":"samsung","model":"SM-S938U","battery":{"pct":84,"status":"DISCHARGING"}}'
    })
    check("read_apk_telemetry parses native APK JSON bridge",
          apk_data.get("model") == "SM-S938U" and apk_data.get("battery", {}).get("pct") == 84,
          str(apk_data))

    # --------------------------------------------------- Windows CIM classification
    desk = device.classify_windows_payload({
        "manufacturer": "Gigabyte Technology Co., Ltd.",
        "model": "Z97X-Gaming 5",
        "pc_system_type": 1,
        "battery_count": 0,
        "ips": ["192.168.1.151", "100.106.101.72"],
    })
    check("Windows desktop classified as desktop", desk["form_factor"] == "desktop", str(desk))
    check("Windows desktop has_battery is False", desk["has_battery"] is False)
    check("Windows payload preserves IPs", desk["ips"] == ["192.168.1.151", "100.106.101.72"])

    lap = device.classify_windows_payload({
        "manufacturer": "HP",
        "model": "HP ENVY x360 Convertible 15m-ed1xxx",
        "pc_system_type": 2,
        "battery_count": 1,
        "ips": "100.122.103.64",
    })
    check("Windows convertible classified as laptop", lap["form_factor"] == "laptop", str(lap))
    check("Windows laptop has_battery is True", lap["has_battery"] is True)
    check("Windows single-string IP normalized to list", lap["ips"] == ["100.122.103.64"])

    kw_lap = device.classify_windows_payload({
        "manufacturer": "Lenovo",
        "model": "ThinkPad X1 Carbon",
        "pc_system_type": 0,
        "battery_count": None,
        "ips": [],
    })
    check("Windows keyword fallback detects laptop", kw_lap["form_factor"] == "laptop")

    # --------------------------------------------------- Android / Termux detection
    check("is_android_env detects TERMUX_VERSION",
          device.is_android_env(env={"TERMUX_VERSION": "0.119.0"}, build_prop_exists=False))
    check("is_android_env detects ANDROID_ROOT",
          device.is_android_env(env={"ANDROID_ROOT": "/system"}, build_prop_exists=False))
    check("is_android_env false on non-Android",
          not device.is_android_env(env={}, build_prop_exists=False))

    s25 = device.classify_android_props(
        manufacturer="samsung",
        model="SM-S938U",
        market_name="Galaxy S25 Ultra",
    )
    check("Android classified as phone", s25["form_factor"] == "phone" and s25["has_battery"] is True)
    check("Android prefers market_name when present", s25["model"] == "Galaxy S25 Ultra", s25["model"])

    s25_fallback = device.classify_android_props(manufacturer="samsung", model="SM-S938U")
    check("Android falls back to ro.product.model", s25_fallback["model"] == "SM-S938U")

    # --------------------------------------------------- Role inference
    gpu_1080 = {
        "detected": True,
        "primary": "NVIDIA GeForce GTX 1080",
        "vram_total_gb": 8.0,
        "devices": [{"name": "NVIDIA GeForce GTX 1080", "vram_total_gb": 8.0, "source": "nvidia-smi"}],
    }
    gpu_igpu = {
        "detected": True,
        "devices": [{"name": "Intel Iris Xe", "vram_total_gb": 1.0, "source": "wmi"}],
    }
    check("phone role is mobile", device.classify_role("phone", env={}) == "mobile")
    check("desktop with GTX 1080 is gpu-hub",
          device.classify_role("desktop", gpu_summary=gpu_1080, env={}) == "gpu-hub")
    check("desktop without strong GPU is desktop",
          device.classify_role("desktop", gpu_summary={"detected": False}, env={}) == "desktop")
    check("laptop with iGPU is workstation",
          device.classify_role("laptop", gpu_summary=gpu_igpu, env={}) == "workstation")
    check("ORBITAL_NODE_ROLE overrides inferred role",
          device.classify_role("laptop", env={"ORBITAL_NODE_ROLE": "custom-edge"}) == "custom-edge")

    # --------------------------------------------------- ORBITAL_TAILSCALE_IP override
    old_ts = os.environ.get("ORBITAL_TAILSCALE_IP")
    try:
        os.environ["ORBITAL_TAILSCALE_IP"] = "100.92.104.7"
        ts_ip, lan = device._detect_network_ips(extra_ips=["192.168.1.50"])
        check("ORBITAL_TAILSCALE_IP override sets tailscale_ip", ts_ip == "100.92.104.7", str(ts_ip))
        check("LAN IPs still separated when override set", lan == ["192.168.1.50"], str(lan))

        os.environ["ORBITAL_TAILSCALE_IP"] = "192.168.1.99"  # not Tailscale CGNAT
        ts_bad, _ = device._detect_network_ips(extra_ips=["192.168.1.50", "100.106.101.72"])
        check("invalid ORBITAL_TAILSCALE_IP is ignored", ts_bad != "192.168.1.99", str(ts_bad))
    finally:
        if old_ts is None:
            os.environ.pop("ORBITAL_TAILSCALE_IP", None)
        else:
            os.environ["ORBITAL_TAILSCALE_IP"] = old_ts

    # --------------------------------------------------- Live host probe & engine.telemetry()
    device.clear_cache()
    live = device.summary(force=True)
    required = ("hostname", "node_id", "os", "arch", "form_factor", "role",
                "tailscale_ip", "tailscale_online", "lan_ips", "label")
    check("live device.summary() has all required keys",
          all(k in live for k in required),
          f"label={live.get('label')}, role={live.get('role')}, ts={live.get('tailscale_ip')}")
    check("live device.summary() reports non-empty hostname", bool(live.get("hostname")))
    check("live device.summary() returns cached copy on repeat call",
          device.summary().get("hostname") == live.get("hostname"))

    tel = engine.telemetry()
    check("engine.telemetry() includes device block",
          isinstance(tel.get("device"), dict) and "form_factor" in tel["device"],
          str(tel.get("device", {}).get("label")))

    passed = sum(1 for _, ok in results if ok)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
