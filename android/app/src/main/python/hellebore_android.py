"""Android Chaquopy entrypoint for Hellebore.

Starts core.engine and core.mesh inside the Android Foreground Service process
(no subprocess spawning required) using the same core/ and gui/ files synced
from the GitHub repository root at APK build time.
"""

import asyncio
import os
import sys
import threading
import traceback

_STARTED = False
_LOCK = threading.Lock()


def start_node(
    base_dir,
    telemetry_file,
    node_id="android-node",
    hive_peers="",
    mesh_secret="",
    ollama_url="",
    comfy_url="",
    engine_port=5000,
    mesh_port=8765,
):
    global _STARTED
    with _LOCK:
        if _STARTED:
            return "already_running"
        _STARTED = True

    os.environ["ORBITAL_BASE"] = str(base_dir)
    os.environ["ORBITAL_ANDROID_APK"] = "1"
    os.environ["ORBITAL_ANDROID_TELEMETRY_FILE"] = str(telemetry_file)
    os.environ["ORBITAL_NODE_ID"] = str(node_id or "android-node")
    os.environ["ORBITAL_ENGINE_HOST"] = "127.0.0.1"
    os.environ["ORBITAL_ENGINE_PORT"] = str(engine_port)
    os.environ["ORBITAL_MESH_PORT"] = str(mesh_port)
    os.environ["ORBITAL_ENABLE_SHELL"] = "0"  # no Windows PowerShell on Android

    # Prefer self-updated core/ downloaded into base_dir/override/ over bundled APK files.
    override_dir = os.path.join(str(base_dir), "override")
    if os.path.isdir(os.path.join(override_dir, "core")) and override_dir not in sys.path:
        sys.path.insert(0, override_dir)

    if hive_peers:
        os.environ["ORBITAL_HIVE_PEERS"] = str(hive_peers)
    if mesh_secret:
        os.environ["ORBITAL_MESH_SECRET"] = str(mesh_secret)
    if ollama_url:
        os.environ["ORBITAL_OLLAMA"] = str(ollama_url)
    if comfy_url:
        os.environ["ORBITAL_COMFY"] = str(comfy_url)

    def _run_engine():
        try:
            from core import engine

            engine.serve()
        except Exception:
            traceback.print_exc()

    def _run_mesh():
        try:
            from core.mesh import Mesh

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            mesh = Mesh(node_id=os.environ["ORBITAL_NODE_ID"])
            loop.run_until_complete(mesh.start())
        except Exception:
            traceback.print_exc()

    threading.Thread(target=_run_engine, name="hellebore-engine", daemon=True).start()
    threading.Thread(target=_run_mesh, name="hellebore-mesh", daemon=True).start()
    return "started"
