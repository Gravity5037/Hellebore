"""Self-updater for Hellebore / Orbital across Android APK, Termux, and Windows.

Supports two safe modes from the same official GitHub repository:
  1. APK zip-override mode (ORBITAL_ANDROID_APK=1 or no .git directory):
     Downloads the branch zip from codeload.github.com/Gravity5037/Hellebore,
     verifies every member against zip-slip traversal, extracts ONLY core/*.py
     and gui/* into staging dirs, syntax-checks every .py file with py_compile,
     and atomically swaps base_dir/override/core + base_dir/gui.
  2. Git mode (Windows / Linux / Termux git clones):
     Checks remote HEAD on GitHub and fast-forwards with `git pull --ff-only`
     only when the working tree is clean.

Pure Python standard library only. Hardcoded to Gravity5037/Hellebore.
"""

import io
import json
import os
import py_compile
import re
import shutil
import stat
import subprocess
import time
import urllib.error
import urllib.request
import zipfile

from . import config, logutil

log = logutil.get_logger("updater")

REPO_OWNER = "Gravity5037"
REPO_NAME = "Hellebore"
DEFAULT_BRANCH = "feat/private-hive"
CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_BRANCH_RE = re.compile(r"^[A-Za-z0-9._/\-]{1,80}$")


def validate_branch(branch=None):
    b = str(branch or os.environ.get("ORBITAL_UPDATE_BRANCH") or "").strip()
    if not b:
        b = current_git_branch() or DEFAULT_BRANCH
    if not _BRANCH_RE.match(b) or ".." in b or b.startswith("/") or b.endswith("/"):
        raise ValueError(f"invalid branch name: {b!r}")
    return b


def version_file(base_dir=None):
    base = base_dir or config.BASE_DIR
    return os.path.join(base, "state", "update_version.json")


def is_apk_mode():
    if os.environ.get("ORBITAL_ANDROID_APK", "").strip().lower() in ("1", "true", "yes"):
        return True
    return not os.path.isdir(os.path.join(CODE_ROOT, ".git"))


def _git(args, cwd=None, timeout=20):
    res = subprocess.run(
        ["git", *args],
        cwd=cwd or CODE_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=0x08000000 if os.name == "nt" else 0,
    )
    return res.returncode, (res.stdout or "").strip(), (res.stderr or "").strip()


def current_git_branch():
    if not os.path.isdir(os.path.join(CODE_ROOT, ".git")):
        return ""
    try:
        rc, out, _ = _git(["branch", "--show-current"], timeout=5)
        return out if rc == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def local_version(base_dir=None):
    """Return {mode, sha, branch} for the currently running code."""
    vpath = version_file(base_dir)
    if is_apk_mode():
        if os.path.exists(vpath):
            try:
                data = json.load(open(vpath, "r", encoding="utf-8"))
                if isinstance(data, dict):
                    return {
                        "mode": "zip-override",
                        "sha": str(data.get("sha") or ""),
                        "branch": str(data.get("branch") or DEFAULT_BRANCH),
                        "updated_at": data.get("updated_at"),
                    }
            except (OSError, ValueError):
                pass
        return {"mode": "zip-override", "sha": "", "branch": DEFAULT_BRANCH, "updated_at": None}

    rc, sha, _ = _git(["rev-parse", "HEAD"], timeout=5)
    return {
        "mode": "git",
        "sha": sha if rc == 0 else "",
        "branch": current_git_branch() or DEFAULT_BRANCH,
        "updated_at": None,
    }


def fetch_remote_head(branch=None, timeout=8.0):
    """Query GitHub API for the latest commit on REPO_OWNER/REPO_NAME."""
    b = validate_branch(branch)
    url = f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/commits/{b}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "Hellebore-Updater/1",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    sha = str(data.get("sha") or "")
    commit = data.get("commit") or {}
    msg = str(commit.get("message") or "").splitlines()[0] if commit.get("message") else ""
    date = str((commit.get("committer") or {}).get("date") or "")
    return {"branch": b, "sha": sha, "short_sha": sha[:7], "message": msg, "date": date}


def check_update(branch=None, base_dir=None):
    """Compare local version against GitHub HEAD."""
    loc = local_version(base_dir)
    b = validate_branch(branch or loc.get("branch"))
    remote = fetch_remote_head(b)
    up_to_date = bool(loc["sha"] and remote["sha"] and loc["sha"].startswith(remote["sha"][:7]))
    return {
        "repo": f"{REPO_OWNER}/{REPO_NAME}",
        "branch": b,
        "mode": loc["mode"],
        "local_sha": loc["sha"],
        "local_short": loc["sha"][:7] if loc["sha"] else "bundled",
        "remote_sha": remote["sha"],
        "remote_short": remote["short_sha"],
        "remote_message": remote["message"],
        "remote_date": remote["date"],
        "update_available": not up_to_date,
    }


def _safe_join(root, rel_parts):
    """Join relative path parts under root, rejecting traversal or absolute segments."""
    if not rel_parts:
        raise ValueError("empty archive path")
    for part in rel_parts:
        if not part or part in (".", "..") or "\\" in part or "/" in part or ":" in part:
            raise ValueError(f"unsafe archive path component: {part!r}")
    root_real = os.path.normcase(os.path.realpath(root))
    dest = os.path.join(root, *rel_parts)
    dest_real = os.path.normcase(os.path.realpath(dest))
    if os.path.commonpath([dest_real, root_real]) != root_real:
        raise ValueError(f"archive path escapes root: {rel_parts!r}")
    return dest


def apply_zip_bytes(zip_bytes, base_dir=None, sha="", branch=DEFAULT_BRANCH):
    """Safely extract core/*.py and gui/* from a GitHub zipball into base_dir."""
    base = base_dir or config.BASE_DIR
    os.makedirs(base, exist_ok=True)

    stage_override = os.path.join(base, "override.new")
    stage_gui = os.path.join(base, "gui.new")
    shutil.rmtree(stage_override, ignore_errors=True)
    shutil.rmtree(stage_gui, ignore_errors=True)

    core_count = 0
    gui_count = 0
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                # Refuse symlinks inside zip archives.
                unix_mode = info.external_attr >> 16
                if stat.S_ISLNK(unix_mode):
                    raise ValueError(f"refusing symlink in archive: {info.filename}")

                parts = [p for p in info.filename.replace("\\", "/").split("/") if p]
                if len(parts) < 3:
                    continue
                # Strip GitHub top-level wrapper folder (e.g. Hellebore-feat-private-hive/).
                sub = parts[1:]
                top = sub[0]

                if top == "core" and sub[-1].endswith(".py"):
                    dest = _safe_join(stage_override, sub)
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with zf.open(info, "r") as src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    core_count += 1
                elif top == "gui":
                    dest = _safe_join(stage_gui, sub[1:])
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with zf.open(info, "r") as src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    gui_count += 1

        engine_py = os.path.join(stage_override, "core", "engine.py")
        if core_count == 0 or not os.path.exists(engine_py):
            raise ValueError("archive did not contain core/engine.py")

        # Syntax-check every Python file before replacing the live override tree.
        for dirpath, _dirnames, filenames in os.walk(stage_override):
            for fname in filenames:
                if fname.endswith(".py"):
                    py_compile.compile(os.path.join(dirpath, fname), doraise=True)

        # Atomic-ish swap with backup fallback for override/.
        live_override = os.path.join(base, "override")
        bak_override = os.path.join(base, "override.bak")
        shutil.rmtree(bak_override, ignore_errors=True)
        if os.path.exists(live_override):
            os.replace(live_override, bak_override)
        os.replace(stage_override, live_override)
        shutil.rmtree(bak_override, ignore_errors=True)

        if gui_count > 0:
            live_gui = os.path.join(base, "gui")
            bak_gui = os.path.join(base, "gui.bak")
            shutil.rmtree(bak_gui, ignore_errors=True)
            if os.path.exists(live_gui):
                os.replace(live_gui, bak_gui)
            os.replace(stage_gui, live_gui)
            shutil.rmtree(bak_gui, ignore_errors=True)
        else:
            shutil.rmtree(stage_gui, ignore_errors=True)

        vpath = version_file(base)
        os.makedirs(os.path.dirname(vpath), exist_ok=True)
        tmp_v = vpath + ".tmp"
        with open(tmp_v, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "sha": sha,
                    "branch": branch,
                    "core_files": core_count,
                    "gui_files": gui_count,
                    "updated_at": time.time(),
                },
                fh,
                indent=2,
            )
        os.replace(tmp_v, vpath)
        return {
            "ok": True,
            "mode": "zip-override",
            "updated": True,
            "restart_required": True,
            "sha": sha,
            "short_sha": sha[:7] if sha else "",
            "branch": branch,
            "core_files": core_count,
            "gui_files": gui_count,
        }
    except Exception:
        shutil.rmtree(stage_override, ignore_errors=True)
        shutil.rmtree(stage_gui, ignore_errors=True)
        raise


def apply_update(branch=None, base_dir=None, timeout=45.0):
    """Pull the latest code from Gravity5037/Hellebore safely."""
    loc = local_version(base_dir)
    b = validate_branch(branch or loc.get("branch"))

    if is_apk_mode():
        remote = fetch_remote_head(b, timeout=10.0)
        zip_url = f"https://codeload.github.com/{REPO_OWNER}/{REPO_NAME}/zip/refs/heads/{b}"
        req = urllib.request.Request(zip_url, headers={"User-Agent": "Hellebore-Updater/1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        log.info(f"downloaded {len(raw)} bytes from {b} ({remote['short_sha']})")
        return apply_zip_bytes(raw, base_dir=base_dir, sha=remote["sha"], branch=b)

    # Git checkout mode: refuse if local edits exist.
    rc, status_out, err = _git(["status", "--porcelain"], timeout=10)
    if rc != 0:
        raise RuntimeError(f"git status failed: {err}")
    if status_out:
        raise RuntimeError("working tree has uncommitted local changes; commit or stash first")

    before_sha = loc["sha"]
    rc, _, err = _git(["fetch", "origin", b], timeout=30)
    if rc != 0:
        raise RuntimeError(f"git fetch failed: {err}")
    rc, out, err = _git(["merge", "--ff-only", "FETCH_HEAD"], timeout=20)
    if rc != 0:
        raise RuntimeError(f"git fast-forward failed: {err or out}")
    _, after_sha, _ = _git(["rev-parse", "HEAD"], timeout=5)
    changed = before_sha != after_sha
    return {
        "ok": True,
        "mode": "git",
        "updated": changed,
        "restart_required": changed,
        "before_sha": before_sha,
        "sha": after_sha,
        "short_sha": after_sha[:7],
        "branch": b,
    }
