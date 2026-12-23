"""Tests for core/updater.py (branch validation, zip-slip guard, syntax rollback, swap)."""

import io
import os
import stat
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tests._isolation import temp_base  # noqa: E402

BASE = temp_base("updater")
os.environ["ORBITAL_BASE"] = BASE
os.environ["ORBITAL_QUIET"] = "1"

from core import updater  # noqa: E402

results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


def make_zip(entries):
    """Build an in-memory zip from list of (filename, content_bytes, optional_mode)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in entries:
            if len(item) == 2:
                name, data = item
                zf.writestr(name, data)
            else:
                name, data, mode = item
                info = zipfile.ZipInfo(name)
                info.external_attr = mode << 16
                zf.writestr(info, data)
    return buf.getvalue()


def main():
    # --------------------------------------------------- 1. Branch validation
    check("validate_branch accepts feat/private-hive",
          updater.validate_branch("feat/private-hive") == "feat/private-hive")
    check("validate_branch accepts rewrite",
          updater.validate_branch("rewrite") == "rewrite")
    for bad in ("../evil", "/leading", "trailing/", "a b", "bad;cmd"):
        try:
            updater.validate_branch(bad)
            check(f"validate_branch rejects {bad!r}", False, "no exception")
        except ValueError:
            check(f"validate_branch rejects {bad!r}", True)

    # --------------------------------------------------- 2. Valid zip-override apply
    target = temp_base("updater_target")
    good_zip = make_zip([
        ("Hellebore-feat/core/__init__.py", b"# pkg\n"),
        ("Hellebore-feat/core/engine.py", b"VERSION = 'v1'\n"),
        ("Hellebore-feat/gui/orbital.html", b"<html><body>v1</body></html>"),
        ("Hellebore-feat/README.md", b"ignored outside core/gui"),
    ])
    res = updater.apply_zip_bytes(good_zip, base_dir=target, sha="1111111abcdef", branch="feat/private-hive")
    check("valid zip applies cleanly", res.get("ok") is True and res.get("core_files") == 2 and res.get("gui_files") == 1, str(res))
    check("override/core/engine.py written",
          open(os.path.join(target, "override", "core", "engine.py")).read().strip() == "VERSION = 'v1'")
    check("gui/orbital.html written",
          "v1" in open(os.path.join(target, "gui", "orbital.html")).read())
    check("README.md outside core/gui was not extracted",
          not os.path.exists(os.path.join(target, "override", "README.md")))
    check("update_version.json records sha",
          os.path.exists(os.path.join(target, "state", "update_version.json")))

    # --------------------------------------------------- 3. Syntax-error rollback
    broken_zip = make_zip([
        ("Hellebore-feat/core/__init__.py", b""),
        ("Hellebore-feat/core/engine.py", b"def broken(:\n"),
        ("Hellebore-feat/gui/orbital.html", b"<html><body>broken</body></html>"),
    ])
    try:
        updater.apply_zip_bytes(broken_zip, base_dir=target, sha="2222222", branch="feat/private-hive")
        check("syntax-broken zip is refused", False, "no exception")
    except Exception as exc:
        check("syntax-broken zip is refused", True, type(exc).__name__)
    check("previous working override/core/engine.py preserved after rollback",
          open(os.path.join(target, "override", "core", "engine.py")).read().strip() == "VERSION = 'v1'")
    check("previous working gui/orbital.html preserved after rollback",
          "v1" in open(os.path.join(target, "gui", "orbital.html")).read())
    check("staging dirs cleaned up after failure",
          not os.path.exists(os.path.join(target, "override.new"))
          and not os.path.exists(os.path.join(target, "gui.new")))

    # --------------------------------------------------- 4. Zip-slip traversal rejected
    slip_zip = make_zip([
        ("Hellebore-feat/core/engine.py", b"x = 1\n"),
        ("Hellebore-feat/core/../../escaped.py", b"evil = True\n"),
    ])
    try:
        updater.apply_zip_bytes(slip_zip, base_dir=target, sha="3333333", branch="feat/private-hive")
        check("zip-slip traversal is rejected", False, "no exception")
    except ValueError as exc:
        check("zip-slip traversal is rejected", True, str(exc)[:60])
    check("escaped.py was never written", not os.path.exists(os.path.join(target, "escaped.py")))

    # --------------------------------------------------- 5. Symlink in zip rejected
    symlink_zip = make_zip([
        ("Hellebore-feat/core/engine.py", b"x = 1\n"),
        ("Hellebore-feat/core/link.py", b"/etc/passwd", stat.S_IFLNK | 0o777),
    ])
    try:
        updater.apply_zip_bytes(symlink_zip, base_dir=target, sha="4444444", branch="feat/private-hive")
        check("symlink member in zip is rejected", False, "no exception")
    except ValueError as exc:
        check("symlink member in zip is rejected", True, str(exc)[:60])

    # --------------------------------------------------- 6. Missing core/engine.py rejected
    empty_zip = make_zip([("Hellebore-feat/gui/orbital.html", b"<html></html>")])
    try:
        updater.apply_zip_bytes(empty_zip, base_dir=target, sha="5555555", branch="feat/private-hive")
        check("zip missing core/engine.py is rejected", False, "no exception")
    except ValueError as exc:
        check("zip missing core/engine.py is rejected", True, str(exc)[:60])

    # --------------------------------------------------- 7. APK version reading
    old_apk = os.environ.get("ORBITAL_ANDROID_APK")
    try:
        os.environ["ORBITAL_ANDROID_APK"] = "1"
        v = updater.local_version(base_dir=target)
        check("local_version reads update_version.json in APK mode",
              v.get("mode") == "zip-override" and v.get("sha") == "1111111abcdef",
              str(v))
    finally:
        if old_apk is None:
            os.environ.pop("ORBITAL_ANDROID_APK", None)
        else:
            os.environ["ORBITAL_ANDROID_APK"] = old_apk

    passed = sum(1 for _, ok in results if ok)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
