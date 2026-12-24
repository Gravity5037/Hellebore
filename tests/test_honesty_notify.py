"""Tests for agent write-tool honesty guard and Email/SMS password recovery."""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tests._isolation import temp_base  # noqa: E402

BASE = temp_base("honesty_notify")
os.environ["ORBITAL_BASE"] = BASE
os.environ["ORBITAL_QUIET"] = "1"

from core import accounts, agent, camera, notify  # noqa: E402

results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


def main():
    # --------------------------------------------------- 1. Agent honesty guard
    out = agent.guard_write_outcome(
        "The image of the cat was generated.",
        [{"tool": "generate_image", "outcome": "declined", "result": "declined"}],
    )
    check("declined generate_image cannot hallucinate success",
          "no image was generated" in out.lower() and "/draw" in out.lower(), out)

    out_fail = agent.guard_write_outcome(
        "The image of the cat was generated.",
        [{"tool": "generate_image", "outcome": "ran", "result": "the tool failed: NebulaError: down"}],
    )
    check("failed generate_image cannot hallucinate success",
          "no image was generated" in out_fail.lower() and "down" in out_fail.lower(), out_fail)

    out_ok = agent.guard_write_outcome(
        "Done, generated your cat.",
        [{"tool": "generate_image", "outcome": "ran", "result": '{"path": "cat.png"}'}],
    )
    check("successful generate_image reply passes through", out_ok == "Done, generated your cat.")

    out_nocall = agent.guard_claim("The image of the cat was generated.", [])
    check("guard_claim catches fabricated generation with zero tool calls",
          out_nocall == agent.NO_CLAIM, out_nocall[:60])

    # --------------------------------------------------- 2. Camera DirectShow helper
    check("camera._open_capture helper exists", callable(getattr(camera, "_open_capture", None)))

    # --------------------------------------------------- 3. Notify config & SMS gateway
    check("SMS gateway maps US number + verizon",
          notify.sms_gateway_address("+1 (555) 123-4567", "verizon") == "5551234567@vtext.com")
    check("SMS gateway maps 10-digit + tmobile",
          notify.sms_gateway_address("555-987-6543", "tmobile") == "5559876543@tmomail.net")

    st = notify.configure(
        smtp_host="smtp.gmail.com",
        smtp_port=587,
        smtp_user="owner@example.com",
        smtp_pass="super-secret-app-pw",
        sms_carrier="verizon",
    )
    check("notify.status marks email & sms configured",
          st["email_configured"] is True and st["sms_configured"] is True and st["sms_mode"] == "carrier-gateway",
          str(st))
    check("notify.status never leaks smtp_pass", "super-secret-app-pw" not in json.dumps(st))

    # --------------------------------------------------- 4. 6-digit email/SMS reset flow
    accounts.add_user(
        "jaytest",
        "InitialPass123!",
        email="jaytest@example.com",
        phone="+1 555 222 3333",
    )

    captured = {}
    orig_send = notify.send_reset_code

    def fake_send(channel, recipient, code, username, ttl_minutes=15):
        captured.update({"channel": channel, "recipient": recipient, "code": code, "username": username})
        return {"channel": channel, "to": recipient}

    notify.send_reset_code = fake_send
    try:
        req_res = accounts.request_reset_code("jaytest", channel="email")
        check("request_reset_code delivers 6-digit email code",
              req_res["ok"] is True and len(captured.get("code", "")) == 6 and captured["code"].isdigit()
              and req_res["sent_to"].startswith("j***@"),
              str(req_res))

        try:
            accounts.reset_with_ephemeral_code("jaytest", "000000", "NewPassword999!")
            check("wrong 6-digit code is rejected", False, "no exception")
        except ValueError:
            check("wrong 6-digit code is rejected", True)

        conf = accounts.reset_with_ephemeral_code("jaytest", captured["code"], "NewPassword999!")
        check("valid 6-digit code resets password", conf.get("ok") is True)

        try:
            accounts.reset_with_ephemeral_code("jaytest", captured["code"], "AnotherPass888!")
            check("reset code is single-use", False, "reused")
        except ValueError:
            check("reset code is single-use", True)

        check("old password no longer logs in", accounts.login("jaytest", "InitialPass123!") is None)
        check("new password logs in cleanly", accounts.login("jaytest", "NewPassword999!") is not None)

        captured.clear()
        sms_res = accounts.request_reset_code("5552223333", channel="sms")
        check("request_reset_code by phone number delivers SMS code",
              sms_res["ok"] is True and sms_res["channel"] == "sms" and sms_res["sent_to"] == "***-***-3333"
              and len(captured.get("code", "")) == 6,
              str(sms_res))
    finally:
        notify.send_reset_code = orig_send

    passed = sum(1 for _, ok in results if ok)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
