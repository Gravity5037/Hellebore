"""Outbound notifications — Email (SMTP) and SMS (carrier gateway or Twilio).

Used for 6-digit password reset codes and account security alerts. Pure Python
standard library only (`smtplib`, `email.message`, `urllib.request`).

Configuration lives in gitignored `state/notify.json` (0o600) or env vars:
  ORBITAL_SMTP_HOST     (e.g. smtp.gmail.com)
  ORBITAL_SMTP_PORT     (587 for STARTTLS, 465 for SSL)
  ORBITAL_SMTP_USER     (your email address)
  ORBITAL_SMTP_PASS     (your SMTP / Gmail App Password)
  ORBITAL_SMTP_FROM     (optional sender address; defaults to SMTP_USER)
  ORBITAL_SMS_CARRIER   (verizon | att | tmobile | mint | visible | fi | ...)
  ORBITAL_TWILIO_SID    (optional Twilio Account SID for direct SMS)
  ORBITAL_TWILIO_TOKEN  (optional Twilio Auth Token)
  ORBITAL_TWILIO_FROM   (optional Twilio sender number, e.g. +15551234567)
"""

import base64
import email.message
import json
import os
import re
import smtplib
import ssl
import urllib.error
import urllib.parse
import urllib.request

from . import config, logutil

log = logutil.get_logger("notify")

CARRIER_GATEWAYS = {
    "verizon": "vtext.com",
    "att": "txt.att.net",
    "tmobile": "tmomail.net",
    "mint": "tmomail.net",
    "visible": "vtext.com",
    "fi": "msg.fi.google.com",
    "googlefi": "msg.fi.google.com",
    "uscellular": "email.uscc.net",
    "cricket": "sms.cricketwireless.net",
    "boost": "sms.myboostmobile.com",
    "metro": "mymetropcs.com",
}


class NotifyError(RuntimeError):
    """Raised when an email or SMS cannot be delivered."""


def config_file():
    return os.path.join(config.STATE_DIR, "notify.json")


def _load_file():
    path = config_file()
    if not os.path.exists(path):
        return {}
    try:
        data = json.load(open(path, "r", encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def load_config():
    """Return effective notification config (env overrides file)."""
    saved = _load_file()

    def pick(env_key, file_key, default=""):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
        return str(saved.get(file_key, default) or "").strip()

    port_raw = pick("ORBITAL_SMTP_PORT", "smtp_port", "587")
    try:
        smtp_port = int(port_raw)
    except ValueError:
        smtp_port = 587

    return {
        "smtp_host": pick("ORBITAL_SMTP_HOST", "smtp_host", ""),
        "smtp_port": smtp_port,
        "smtp_user": pick("ORBITAL_SMTP_USER", "smtp_user", ""),
        "smtp_pass": pick("ORBITAL_SMTP_PASS", "smtp_pass", ""),
        "smtp_from": pick("ORBITAL_SMTP_FROM", "smtp_from", ""),
        "sms_carrier": pick("ORBITAL_SMS_CARRIER", "sms_carrier", "").lower(),
        "twilio_sid": pick("ORBITAL_TWILIO_SID", "twilio_sid", ""),
        "twilio_token": pick("ORBITAL_TWILIO_TOKEN", "twilio_token", ""),
        "twilio_from": pick("ORBITAL_TWILIO_FROM", "twilio_from", ""),
    }


def configure(**kwargs):
    """Persist SMTP / SMS settings to state/notify.json (0o600). Empty secrets keep prior values."""
    cur = _load_file()
    allowed = (
        "smtp_host", "smtp_port", "smtp_user", "smtp_pass", "smtp_from",
        "sms_carrier", "twilio_sid", "twilio_token", "twilio_from",
    )
    for k in allowed:
        if k not in kwargs or kwargs[k] is None:
            continue
        val = str(kwargs[k]).strip()
        if k in ("smtp_pass", "twilio_token") and val == "":
            continue  # leave existing secret untouched if form left blank
        if k == "smtp_port":
            try:
                cur[k] = int(val or 587)
            except ValueError:
                raise ValueError("smtp_port must be an integer")
        elif k == "sms_carrier":
            low = val.lower()
            if low and low not in CARRIER_GATEWAYS:
                raise ValueError(f"unknown carrier {val!r}; supported: {', '.join(sorted(CARRIER_GATEWAYS))}")
            cur[k] = low
        else:
            cur[k] = val

    path = config_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cur, fh, indent=2)
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return status()


def status():
    """Safe public summary (never returns passwords or tokens)."""
    cfg = load_config()
    email_ok = bool(cfg["smtp_host"] and cfg["smtp_user"] and cfg["smtp_pass"])
    twilio_ok = bool(cfg["twilio_sid"] and cfg["twilio_token"] and cfg["twilio_from"])
    gateway_ok = bool(email_ok and cfg["sms_carrier"] in CARRIER_GATEWAYS)
    sms_mode = "twilio" if twilio_ok else ("carrier-gateway" if gateway_ok else "unconfigured")
    return {
        "email_configured": email_ok,
        "sms_configured": twilio_ok or gateway_ok,
        "sms_mode": sms_mode,
        "smtp_host": cfg["smtp_host"],
        "smtp_port": cfg["smtp_port"],
        "smtp_user": cfg["smtp_user"],
        "smtp_from": cfg["smtp_from"] or cfg["smtp_user"],
        "sms_carrier": cfg["sms_carrier"],
        "carriers": sorted(CARRIER_GATEWAYS.keys()),
    }


def _digits10(phone):
    digits = re.sub(r"[^0-9]", "", str(phone or ""))
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return digits


def sms_gateway_address(phone, carrier):
    """Map a US 10-digit phone number + carrier key to its email-to-SMS address."""
    c = str(carrier or "").strip().lower()
    domain = CARRIER_GATEWAYS.get(c)
    if not domain:
        raise NotifyError(f"unsupported SMS carrier '{carrier}'")
    digits = _digits10(phone)
    if len(digits) != 10:
        raise NotifyError("carrier SMS gateway requires a 10-digit US phone number")
    return f"{digits}@{domain}"


def send_email(to_addr, subject, body, timeout=15.0):
    """Send a plain-text email via configured SMTP server."""
    cfg = load_config()
    if not (cfg["smtp_host"] and cfg["smtp_user"] and cfg["smtp_pass"]):
        raise NotifyError(
            "Email recovery is not configured yet. Sign in as owner -> Accounts -> "
            "configure SMTP host, email, and App Password (or use your 5-word recovery code)."
        )
    if not to_addr or "@" not in str(to_addr):
        raise NotifyError("account has no valid email address")

    msg = email.message.EmailMessage()
    msg["From"] = cfg["smtp_from"] or cfg["smtp_user"]
    msg["To"] = str(to_addr).strip()
    msg["Subject"] = str(subject)
    msg.set_content(str(body))

    ctx = ssl.create_default_context()
    try:
        if cfg["smtp_port"] == 465:
            with smtplib.SMTP_SSL(cfg["smtp_host"], cfg["smtp_port"], timeout=timeout, context=ctx) as srv:
                srv.login(cfg["smtp_user"], cfg["smtp_pass"])
                srv.send_message(msg)
        else:
            with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"], timeout=timeout) as srv:
                srv.ehlo()
                srv.starttls(context=ctx)
                srv.ehlo()
                srv.login(cfg["smtp_user"], cfg["smtp_pass"])
                srv.send_message(msg)
        log.info(f"sent email to {to_addr}")
        return {"channel": "email", "to": to_addr}
    except Exception as exc:
        raise NotifyError(f"SMTP send failed: {exc}")


def send_sms(phone, body, carrier=None, timeout=15.0):
    """Send an SMS via Twilio REST API (if configured) or carrier email-to-SMS gateway."""
    cfg = load_config()
    if cfg["twilio_sid"] and cfg["twilio_token"] and cfg["twilio_from"]:
        digits = re.sub(r"[^0-9+]", "", str(phone or ""))
        if not digits.startswith("+"):
            d10 = _digits10(digits)
            digits = "+1" + d10 if len(d10) == 10 else "+" + digits
        url = f"https://api.twilio.com/2010-04-01/Accounts/{cfg['twilio_sid']}/Messages.json"
        form = urllib.parse.urlencode({
            "To": digits,
            "From": cfg["twilio_from"],
            "Body": str(body)[:320],
        }).encode("utf-8")
        auth_b64 = base64.b64encode(f"{cfg['twilio_sid']}:{cfg['twilio_token']}".encode("utf-8")).decode("ascii")
        req = urllib.request.Request(
            url,
            data=form,
            method="POST",
            headers={
                "Authorization": f"Basic {auth_b64}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp.read()
            log.info(f"sent Twilio SMS to {digits}")
            return {"channel": "sms", "mode": "twilio"}
        except Exception as exc:
            raise NotifyError(f"Twilio SMS failed: {exc}")

    chosen = (carrier or cfg["sms_carrier"] or "").strip().lower()
    if not chosen:
        raise NotifyError(
            "SMS recovery is not configured yet. Configure SMTP + your mobile carrier "
            "(or Twilio) in Accounts -> Recovery Setup."
        )
    gw_addr = sms_gateway_address(phone, chosen)
    send_email(gw_addr, "Hellebore Code", str(body)[:160], timeout=timeout)
    return {"channel": "sms", "mode": "carrier-gateway", "carrier": chosen}


def send_reset_code(channel, recipient, code, username, ttl_minutes=15):
    """Deliver a short-lived 6-digit password reset code via email or sms."""
    ch = str(channel or "email").strip().lower()
    if ch == "email":
        body = (
            f"Hellebore / Orbital password reset code for '{username}':\n\n"
            f"    {code}\n\n"
            f"This code expires in {ttl_minutes} minutes and can only be used once.\n"
            f"If you did not request this reset, you can ignore this message."
        )
        return send_email(recipient, "Hellebore Password Reset Code", body)
    if ch in ("sms", "text", "phone"):
        body = f"Hellebore reset code for {username}: {code} (expires in {ttl_minutes}m)"
        return send_sms(recipient, body)
    raise NotifyError(f"unsupported channel '{channel}'; use 'email' or 'sms'")


def security_alert(username="", email="", phone="", reason=""):
    """Best-effort security alert hook called by core.accounts on lockout."""
    st = status()
    text = f"Hellebore security notice for '{username}': {reason}"
    try:
        if email and st["email_configured"]:
            send_email(email, "Hellebore Security Alert", text)
            return True
        if phone and st["sms_configured"]:
            send_sms(phone, text)
            return True
    except Exception as exc:
        log.warn(f"security alert send failed: {exc}")
    return False
