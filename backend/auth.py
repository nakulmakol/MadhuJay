"""
Real OTP auth for MadhuJay.

EMAIL path — fully real. Set two env vars and OTP codes actually land in an
inbox via Gmail SMTP (Python standard library, no extra dependency):

    GMAIL_ADDRESS=youraddress@gmail.com
    GMAIL_APP_PASSWORD=xxxxxxxxxxxxxxxx   (a Google "App Password", NOT your
                                           normal login password — see README)

If those aren't set, the endpoint returns the code in the response marked
as demo, so the app still works offline — but the moment you add the two
vars, it sends for real. To move to Resend/SendGrid later, replace the body
of _send_email_smtp with an API call; nothing else changes.

PHONE path — gated on purpose. Sending OTP SMS to Indian numbers legally
requires DLT registration (a business entity with GST/PAN/Aadhaar of an
authorized signatory, 2-5 day approval). Until MSG91_AUTH_KEY + DLT
template vars are set, the phone endpoint returns HTTP 501 rather than
pretending to send — so this can never silently fail in production. Wire
_send_sms_msg91 once you have DLT done.
"""
import os
import random
import smtplib
import ssl
import time
from email.message import EmailMessage

from google.auth.exceptions import TransportError
from google.auth.transport.requests import Request as GoogleRequest
from google.oauth2 import id_token
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, EmailStr, Field

import db

router = APIRouter(prefix="/api/auth", tags=["auth"])

OTP_TTL_SECONDS = 300           # code valid for 5 minutes
OTP_MAX_ATTEMPTS = 5            # lock after 5 wrong tries
RESEND_COOLDOWN_SECONDS = 30


# in-memory OTP store: {contact: {"code", "expires", "attempts", "last_sent"}}
# (fine for a single-process capstone; move to Redis if you run multiple workers)
_otp_store: dict[str, dict] = {}


class SendOtpRequest(BaseModel):
    contact: str = Field(..., description="email address or phone number")
    channel: str = Field(..., pattern="^(email|phone)$")


class VerifyOtpRequest(BaseModel):
    contact: str
    code: str


class GoogleSignInRequest(BaseModel):
    credential: str = Field(..., min_length=1, max_length=8192)


def _normalize_contact(contact: str, channel: str | None = None) -> str:
    contact = contact.strip()
    if channel == "email" or (channel is None and "@" in contact):
        return contact.lower()
    return contact


def _gen_code() -> str:
    return f"{random.randint(0, 999999):06d}"


def _send_email_smtp(to_addr: str, code: str) -> None:
    gmail = os.getenv("GMAIL_ADDRESS")
    app_pw = os.getenv("GMAIL_APP_PASSWORD")
    if not gmail or not app_pw:
        raise RuntimeError("email-not-configured")
    msg = EmailMessage()
    msg["Subject"] = "Your MadhuJay verification code"
    msg["From"] = gmail
    msg["To"] = to_addr
    msg.set_content(
        f"Your MadhuJay one-time code is: {code}\n\n"
        f"It expires in 5 minutes. If you didn't request this, ignore this email."
    )
    ctx = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ctx) as server:
        server.login(gmail, app_pw)
        server.send_message(msg)


def _send_sms_msg91(to_number: str, code: str) -> None:
    # Requires DLT registration complete + these env vars. Left unimplemented
    # on purpose so the phone route 501s instead of silently no-op-ing.
    raise RuntimeError("phone-not-configured")


@router.post("/send-otp")
def send_otp(req: SendOtpRequest):
    contact = _normalize_contact(req.contact, req.channel)
    now = time.time()
    existing = _otp_store.get(contact)
    if existing and now - existing.get("last_sent", 0) < RESEND_COOLDOWN_SECONDS:
        wait = int(RESEND_COOLDOWN_SECONDS - (now - existing["last_sent"]))
        raise HTTPException(429, f"Please wait {wait}s before requesting another code")

    code = _gen_code()
    _otp_store[contact] = {
        "code": code, "expires": now + OTP_TTL_SECONDS,
        "attempts": 0, "last_sent": now,
    }

    if req.channel == "email":
        try:
            _send_email_smtp(contact, code)
            return {"sent": True, "channel": "email", "demo": False}
        except RuntimeError as exc:
            allow_demo = os.getenv("ALLOW_DEMO_OTP", "1").strip() == "1"
            if allow_demo:
                return {"sent": True, "channel": "email", "demo": True, "demo_code": code,
                        "note": "GMAIL_ADDRESS / GMAIL_APP_PASSWORD not set - showing code for demo"}
            _otp_store.pop(contact, None)
            raise HTTPException(503, "Email sign-in is unavailable. Use Google sign-in.") from exc
        except OSError as exc:
            _otp_store.pop(contact, None)
            raise HTTPException(503, "Could not send a verification email. Try again later.") from exc
    else:  # phone
        try:
            _send_sms_msg91(contact, code)
            return {"sent": True, "channel": "phone", "demo": False}
        except RuntimeError:
            raise HTTPException(
                501,
                "Phone OTP is not live yet — sending SMS to Indian numbers requires DLT "
                "registration. Use email sign-in, or complete DLT and wire _send_sms_msg91."
            )


@router.post("/verify-otp")
def verify_otp(req: VerifyOtpRequest):
    contact = _normalize_contact(req.contact)
    entry = _otp_store.get(contact)
    if not entry:
        raise HTTPException(400, "No code was sent to this contact — request one first")
    if time.time() > entry["expires"]:
        _otp_store.pop(contact, None)
        raise HTTPException(400, "Code expired — request a new one")
    if entry["attempts"] >= OTP_MAX_ATTEMPTS:
        _otp_store.pop(contact, None)
        raise HTTPException(429, "Too many incorrect attempts — request a new code")

    entry["attempts"] += 1
    if req.code != entry["code"]:
        raise HTTPException(400, "Incorrect code")

    _otp_store.pop(contact, None)
    # create-or-fetch the patient account, issue a simple session token
    patient_id, token, is_new = db.get_or_create_patient(contact)
    return {"verified": True, "patient_id": patient_id, "token": token, "is_new": is_new}


@router.get("/google/config")
def google_sign_in_config():
    client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    return {"enabled": bool(client_id), "client_id": client_id or None}


@router.post("/google")
def google_sign_in(req: GoogleSignInRequest):
    client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    if not client_id:
        raise HTTPException(503, "Google sign-in is not configured on this server")

    try:
        claims = id_token.verify_oauth2_token(
            req.credential, GoogleRequest(), audience=client_id
        )
    except ValueError as exc:
        raise HTTPException(401, "Google credential is invalid or expired") from exc
    except TransportError as exc:
        raise HTTPException(503, "Could not verify the Google credential") from exc

    email = claims.get("email")
    if (
        not isinstance(claims.get("sub"), str)
        or not claims["sub"]
        or claims.get("email_verified") is not True
        or not isinstance(email, str)
        or not email.strip()
    ):
        raise HTTPException(401, "Google must provide a verified email address")

    email = _normalize_contact(email, "email")
    patient_id, token, is_new = db.get_or_create_patient(email)
    full_name = claims.get("name")
    if is_new and isinstance(full_name, str) and full_name.strip():
        db.update_profile(patient_id, {"full_name": full_name.strip()})

    return {
        "verified": True,
        "patient_id": patient_id,
        "token": token,
        "is_new": is_new,
        "contact": email,
        "full_name": full_name.strip() if isinstance(full_name, str) else None,
    }