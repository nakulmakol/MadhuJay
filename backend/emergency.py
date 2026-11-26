"""Voice-only Emergency Shield evaluation and escalation."""
import logging
import os
from datetime import datetime, timezone
from urllib.parse import urlencode, urlsplit
from uuid import uuid4

import httpx

import db

logger = logging.getLogger("uvicorn.error").getChild("emergency")

LOW_THRESHOLD_MGDL = 70
CRITICAL_THRESHOLD_MGDL = 54
VOBIZ_API_BASE = "https://api.vobiz.ai"
ANSWER_PATH = "/api/emergency/vobiz-answer"
VOBIZ_SETTINGS = (
    "VOBIZ_AUTH_ID", "VOBIZ_AUTH_TOKEN", "VOBIZ_FROM_NUMBER", "VOBIZ_PUBLIC_URL",
)


def _vobiz_settings() -> dict[str, str]:
    return {key: os.getenv(key, "").strip() for key in VOBIZ_SETTINGS}


def vobiz_credentials_configured() -> bool:
    settings = _vobiz_settings()
    return bool(settings["VOBIZ_AUTH_ID"] or settings["VOBIZ_AUTH_TOKEN"])


def _normalize_phone_number(value: str) -> str:
    number = "".join(character for character in value if "0" <= character <= "9")
    if number.startswith("00"):
        number = number[2:]
    if not 7 <= len(number) <= 15:
        raise ValueError("Phone number must contain 7 to 15 digits.")
    return number


def _step(number: int, title: str, detail: str, status: str = "completed") -> dict:
    return {
        "step": number,
        "title": title,
        "detail": detail,
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


class EmergencyPipeline:
    def evaluate_new_reading(self, patient_id: str, reading: dict,
                             device_type: str = "libre") -> dict:
        profile = db.get_profile(patient_id) or {}
        if not profile.get("shield_enabled") or reading.get("demo", True):
            return {"evaluated": False, "reason": "shield_off_or_demo"}

        reading_at = db.normalize_glucose_timestamp(reading["timestamp"]).isoformat()
        if not db.mark_shield_reading_evaluated(patient_id, reading_at):
            return {"evaluated": False, "reason": "duplicate_reading"}

        mgdl = float(reading["mgdl"])
        earlier = db.get_last_n_readings(patient_id, n=1, before=reading_at)
        previous = float(earlier[0]["mgdl"]) if earlier else None
        if previous is not None and mgdl < LOW_THRESHOLD_MGDL and previous < LOW_THRESHOLD_MGDL:
            severity = "critical" if mgdl < CRITICAL_THRESHOLD_MGDL else "low"
            db.add_background_alert(patient_id, device_type, mgdl, severity)
        result = self.start(patient_id, mgdl, previous, live=True,
                            triggered_by="autonomous", reading_at=reading_at)
        if result.get("event_id"):
            result["status"] = self.dispatch(
                patient_id, result["event_id"], mgdl, True, result["steps"],
            )
        return {"evaluated": True, "triggered": bool(result.get("event_id")), **result}

    def start(self, patient_id: str, current_bg: float, previous_bg: float | None,
              live: bool, triggered_by: str, reading_at: str | None = None,
              test_call: bool = False) -> dict:
        reading_at = reading_at or datetime.now(timezone.utc).isoformat()
        previous = f"{previous_bg:g} mg/dL" if previous_bg is not None else "unavailable"
        readings = f"Current reading: {current_bg:g} mg/dL. Previous reading: {previous}."
        logger.info("Emergency Shield CGM data stream: patient=%s %s", patient_id, readings)
        if test_call:
            status, detail = "processing", "Manual test call requested with the current CGM reading."
        elif current_bg >= CRITICAL_THRESHOLD_MGDL:
            status = "low_alert" if current_bg < LOW_THRESHOLD_MGDL else "normal"
            detail = "Current glucose must be below 54 mg/dL to place calls."
        elif previous_bg is None:
            status, detail = "awaiting_confirmation", "Waiting for a previous reading to compare."
        elif current_bg >= previous_bg:
            status, detail = "trend_suppressed", "Glucose is stable or rising. Calls skipped."
        elif triggered_by == "autonomous" and not db.can_trigger_new_emergency(patient_id):
            status, detail = "cooldown", "The 30-minute re-trigger cooldown is active."
        else:
            status, detail = "processing", "Glucose is below 54 mg/dL and falling."

        steps = [
            _step(1, "CGM data stream", readings),
            _step(2, "Threshold & downward-trend check", detail),
        ]
        if triggered_by == "autonomous":
            db.save_shield_evaluation(patient_id, current_bg, reading_at, status, steps)
        result = {"steps": steps, "live": live, "status": status}
        if status == "processing":
            event = db.add_emergency_event(
                patient_id, current_bg, live, steps, triggered_by,
                status=status, reading_at=reading_at,
            )
            result.update(event_id=event["id"], triggered_at=event["triggered_at"])
        return result

    def dispatch(self, patient_id: str, event_id: int, current_bg: float,
                 live: bool, initial_steps: list[dict], simulated_reading: bool = False,
                 test_call: bool = False) -> str:
        steps = list(initial_steps)
        try:
            return self._dispatch(patient_id, event_id, current_bg, live, steps, simulated_reading, test_call)
        except Exception:
            logger.exception("Emergency Shield dispatch failed: event=%s", event_id)
            if db.update_emergency_event(event_id, "contact_call_failed", steps):
                return "contact_call_failed"
            return "stopped"

    def _dispatch(self, patient_id: str, event_id: int, current_bg: float,
                  live: bool, steps: list[dict], simulated_reading: bool, test_call: bool) -> str:
        profile = db.get_profile(patient_id) or {}
        if not profile.get("shield_enabled"):
            db.update_emergency_event(event_id, "resolved_shield_disabled", steps)
            return "resolved_shield_disabled"
        location = db.get_patient_location(patient_id) or {}
        name = " ".join(
            str(profile[key]).strip() for key in ("first_name", "last_name") if profile.get(key)
        ) or profile.get("full_name") or "MadhuJay user"
        age = profile.get("age")
        age_text = str(age) if age is not None else "unavailable"
        address = location.get("manual_address") or location.get("address") or "unavailable"
        coordinates = (
            f"{location['latitude']}, {location['longitude']}" if location else "unavailable"
        )
        steps.append(_step(
            3, "Location & profile resolved",
            f"{name}, age {age_text}. Saved address: {address}. GPS: {coordinates}.",
        ))
        if not db.update_emergency_event(event_id, "processing", steps):
            return "stopped"

        contacts = db.get_emergency_contacts(patient_id)
        results = [
            {"name": contact["name"], "phone": contact["phone"], "status": "pending"}
            for contact in contacts
        ]
        voice_step = _step(4, "Automated Vobiz voice calls", "Submitting calls.", "in_progress")
        voice_step["contacts"] = results
        steps.append(voice_step)
        if not contacts:
            voice_step.update(status="skipped", detail="No saved emergency contacts.")
            db.update_emergency_event(event_id, "no_emergency_contact", steps)
            return "no_emergency_contact"

        settings = _vobiz_settings()
        answer_url = ""
        config_error = ""
        if live:
            missing = [key for key, value in settings.items() if not value]
            if missing:
                config_error = f"Missing configuration: {', '.join(missing)}."
            else:
                public_url = urlsplit(settings["VOBIZ_PUBLIC_URL"])
                if (public_url.scheme not in ("http", "https") or not public_url.hostname
                        or public_url.query or public_url.fragment):
                    config_error = "VOBIZ_PUBLIC_URL must be a public HTTP or HTTPS base URL."
                else:
                    call_id = str(uuid4())
                    if simulated_reading:
                        introduction = "This is a MadhuJay Emergency Shield test with a simulated reading for"
                    elif test_call:
                        introduction = "This is a MadhuJay Emergency Shield test call for"
                    else:
                        introduction = "Emergency alert for"
                    message = (
                        f"{introduction} {name}, age {age_text}. "
                        f"The latest blood glucose reading is {current_bg:g} milligrams per deciliter. "
                        f"The exact saved address is {address}."
                    )
                    if not (simulated_reading or test_call):
                        message += " Please check on them now."
                    db.save_emergency_voice_alert(event_id, call_id, message)
                    query = urlencode({"call_id": call_id})
                    answer_url = f"{settings['VOBIZ_PUBLIC_URL'].rstrip('/')}{ANSWER_PATH}?{query}"

        for result in results:
            if live and not config_error:
                result.update(status="submitting", detail="Submitting call request")
            if not db.update_emergency_event(event_id, "processing", steps):
                return "stopped"
            if not live:
                result.update(status="simulated", detail="Dry run")
            elif config_error:
                result.update(status="failed", detail=config_error)
            else:
                call_status, detail = self._call_contact(settings, result["phone"], answer_url)
                result.update(status=call_status, detail=detail)

        failures = sum(result["status"] == "failed" for result in results)
        if failures:
            status = "contact_call_failed" if failures == len(results) else "contact_call_partial"
            voice_step.update(status="failed", detail=f"{failures} of {len(results)} call requests failed.")
        elif live:
            status = "completed"
            voice_step.update(status="completed", detail=f"Vobiz accepted {len(results)} call requests.")
        else:
            status = "completed"
            voice_step.update(status="simulated", detail=f"Simulated {len(results)} calls.")
        if not db.update_emergency_event(event_id, status, steps):
            return "stopped"
        return status

    @staticmethod
    def _call_contact(settings: dict[str, str], phone: str, answer_url: str) -> tuple[str, str]:
        try:
            payload = {
                "from": _normalize_phone_number(settings["VOBIZ_FROM_NUMBER"]),
                "to": _normalize_phone_number(phone),
                "answer_url": answer_url,
                "answer_method": "POST",
            }
        except ValueError as exc:
            return "failed", str(exc)

        try:
            response = httpx.post(
                f"{VOBIZ_API_BASE}/api/v1/Account/{settings['VOBIZ_AUTH_ID']}/Call/",
                headers={
                    "X-Auth-ID": settings["VOBIZ_AUTH_ID"],
                    "X-Auth-Token": settings["VOBIZ_AUTH_TOKEN"],
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=15,
            )
            response.raise_for_status()
            return "accepted", "Call request accepted"
        except httpx.HTTPStatusError as exc:
            logger.error("Vobiz call rejected: HTTP %s", exc.response.status_code)
            return "failed", f"Vobiz returned HTTP {exc.response.status_code}"
        except httpx.RequestError:
            logger.exception("Vobiz call request failed")
            return "failed", "Network error contacting Vobiz"
