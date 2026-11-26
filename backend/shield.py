"""
Emergency Shield endpoints — contacts, location, on/off toggle, and the
recent-escalations history. The actual escalation logic itself lives in
emergency.py; this module is just the CRUD layer around what the pipeline
needs (contacts, location) plus the switch that gates it (shield_enabled).
"""
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, BackgroundTasks, HTTPException, Header
from pydantic import BaseModel, Field

import db
from cgm_adapters import LibreAPIError, get_adapter
from emergency import EmergencyPipeline, vobiz_credentials_configured

router = APIRouter(prefix="/api/profile", tags=["emergency-shield"])


def _auth(patient_id: str, authorization: str | None):
    token = (authorization or "").replace("Bearer ", "")
    if not db.verify_token(patient_id, token):
        raise HTTPException(401, "Invalid or missing session token")


# --------------------------------------------------------------- toggle ---
class ShieldToggle(BaseModel):
    enabled: bool


@router.put("/{patient_id}/shield")
def set_shield_enabled(patient_id: str, body: ShieldToggle, authorization: str | None = Header(default=None)):
    _auth(patient_id, authorization)
    db.update_profile(patient_id, {"shield_enabled": body.enabled})
    cancelled_events = 0
    if not body.enabled:
        cancelled_events = db.resolve_active_emergency_events(patient_id, "resolved_shield_disabled")
    return {"shield_enabled": body.enabled, "cancelled_events": cancelled_events}


@router.get("/{patient_id}/shield")
def get_shield_status(patient_id: str, authorization: str | None = Header(default=None)):
    _auth(patient_id, authorization)
    profile = db.get_profile(patient_id) or {}
    return {"shield_enabled": bool(profile.get("shield_enabled"))}


# ------------------------------------------------------------- contacts ---
class ContactIn(BaseModel):
    name: str
    phone: str


@router.get("/{patient_id}/contacts")
def list_contacts(patient_id: str, authorization: str | None = Header(default=None)):
    _auth(patient_id, authorization)
    return {"contacts": db.get_emergency_contacts(patient_id)}


@router.post("/{patient_id}/contacts")
def add_contact(patient_id: str, body: ContactIn, authorization: str | None = Header(default=None)):
    _auth(patient_id, authorization)
    if not body.name.strip() or not body.phone.strip():
        raise HTTPException(400, "Name and phone are both required")
    try:
        return db.add_emergency_contact(patient_id, body.name.strip(), body.phone.strip())
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.delete("/{patient_id}/contacts/{contact_id}")
def remove_contact(patient_id: str, contact_id: int, authorization: str | None = Header(default=None)):
    _auth(patient_id, authorization)
    ok = db.delete_emergency_contact(patient_id, contact_id)
    if not ok:
        raise HTTPException(404, "Contact not found")
    return {"deleted": True}


# ------------------------------------------------------------- location ---
class LocationIn(BaseModel):
    latitude: float
    longitude: float
    address: str | None = None
    manual_address: str | None = None  # patient-typed flat/house no., society, landmark —
                                       # reverse-geocoding can never know this part


@router.post("/{patient_id}/location")
def save_location(patient_id: str, body: LocationIn, authorization: str | None = Header(default=None)):
    """
    Called from the browser's real Geolocation permission prompt when the
    patient turns Emergency Shield on, and whenever they save a precise
    address. Saved server-side so Emergency Shield can include it in a
    contact notification without needing the app open at trigger time.
    """
    _auth(patient_id, authorization)
    return db.save_patient_location(patient_id, body.latitude, body.longitude,
                                    body.address, body.manual_address)


@router.get("/{patient_id}/location")
def get_location(patient_id: str, authorization: str | None = Header(default=None)):
    _auth(patient_id, authorization)
    loc = db.get_patient_location(patient_id)
    if not loc:
        raise HTTPException(404, "No location on file")
    return loc


# --------------------------------------------------------------- events ---
@router.get("/{patient_id}/shield/events")
def list_emergency_events(patient_id: str, limit: int = 10, authorization: str | None = Header(default=None)):
    """Real history of every time the pipeline actually ran — autonomous or
    manual, live or simulated. This is what makes 'Simulate' meaningful:
    it shows up here exactly like a real escalation would."""
    _auth(patient_id, authorization)
    observed_at = datetime.now(timezone.utc).isoformat()
    return {
        "events": db.get_emergency_events(patient_id, limit=limit),
        "evaluation": db.get_last_shield_evaluation(patient_id),
        "observed_at": observed_at,
        "reset_at": db.get_shield_timeline_reset_at(patient_id),
    }


@router.post("/{patient_id}/shield/reset")
def reset_emergency_timeline(patient_id: str, authorization: str | None = Header(default=None)):
    _auth(patient_id, authorization)
    return {"reset_at": db.reset_shield_timeline(patient_id)}


@router.post("/{patient_id}/shield/events/{event_id}/resolve")
def stop_emergency(patient_id: str, event_id: int, authorization: str | None = Header(default=None)):
    """Stop submission of any remaining calls for this event."""
    _auth(patient_id, authorization)
    if not db.resolve_emergency_event_by_patient(patient_id, event_id):
        raise HTTPException(409, "This escalation is no longer running.")
    return {"resolved": True}


class SimulateRequest(BaseModel):
    test_call: bool = False
    previous_bg: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    current_bg: float | None = Field(default=None, gt=0, allow_inf_nan=False)


def _manual_readings(patient_id: str, body: SimulateRequest) -> tuple[float, float | None]:
    if body.test_call and (body.current_bg is not None or body.previous_bg is not None):
        raise HTTPException(422, "A manual test call requires a current CGM reading.")
    if body.current_bg is not None:
        if body.previous_bg is None:
            raise HTTPException(422, "Supply both previous and current glucose for a simulation.")
        return body.current_bg, body.previous_bg
    if body.previous_bg is not None:
        raise HTTPException(422, "Supply both previous and current glucose for a simulation.")

    try:
        reading = get_adapter("libre").get_latest(patient_id)
    except LibreAPIError as exc:
        raise HTTPException(502, str(exc)) from exc
    if reading.get("demo", True):
        raise HTTPException(409, "Connect a CGM to test with your current glucose.")
    reading_at = db.normalize_glucose_timestamp(reading["timestamp"])
    if reading_at < datetime.now(timezone.utc) - timedelta(minutes=15):
        raise HTTPException(409, "The latest CGM reading is more than 15 minutes old.")
    previous = db.get_last_n_readings(patient_id, n=1, before=reading_at.isoformat())
    return float(reading["mgdl"]), float(previous[0]["mgdl"]) if previous else None


@router.post("/{patient_id}/shield/simulate")
def simulate_emergency(patient_id: str, body: SimulateRequest, tasks: BackgroundTasks,
                       authorization: str | None = Header(default=None)):
    _auth(patient_id, authorization)
    if not (db.get_profile(patient_id) or {}).get("shield_enabled"):
        raise HTTPException(409, "Emergency Shield is off.")
    pipeline = EmergencyPipeline()
    live = vobiz_credentials_configured()
    current_bg, previous_bg = _manual_readings(patient_id, body)
    triggered_by = "manual_test" if body.test_call else "manual"
    result = pipeline.start(patient_id, current_bg, previous_bg, live, triggered_by, test_call=body.test_call)
    if result.get("event_id"):
        tasks.add_task(
            pipeline.dispatch, patient_id, result["event_id"], current_bg, live, result["steps"],
            simulated_reading=body.current_bg is not None, test_call=body.test_call,
        )
    return result
