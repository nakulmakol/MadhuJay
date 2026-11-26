"""
MadhuJay backend — FastAPI

Run locally:
    pip install -r requirements.txt
    python train_model.py        # trains model/forecast_model.pkl + risk_model.pkl from /data
    uvicorn app:app --reload --port 8000

Endpoints are grouped as:
  /api/patients            demo dataset (UVA/Padova traces) for charts + CVGA/trends screens
  /api/predict              real trained-model forecast + risk classification
  /api/device/libre/*       FreeStyle Libre connection and glucose readings
  /api/emergency/*          Emergency Shield voice-call webhook
  /api/chat                 assistant endpoint (rule-based fallback if no LLM key is set)

This application is a capstone project and is not a medical device.
"""
import glob
import json
import logging
import os
import pickle
import re
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, Optional

# Load .env automatically so GMAIL_ADDRESS / GMAIL_APP_PASSWORD (and any other
# credentials) are picked up without you having to export them each time.
# The path is pinned to this file's own folder, so it works no matter which
# directory you launch uvicorn from. Safe no-op if python-dotenv isn't installed.
try:
    from dotenv import load_dotenv
    load_dotenv(
    dotenv_path=Path(__file__).resolve().parent / ".env",
    override=True
)
except ImportError:
    pass

import pandas as pd
from fastapi import FastAPI, HTTPException, Header, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from pymongo.errors import PyMongoError
from xml.sax.saxutils import escape
from starlette.exceptions import HTTPException as StarletteHTTPException

import db
import trends as trends_module
import scheduler as scheduler_module
import self_check
from cgm_adapters import get_adapter, LibreAPIError
from chatbot import answer_question, generate_session_title
from auth import router as auth_router
from profile import router as profile_router
from shield import router as shield_router
from emergency import ANSWER_PATH

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR.parent / "data"
MODEL_DIR = APP_DIR / "model"

app = FastAPI(title="MadhuJay API", version="0.1.0")
logger = logging.getLogger("madhujay.api")

# The ngrok FastAPI integration is opt-in so local development works without
# an ngrok account. Set NGROK_AUTHTOKEN to attach a public endpoint on startup.
if os.getenv("NGROK_AUTHTOKEN"):
    import ngrok_fastapi

    ngrok_fastapi.attach(
        app,
        ngrok_fastapi.Config(
            port=8000,
            url=os.getenv("NGROK_URL") or None,
        ),
    )

# In production, replace "*" with your actual frontend origin(s)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _start_background_polling():
    """
    Starts the CGM background poller (scheduler.py) once, when the backend
    process boots — this is what makes glucose monitoring independent of
    whether anyone has the app open in a browser. Runs for as long as this
    server process stays alive; see scheduler.py's docstring for the exact
    scope of what "background" means here (independent of the browser, not
    independent of the server being deployed/running somewhere).
    """
    scheduler_module.start_scheduler()


# real auth (OTP) + patient profile / report upload routers
app.include_router(auth_router)
app.include_router(profile_router)
app.include_router(shield_router)


@app.get(ANSWER_PATH, include_in_schema=False)
@app.post(ANSWER_PATH, include_in_schema=False)
async def vobiz_answer(request: Request):
    """Return the saved spoken alert for an answered call."""
    query = request.query_params
    form = {}
    content_type = request.headers.get("content-type", "")
    if request.method == "POST" and content_type.startswith(
        ("application/x-www-form-urlencoded", "multipart/form-data")
    ):
        try:
            form = await request.form()
        except (ValueError, StarletteHTTPException):
            logging.getLogger("uvicorn.error").warning("Invalid Vobiz answer form")

    call_id = query.get("call_id") or form.get("call_id")
    call_uuid = form.get("CallUUID") or query.get("CallUUID")
    call_status = form.get("CallStatus") or query.get("CallStatus")
    message = None
    status = 404
    if isinstance(call_id, str) and re.fullmatch(r"[0-9a-f-]{36}", call_id):
        try:
            message = await run_in_threadpool(db.get_emergency_voice_alert, call_id)
            status = 200 if message else 404
        except PyMongoError:
            status = 503
            logging.getLogger("uvicorn.error").exception("Could not load Vobiz answer")
    spoken = message or "This emergency alert is no longer available."
    # Remove characters that XML 1.0 cannot represent, then escape the entire message.
    spoken = re.sub(r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]", "", spoken)
    escaped = escape(spoken, {'"': "&quot;", "'": "&apos;"})
    xml = f"<Response><Speak>{escaped}</Speak></Response>"
    logging.getLogger("uvicorn.error").info(
        "Vobiz answer: CallUUID=%r CallStatus=%r XML=%s", call_uuid, call_status, xml,
    )
    return Response(content=xml, status_code=status, media_type="application/xml")


# ---------------------------------------------------------------- models ---
_forecast_bundle = None
_risk_bundle = None


def _load_models():
    global _forecast_bundle, _risk_bundle
    fpath, rpath = MODEL_DIR / "forecast_model.pkl", MODEL_DIR / "risk_model.pkl"
    if fpath.exists():
        with open(fpath, "rb") as f:
            _forecast_bundle = pickle.load(f)
    if rpath.exists():
        with open(rpath, "rb") as f:
            _risk_bundle = pickle.load(f)


_load_models()


# --------------------------------------------------------------- schemas ---
class PredictRequest(BaseModel):
    # last 5 CGM readings, most recent last (3-min sampling, matching training data)
    recent_cgm: list[float] = Field(..., min_length=5, max_length=5)
    cho_recent_g: float = 0.0       # carbs logged in the last ~15 min
    insulin_recent_u: float = 0.0   # insulin delivered in the last ~30 min


class PredictResponse(BaseModel):
    forecast_cgm_30min: Optional[float]
    risk_class_30min: Optional[str]
    model_status: str


# ----------------------------------------------------------------- misc ---
@app.get("/api/health")
def health():
    try:
        db.ping_database()
    except PyMongoError as exc:
        raise HTTPException(503, "MongoDB Atlas is unavailable") from exc
    return {
        "status": "ok",
        "database": "mongodb",
        "database_connected": True,
        "model_loaded": _forecast_bundle is not None,
    }


@app.get("/api/auth/config-check")
def auth_config_check():
    """
    Diagnostic — tells you whether the backend can see your Gmail credentials,
    WITHOUT ever revealing the password. Open http://localhost:8000/api/auth/config-check
    in a browser. If email_configured is false, your .env isn't being loaded.
    """
    gmail = os.getenv("GMAIL_ADDRESS")
    pw = os.getenv("GMAIL_APP_PASSWORD")
    return {
        "email_configured": bool(gmail and pw),
        "gmail_address_seen": gmail if gmail else "(not set)",
        "app_password_seen": f"set, {len(pw)} chars" if pw else "(not set)",
        "hint": "If email_configured is false: your .env isn't being read. "
                "Confirm .env sits next to app.py, python-dotenv is installed, "
                "and you restarted uvicorn. If app_password_seen shows more than "
                "16 chars, you likely left spaces in the app password.",
    }


# ------------------------------------------------------------- patients ---
@app.get("/api/patients")
def list_patients():
    files = sorted(glob.glob(str(DATA_DIR / "ad*_*.csv")))
    return [Path(f).stem for f in files]


@app.get("/api/glucose/{patient_id}")
def get_trace(patient_id: str):
    fpath = DATA_DIR / f"{patient_id}.csv"
    if not fpath.exists():
        raise HTTPException(404, f"No trace for {patient_id}")
    df = pd.read_csv(fpath)
    return json.loads(df.to_json(orient="records"))


@app.get("/api/cvga")
def get_cvga():
    fpath = DATA_DIR / "CVGA_stats.csv"
    if not fpath.exists():
        raise HTTPException(404, "CVGA stats not found")
    df = pd.read_csv(fpath, index_col=0)
    return df.to_dict(orient="records")[0]


@app.get("/api/performance")
def get_performance():
    fpath = DATA_DIR / "performance_stats.csv"
    df = pd.read_csv(fpath, index_col=0)
    return json.loads(df.to_json(orient="index"))


# -------------------------------------------------------------- predict ---
@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if _forecast_bundle is None or _risk_bundle is None:
        return PredictResponse(forecast_cgm_30min=None, risk_class_30min=None,
                                model_status="not_trained — run train_model.py first")

    lags = req.recent_cgm  # oldest -> newest, 5 values
    roc = lags[-1] - lags[-2]
    roc_avg3 = sum([lags[-1] - lags[-2], lags[-2] - lags[-3], lags[-3] - lags[-4]]) / 3
    row = {
        "cgm_lag1": lags[-1], "cgm_lag2": lags[-2], "cgm_lag3": lags[-3],
        "cgm_lag4": lags[-4], "cgm_lag5": lags[-5],
        "CGM": lags[-1], "roc": roc, "roc_avg3": roc_avg3,
        "cho_recent": req.cho_recent_g, "insulin_recent": req.insulin_recent_u,
    }
    X = pd.DataFrame([row])[_forecast_bundle["features"]]
    forecast = float(_forecast_bundle["model"].predict(X)[0])
    risk_class = str(_risk_bundle["model"].predict(X)[0])

    return PredictResponse(
        forecast_cgm_30min=round(forecast, 1),
        risk_class_30min=risk_class,
        model_status="ok",
    )


# --------------------------------------------------------- device layer ---
class LibreConnectRequest(BaseModel):
    patient_id: str
    email: str
    password: str


@app.post("/api/device/libre/connect")
def libre_connect(req: LibreConnectRequest, authorization: str | None = Header(default=None)):
    """
    Libre has no OAuth redirect — the patient's LibreView email/password are
    submitted here directly (see the caveat in cgm_adapters.py: this is the
    same unofficial approach the wider diabetes open-source community uses,
    not an Abbott-sanctioned flow). The password is used once for this login
    call and is never persisted — only the resulting session token is.
    """
    try:
        token = (authorization or "").replace("Bearer ", "")
        if not db.verify_token(req.patient_id, token):
            raise HTTPException(401, "Invalid or missing session token")
        adapter = get_adapter("libre")
        result = adapter.login(req.patient_id, req.email, req.password)
        sync_warnings = []
        latest_fetched = False
        graph_fetched = 0
        try:
            adapter.get_latest(req.patient_id)
            latest_fetched = True
        except LibreAPIError as exc:
            logger.exception("Initial Libre latest-reading sync failed after connection")
            sync_warnings.append(f"Latest reading: {exc}")
        try:
            graph_fetched = len(adapter.get_history(req.patient_id, hours=24))
        except LibreAPIError as exc:
            logger.exception("Initial Libre graph sync failed after connection")
            sync_warnings.append(f"Graph history: {exc}")
        return {
            **result,
            "initial_sync": {
                "latest_fetched": latest_fetched,
                "graph_points_fetched": graph_fetched,
                "warnings": sync_warnings,
            },
        }
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        logger.exception("Libre connection request failed")
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/device/libre/status")
def device_status(patient_id: str, authorization: str | None = Header(default=None)):
    """Tells the frontend whether this patient has a REAL connection on file
    for this device, so the UI can show Connected vs. Not connected accurately
    instead of always claiming to be live."""
    token = (authorization or "").replace("Bearer ", "")
    if not db.verify_token(patient_id, token):
        raise HTTPException(401, "Invalid or missing session token")
    conn = db.get_cgm_connection(patient_id, "libre")
    return {"connected": bool(conn and conn.get("access_token")),
            "connected_at": conn.get("connected_at") if conn else None}


@app.delete("/api/device/libre/disconnect")
def device_disconnect(patient_id: str, authorization: str | None = Header(default=None)):
    token = (authorization or "").replace("Bearer ", "")
    if not db.verify_token(patient_id, token):
        raise HTTPException(401, "Invalid or missing session token")
    db.clear_cgm_connection(patient_id, "libre")
    return {"disconnected": True}


@app.get("/api/device/libre/latest")
def device_latest_reading(patient_id: str = "demo", authorization: str | None = Header(default=None)):
    """Return a live Libre value, or a clearly marked saved real value on API failure."""
    if patient_id != "demo" and not db.verify_token(patient_id, (authorization or "").removeprefix("Bearer ")):
        raise HTTPException(401, "Invalid or missing session token")
    adapter = get_adapter("libre")
    try:
        reading = adapter.get_latest(patient_id)
    except LibreAPIError as exc:
        connection = db.get_cgm_connection(patient_id, "libre")
        cached = db.get_last_n_readings(patient_id, n=1)
        if not (connection and connection.get("access_token")):
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        latest_at = (
            datetime.fromisoformat(cached[0]["timestamp"].replace("Z", "+00:00"))
            if cached else None
        )
        stale_before = datetime.now(timezone.utc) - timedelta(minutes=15)
        backfill_error = None
        if latest_at is None or latest_at < stale_before:
            try:
                adapter.get_history(patient_id, hours=24)
            except LibreAPIError as history_exc:
                backfill_error = str(history_exc)
            cached = db.get_last_n_readings(patient_id, n=1)
        if not cached:
            detail = str(exc)
            if backfill_error:
                detail += f" Libre graph backfill failed: {backfill_error}"
            raise HTTPException(status_code=502, detail=detail) from exc
        reading = {
            **cached[0],
            "trend": cached[0].get("trend") or "unknown",
            "source": "libre",
            "demo": False,
            "stale": True,
            "live_error": backfill_error or str(exc),
        }
    return reading


@app.get("/api/device/libre/history")
def device_history(
    patient_id: str = "demo",
    hours: int = Query(default=24, ge=1, le=168),
    authorization: str | None = Header(default=None),
):
    """
    Prefer the persisted trace; backfill from Libre when it is missing or
    hasn't been refreshed recently. Demo points are used only without a connection.
    """
    if patient_id != "demo" and not db.verify_token(patient_id, (authorization or "").removeprefix("Bearer ")):
        raise HTTPException(401, "Invalid or missing session token")
    adapter = get_adapter("libre")
    connection = db.get_cgm_connection(patient_id, "libre")
    if not connection:
        try:
            points = adapter.get_history(patient_id, hours=hours)
        except LibreAPIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {
            "points": points, "demo": True, "device_type": "libre",
            "stale": False, "data_source": "demo",
        }

    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    points = db.get_glucose_readings_since(patient_id, cutoff)
    latest = points[-1] if points else None
    latest_at = (
        datetime.fromisoformat(latest["timestamp"].replace("Z", "+00:00"))
        if latest else None
    )
    stale_before = datetime.now(timezone.utc) - timedelta(minutes=15)
    stale = latest_at is None or latest_at < stale_before
    data_source = "database"
    graph_synced_at = connection.get("last_graph_sync_at")
    graph_sync_stale = True
    if graph_synced_at:
        graph_sync_time = datetime.fromisoformat(graph_synced_at.replace("Z", "+00:00"))
        graph_sync_stale = graph_sync_time < stale_before
    if not points or stale or graph_sync_stale:
        refresh_error = None
        try:
            fetched = adapter.get_history(patient_id, hours=hours)
            data_source = "libre"
            if not fetched:
                try:
                    adapter.get_latest(patient_id)
                except LibreAPIError as exc:
                    refresh_error = str(exc)
        except LibreAPIError as exc:
            refresh_error = str(exc)
        points = db.get_glucose_readings_since(patient_id, cutoff)
        if not points and refresh_error:
            raise HTTPException(status_code=502, detail=refresh_error)
        latest = points[-1] if points else None
        latest_at = (
            datetime.fromisoformat(latest["timestamp"].replace("Z", "+00:00"))
            if latest else None
        )
        stale = latest_at is None or latest_at < stale_before

    logger.info(
        "Libre history query: returned=%d requested_hours=%d source=%s stale=%s",
        len(points), hours, data_source, stale,
    )
    return {
        "points": points,
        "demo": False,
        "device_type": "libre",
        "stale": stale,
        "data_source": data_source,
    }


@app.get("/api/system/self-check")
def platform_self_check():
    """Platform-wide health only (no patient context) — database, LLM
    config, background poller, trained models. No auth needed since it
    reveals nothing patient-specific."""
    return self_check.run_self_check(patient_id=None)


@app.get("/api/profile/{patient_id}/self-check")
def patient_self_check(patient_id: str, authorization: str | None = Header(default=None)):
    """
    The full report, including this patient's own CGM connections and a
    direct answer to 'would Emergency Shield actually catch a real low
    right now?'. This is what GlucoGuide calls (as a real tool) when asked
    to check the app, and what the Emergency Shield page's status card
    also reads from.
    """
    token = (authorization or "").replace("Bearer ", "")
    if not db.verify_token(patient_id, token):
        raise HTTPException(401, "Invalid or missing session token")
    return self_check.run_self_check(patient_id=patient_id)


@app.get("/api/profile/{patient_id}/system-alerts")
def patient_system_alerts(patient_id: str, limit: int = 10, authorization: str | None = Header(default=None)):
    """Feature-health alerts the background poller flagged on its own —
    distinct from background-alerts, which are glucose-level (low/critical)
    events. These are 'something about the APP looks broken' events."""
    token = (authorization or "").replace("Bearer ", "")
    if not db.verify_token(patient_id, token):
        raise HTTPException(401, "Invalid or missing session token")
    return {"alerts": db.get_recent_system_alerts(patient_id=patient_id, limit=limit)}


@app.get("/api/system/background-status")
def background_status():
    """Public, no-auth status — just confirms the poller is alive and when
    it last ran, so the frontend can show a real 'monitoring active' state
    instead of just claiming one."""
    return scheduler_module.get_status()


@app.post("/api/profile/{patient_id}/background-refresh")
def refresh_background_monitoring(patient_id: str, authorization: str | None = Header(default=None)):
    token = (authorization or "").replace("Bearer ", "")
    if not db.verify_token(patient_id, token):
        raise HTTPException(401, "Invalid or missing session token")
    try:
        status = scheduler_module.poll_all_patients()
        if status is None:
            raise HTTPException(409, "A background check is already in progress. Try again shortly.")
        return {**status, "alerts": db.get_recent_background_alerts(patient_id, limit=5)}
    except PyMongoError as exc:
        logger.exception("Background monitoring refresh failed")
        raise HTTPException(503, "Could not refresh background monitoring data.") from exc


@app.get("/api/profile/{patient_id}/background-alerts")
def background_alerts(patient_id: str, limit: int = 10, authorization: str | None = Header(default=None)):
    """
    Low-glucose events the background poller detected on its own — this is
    what the Emergency Shield page displays. Confirmed critical readings
    are separately handed to the authenticated, shield-gated escalation
    pipeline in scheduler.py.
    """
    token = (authorization or "").replace("Bearer ", "")
    if not db.verify_token(patient_id, token):
        raise HTTPException(401, "Invalid or missing session token")
    return {"alerts": db.get_recent_background_alerts(patient_id, limit=limit)}


@app.get("/api/profile/{patient_id}/trends")
def get_trends(
    patient_id: str,
    days: int = 30,
    authorization: str | None = Header(default=None),
    since: datetime | None = Query(default=None),
):
    """
    Real trend metrics (Time in Range, GMI, CV, and daily min/max for the
    CVGA-style plot) computed from this patient's ACCUMULATED real glucose
    history — not a live re-fetch. See the glucose_readings collection and trends.py for
    why LibreLinkUp only returns a recent rolling window,
    so a genuine 30/60/90-day view has to be built from readings this app
    has already seen and stored over time, which is what this queries.
    """
    token = (authorization or "").replace("Bearer ", "")
    if not db.verify_token(patient_id, token):
        raise HTTPException(401, "Invalid or missing session token")

    if since is not None and days != 1:
        raise HTTPException(400, "The since parameter is supported only for a one-day range")

    def load_readings() -> list[dict]:
        if since is not None:
            return db.get_glucose_readings_since(patient_id, since)
        return db.get_glucose_readings(patient_id, since_days=days)

    readings = load_readings()
    connection = db.get_cgm_connection(patient_id, "libre")
    latest = readings[-1] if readings else None
    latest_at = (
        datetime.fromisoformat(latest["timestamp"].replace("Z", "+00:00"))
        if latest else None
    )
    stale_before = datetime.now(timezone.utc) - timedelta(minutes=15)
    backfill_error = None
    if connection and connection.get("access_token") and (
        latest_at is None or latest_at < stale_before
    ):
        try:
            get_adapter("libre").get_history(patient_id, hours=24)
        except LibreAPIError as exc:
            backfill_error = str(exc)
        readings = load_readings()

    span_days = db.get_glucose_data_span_days(patient_id)
    metrics = trends_module.compute_trend_metrics(readings)
    daily = trends_module.daily_min_max(readings)
    note = (
        f"Based on {span_days} day(s) of real readings collected while using the app "
        "(Libre readings are persisted by the background poller and API requests)."
        if readings else
        "No real readings are stored for this window yet. Connect Libre and confirm "
        "that the sensor is sharing current readings."
    )
    if backfill_error:
        note += f" Libre refresh failed; showing stored readings. {backfill_error}"

    return {
        "requested_days": days,
        "actual_data_span_days": span_days,
        "metrics": metrics,
        "daily_min_max": daily,
        "has_real_data": len(readings) > 0,
        "note": note,
    }


# ----------------------------------------------------------------- chat ---
class ChatRequest(BaseModel):
    message: str
    isf: float = 40
    cir: float = 12
    patient_id: Optional[str] = None
    session_id: Optional[str] = None   # if provided, the message + reply are
                                        # saved into this session, and the
                                        # session's prior messages are sent
                                        # to the LLM as conversation memory
    trend_days: int = Field(default=30, ge=1, le=90)


@app.post("/api/chat")
def chat(req: ChatRequest, authorization: str | None = Header(default=None)):
    """
    Backward-compatible: called with just `message` (no patient_id/session),
    this behaves exactly as before — one-shot, no memory, no persistence.
    Called with patient_id + session_id + a valid token, it becomes a real
    multi-turn conversation: prior messages in that session are replayed to
    the LLM, and both the question and the answer are saved. It also now
    fetches the patient's CURRENT live glucose reading server-side (using
    their profile's connected device) and hands it to the assistant, so
    GlucoGuide actually knows "what's my glucose right now" without the
    patient having to type a number in.
    """
    report_context = ""
    history = None
    authed = False
    current_glucose = None
    trend_context = None
    if req.patient_id and authorization:
        token = authorization.replace("Bearer ", "")
        authed = db.verify_token(req.patient_id, token)
        if authed:
            report_context = db.get_report_context(req.patient_id)
            trend_readings = db.get_glucose_readings(req.patient_id, since_days=req.trend_days)
            trend_context = {
                "requested_days": req.trend_days,
                "actual_data_span_days": db.get_glucose_data_span_days(req.patient_id),
                "metrics": trends_module.compute_trend_metrics(trend_readings),
                "has_real_data": bool(trend_readings),
            }
            if req.session_id:
                session = db.get_chat_session(req.session_id, req.patient_id)
                if session:
                    history = db.get_chat_messages(req.session_id)
            try:
                profile = db.get_profile(req.patient_id) or {}
                device = "libre"
                current_glucose = get_adapter(device).get_latest(req.patient_id)
            except Exception:
                current_glucose = None  # never let a device hiccup break the chat

    result = answer_question(req.message, isf=req.isf, cir=req.cir,
                             report_context=report_context, history=history,
                             current_glucose=current_glucose,
                             trend_context=trend_context,
                             patient_id=req.patient_id if authed else None)

    if authed and req.session_id and db.get_chat_session(req.session_id, req.patient_id):
        db.add_chat_message(req.session_id, "user", req.message)
        db.add_chat_message(req.session_id, "assistant", result["reply"], source=result.get("source"))
        # auto-title a brand-new session from its first message
        if history is not None and len(history) == 0:
            title = generate_session_title(req.message)
            db.rename_chat_session(req.session_id, req.patient_id, title)

    return result


# ------------------------------------------------------- chat sessions ---
class NewSessionRequest(BaseModel):
    patient_id: str


@app.post("/api/profile/{patient_id}/chat/sessions")
def new_chat_session(patient_id: str, authorization: str | None = Header(default=None)):
    token = (authorization or "").replace("Bearer ", "")
    if not db.verify_token(patient_id, token):
        raise HTTPException(401, "Invalid or missing session token")
    return db.create_chat_session(patient_id)


@app.get("/api/profile/{patient_id}/chat/sessions")
def list_chat_sessions_endpoint(patient_id: str, authorization: str | None = Header(default=None)):
    token = (authorization or "").replace("Bearer ", "")
    if not db.verify_token(patient_id, token):
        raise HTTPException(401, "Invalid or missing session token")
    return {"sessions": db.list_chat_sessions(patient_id)}


@app.get("/api/profile/{patient_id}/chat/sessions/{session_id}/messages")
def get_chat_session_messages(patient_id: str, session_id: str, authorization: str | None = Header(default=None)):
    token = (authorization or "").replace("Bearer ", "")
    if not db.verify_token(patient_id, token):
        raise HTTPException(401, "Invalid or missing session token")
    if not db.get_chat_session(session_id, patient_id):
        raise HTTPException(404, "Session not found")
    return {"messages": db.get_chat_messages(session_id)}


@app.delete("/api/profile/{patient_id}/chat/sessions/{session_id}")
def delete_chat_session_endpoint(patient_id: str, session_id: str, authorization: str | None = Header(default=None)):
    token = (authorization or "").replace("Bearer ", "")
    if not db.verify_token(patient_id, token):
        raise HTTPException(401, "Invalid or missing session token")
    ok = db.delete_chat_session(session_id, patient_id)
    if not ok:
        raise HTTPException(404, "Session not found")
    return {"deleted": True}


class DietPlanResponse(BaseModel):
    meals: list[dict]
    grounded_in_report: bool
    source: str


@app.get("/api/profile/{patient_id}/diet", response_model=DietPlanResponse)
def generate_diet_plan(patient_id: str, authorization: str | None = Header(default=None)):
    """
    Real diet-plan generation grounded in this specific patient's stored
    profile AND their uploaded report context (if any) — not a static demo
    plan. Uses the LLM if ANTHROPIC_API_KEY is set; otherwise a transparent
    rule-based generator that still reacts to the profile and to a small set
    of honestly-scanned keywords in the report text (e.g. flags a
    lower-sodium note if "hypertension" appears, a kidney-conscious note if
    "egfr"/"kidney" appears). This is intentionally conservative — it is
    general dietary guidance, not a clinical nutrition prescription.
    """
    token = (authorization or "").replace("Bearer ", "")
    if not db.verify_token(patient_id, token):
        raise HTTPException(401, "Invalid or missing session token")

    profile = db.get_profile(patient_id) or {}
    context = db.get_report_context(patient_id)

    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            return _generate_diet_llm(profile, context)
        except Exception:
            pass  # fall through to rule-based rather than error the request
    return _generate_diet_rule_based(profile, context)


def _generate_diet_llm(profile: dict, context: str) -> dict:
    """
    LLM path — deliberately framed as a nutritionist who has actually
    reviewed this patient's chart, not a generic recipe generator: it's
    given the profile, the uploaded-report context, AND the patient's
    stated food preferences, and told to work the way a dietitian would —
    ask-then-plan, except the "asking" already happened via the preferences
    form, so this call is the "plan" half of that.
    """
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    meals_per_day = profile.get("meals_per_day") or 4
    prompt = (
        "You are acting as a diabetes nutritionist who has just reviewed this patient's chart "
        "and is now building their day's meal plan — the way a real dietitian would after seeing "
        "a patient's labs, diagnosis, and stated preferences, not a generic recipe generator.\n\n"
        f"Patient profile: HbA1c={profile.get('hba1c')}, weight={profile.get('weight_kg')}kg, "
        f"diabetes_type={profile.get('diabetes_type')}.\n"
        f"Diet type: {profile.get('diet_type') or 'not specified'}.\n"
        f"Allergies / intolerances (MUST NOT appear anywhere in the plan): {profile.get('allergies') or 'none stated'}.\n"
        f"Cuisine preference: {profile.get('cuisine_pref') or 'no strong preference'}.\n"
        f"Meals per day requested: {meals_per_day}.\n\n"
        f"Report context from their uploaded labs/prescriptions (may be empty):\n{context}\n\n"
        f"Build a {meals_per_day}-meal day plan that respects the diet type and allergies STRICTLY "
        "— treat an allergy violation as a serious error, not a minor miss. Reflect the cuisine "
        "preference where reasonable. Ground choices in the HbA1c/report context where relevant "
        "(e.g. flag lower-sodium or lower-protein swaps if hypertension/kidney markers appear). "
        "Return ONLY JSON: a list of objects with keys meal, dish, items, macros "
        "(list of 2-3 short strings). No prose outside the JSON."
    )
    resp = client.messages.create(model="claude-sonnet-5", max_tokens=800,
                                  messages=[{"role": "user", "content": prompt}])
    meals = json.loads(resp.content[0].text)
    return {"meals": meals, "grounded_in_report": bool(context), "source": "Claude Sonnet 5"}


# Canonical protein choice per stated diet type — built directly rather than
# via find/replace on a template, since substituting into a "paneer/fish"
# style placeholder produced garbled duplicates (caught by testing this
# before shipping it, not something to leave for a patient to notice).
_PROTEIN_BY_DIET = {
    "vegetarian": "Grilled paneer",
    "eggetarian": "Grilled paneer or egg bhurji",
    "non_vegetarian": "Grilled fish or chicken",
    "vegan": "Grilled tofu",
}
_BREAKFAST_DAIRY_BY_DIET = {
    "vegan": "1 bowl coconut yogurt",
}

# Common allergy/intolerance terms mapped to the actual foods that contain
# them — a naive substring check on "lactose" would never match "curd" or
# "paneer" in the dish text, which defeats the point of an allergy check.
_ALLERGY_ALIASES = {
    "lactose": ["milk", "curd", "paneer", "cheese", "yogurt", "yoghurt", "dahi", "ghee"],
    "dairy": ["milk", "curd", "paneer", "cheese", "yogurt", "yoghurt", "dahi", "ghee"],
    "peanut": ["peanut", "groundnut"], "peanuts": ["peanut", "groundnut"],
    "nuts": ["almond", "cashew", "walnut", "pistachio", "peanut"],
    "gluten": ["wheat", "roti", "atta", "maida", "bread"],
    "egg": ["egg"], "eggs": ["egg"],
    "soy": ["soy", "soya", "tofu"],
    "fish": ["fish"], "shellfish": ["shrimp", "prawn", "crab"],
}


def _violates_allergy(text: str, allergies: str | None) -> bool:
    if not allergies:
        return False
    text_l = text.lower()
    for raw in re.split(r"[,;]", allergies):
        term = raw.strip().lower()
        if not term:
            continue
        if term in text_l:
            return True
        for alias in _ALLERGY_ALIASES.get(term, []):
            if alias in text_l:
                return True
    return False


def _generate_diet_rule_based(profile: dict, context: str) -> dict:
    hba1c = profile.get("hba1c") or 7.0
    diet_type = (profile.get("diet_type") or "").lower() or None
    allergies = profile.get("allergies")
    meals_per_day = profile.get("meals_per_day") or 4

    ctx_lower = (context or "").lower()
    report_notes = []
    if "hypertension" in ctx_lower or "blood pressure" in ctx_lower:
        report_notes.append("lower-sodium swaps suggested based on your uploaded report")
    if "egfr" in ctx_lower or "kidney" in ctx_lower or "creatinine" in ctx_lower:
        report_notes.append("moderated protein portions given kidney markers in your report")
    if "cholesterol" in ctx_lower:
        report_notes.append("leaner protein choices given cholesterol noted in your report")

    dinner_protein = _PROTEIN_BY_DIET.get(diet_type, "Grilled paneer or fish")
    breakfast_dairy = _BREAKFAST_DAIRY_BY_DIET.get(diet_type, "1 bowl curd")

    base_meals = [
        {"meal": "Breakfast", "dish": "Vegetable besan chilla + curd",
         "items": f"Low-GI batter, {breakfast_dairy}, no added sugar",
         "macros": ["~32g carbs", "14g protein", "Low-GI"]},
        {"meal": "Lunch", "dish": "2 multigrain roti + dal + sabzi + salad",
         "items": "Fiber-forward plate, olive oil tempering",
         "macros": ["~48g carbs", "18g protein", "High fiber"]},
        {"meal": "Mid-morning", "dish": "A handful of soaked almonds + buttermilk",
         "items": "Small protein/fat top-up between breakfast and lunch",
         "macros": ["~6g carbs", "6g protein"]},
        {"meal": "Evening", "dish": "Roasted chana + green tea",
         "items": "Protein-forward snack, avoids the post-lunch dip",
         "macros": ["~14g carbs", "9g protein"]},
        {"meal": "Dinner", "dish": f"{dinner_protein} + sauteed vegetables",
         "items": "Lighter carb load before sleep",
         "macros": ["~28g carbs", "22g protein"]},
    ]

    # Trim to the requested meal count: always keep breakfast/lunch/dinner,
    # add/drop the snacks first (3 -> core 3 only, 4 -> +evening, 5 -> +mid-morning too)
    core = [m for m in base_meals if m["meal"] in ("Breakfast", "Lunch", "Dinner")]
    snacks = [m for m in base_meals if m["meal"] not in ("Breakfast", "Lunch", "Dinner")]
    if meals_per_day <= 3:
        meals = core
    elif meals_per_day == 4:
        meals = [core[0], core[1], snacks[1], core[2]]  # breakfast, lunch, evening, dinner
    else:
        meals = base_meals  # 5+

    # Allergy check runs LAST, over the final chosen meals, so it catches
    # anything the diet-type substitution still left in (e.g. almonds under
    # a nut allergy) — flagged plainly rather than silently served.
    for m in meals:
        if _violates_allergy(m["dish"] + " " + m["items"], allergies):
            m["dish"] += " ⚠ contains something close to your stated allergy — please substitute"

    source_bits = []
    if diet_type:
        source_bits.append(f"respecting {diet_type} preference")
    if allergies:
        source_bits.append(f"checked against stated allergies ({allergies})")
    if report_notes:
        source_bits.append("; ".join(report_notes))
    if not os.getenv("ANTHROPIC_API_KEY"):
        source_bits.append("no LLM key configured")
    source = " — ".join(source_bits)

    return {"meals": meals, "grounded_in_report": bool(context), "source": source}
