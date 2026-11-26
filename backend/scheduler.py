"""
Background CGM polling — runs on a timer inside the FastAPI process itself,
started from app.py's startup hook. As long as the backend server process
is alive, this keeps checking every patient with a real CGM connection —
completely independent of whether anyone has a browser tab open.

Read this before assuming "background" means "24/7 no matter what":
  - It means independent of the BROWSER — close the tab, this keeps running.
  - It does NOT mean independent of the SERVER — if you stop uvicorn, or
    your laptop sleeps/shuts down, polling stops with it. For genuine
    24/7-regardless-of-your-laptop operation, this same code needs to run
    on an always-on host (Railway, etc. — see the deployment steps from
    earlier in this project). Locally, it runs for as long as your
    `uvicorn` terminal is alive.

For each distinct reading, Emergency Shield evaluates thresholds when enabled.
A critical reading below 54 mg/dL that is falling triggers voice calls
to all saved contacts.
"""
import logging
from datetime import datetime, timezone
from threading import Lock

import db
from cgm_adapters import get_adapter
from emergency import EmergencyPipeline

logger = logging.getLogger("madhujay.scheduler")

POLL_INTERVAL_MINUTES = 5
LOW_THRESHOLD_MGDL = 70
CRITICAL_THRESHOLD_MGDL = 54

_status = {
    "running": False,
    "last_run_at": None,
    "last_run_patient_count": 0,
    "last_run_alerts": 0,
    "last_run_failures": 0,
}

_poll_lock = Lock()


def get_status() -> dict:
    return dict(_status)


def poll_all_patients() -> dict | None:
    if not _poll_lock.acquire(blocking=False):
        return None
    try:
        return _poll_all_patients()
    finally:
        _poll_lock.release()


def _poll_all_patients() -> dict:
    """The actual job body — called on a timer. Loops every patient with a
    Libre connection, fetches their latest reading via the Libre adapter,
    stores it, flags low readings, and starts the Emergency Shield pipeline
    for confirmed critical lows when the patient has enabled the feature."""
    connections = db.get_all_active_cgm_connections()
    alerts_this_run = 0
    failed_connections = 0
    emergency_pipeline = EmergencyPipeline()

    for conn in connections:
        patient_id, device_type = conn["patient_id"], conn["device_type"]
        try:
            adapter = get_adapter(device_type)
            reading = adapter.get_latest(patient_id)
            if reading.get("demo", True):
                failed_connections += 1
                logger.error(
                    "[scheduler] active Libre connection returned demo data; refusing to store "
                    "it as a real reading for patient=%s",
                    patient_id,
                )
                continue
            mgdl = reading.get("mgdl")
            if mgdl is None:
                failed_connections += 1
                continue
            profile = db.get_profile(patient_id) or {}
            if profile.get("shield_enabled"):
                evaluation = emergency_pipeline.evaluate_new_reading(
                    patient_id, reading, device_type
                )
                if evaluation.get("status") == "low_alert" or evaluation.get("triggered"):
                    alerts_this_run += 1
                logger.info(
                    "[scheduler] Emergency Shield reading evaluation: patient=%s status=%s",
                    patient_id, evaluation.get("status", evaluation.get("reason")),
                )
            elif mgdl < CRITICAL_THRESHOLD_MGDL:
                db.add_background_alert(patient_id, device_type, mgdl, "critical")
                alerts_this_run += 1
                logger.warning("[scheduler] CRITICAL low detected: patient=%s mgdl=%s", patient_id, mgdl)
            elif mgdl < LOW_THRESHOLD_MGDL:
                db.add_background_alert(patient_id, device_type, mgdl, "low")
                alerts_this_run += 1
                logger.info("[scheduler] Low detected: patient=%s mgdl=%s", patient_id, mgdl)
        except Exception:
            failed_connections += 1
            logger.exception(
                "[scheduler] Libre poll failed for patient=%s; preserving the stored "
                "connection and skipping this cycle",
                patient_id,
            )

    _status.update(
        last_run_at=datetime.now(timezone.utc).isoformat(),
        last_run_patient_count=len(connections),
        last_run_alerts=alerts_this_run,
        last_run_failures=failed_connections,
    )
    logger.info("[scheduler] poll complete: %s connection(s), %s alert(s)", len(connections), alerts_this_run)
    return get_status()


def start_scheduler():
    """Called once from app.py's startup hook."""
    try:
        from apscheduler.schedulers.asyncio import AsyncIOScheduler
    except ImportError:
        logger.warning("[scheduler] apscheduler not installed — background polling is OFF. "
                       "Run: pip install apscheduler")
        return None

    scheduler = AsyncIOScheduler()
    scheduler.add_job(poll_all_patients, "interval", minutes=POLL_INTERVAL_MINUTES,
                      id="cgm_poll", next_run_time=datetime.now(timezone.utc))  # run once immediately, then on interval
    scheduler.start()
    _status["running"] = True
    logger.info(f"[scheduler] background CGM polling started — every {POLL_INTERVAL_MINUTES} min")
    return scheduler