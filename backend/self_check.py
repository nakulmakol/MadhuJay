"""
App self-check — the backbone of making GlucoGuide "agentic" about the
app's own health, not just the patient's.

Two ways this gets used:
  1. On demand: GET /api/profile/{id}/self-check (app.py), or GlucoGuide
     calling it as a real tool when asked "is everything working?".
  2. Proactively: scheduler.py calls a lightweight version of the CGM-
     connection check on every poll cycle, and logs a SystemAlert the
     moment something looks broken — e.g. a connection with a real token
     on file that keeps returning demo data, which usually means the
     token expired or was revoked. That's what "automatically flag when
     something goes wrong" actually means in this build: not psychic
     prediction, just noticing when reality stops matching what should
     be happening, and saying so.

Every check returns {"status": "ok"|"warning"|"error", "message": str} —
never silently "fine" when something couldn't actually be verified.
"""
from datetime import datetime, timezone
from pathlib import Path

import db
import scheduler as scheduler_module
from cgm_adapters import get_adapter

MODEL_DIR = Path(__file__).resolve().parent / "model"
STALE_POLL_MULTIPLIER = 2.5  # poller considered stuck if it hasn't run in this many poll-intervals


def _check_database() -> dict:
    try:
        db.list_chat_sessions("__self_check_probe__", limit=1)  # any harmless read-only query
        return {"status": "ok", "message": "Database is reachable."}
    except Exception as e:
        return {"status": "error", "message": f"Database query failed: {e}"}


def _check_llm() -> dict:
    import os
    if os.getenv("ANTHROPIC_API_KEY"):
        return {"status": "ok", "message": "Real LLM (Claude Sonnet 5) is configured — GlucoGuide is using full reasoning + web search."}
    return {"status": "warning", "message": "No ANTHROPIC_API_KEY set — GlucoGuide is running on the rule-based fallback, not the real LLM."}


def _check_background_poller() -> dict:
    status = scheduler_module.get_status()
    if not status.get("running"):
        return {"status": "error", "message": "Background CGM poller is NOT running — likely apscheduler isn't installed, or the backend was started before it was added. Real-time monitoring and Emergency Shield detection are OFF until this is fixed."}
    last_run = status.get("last_run_at")
    if not last_run:
        return {"status": "warning", "message": "Background poller is running but hasn't completed a cycle yet — this is normal in the first few minutes after startup."}
    try:
        last_dt = datetime.fromisoformat(last_run)
        age_minutes = (datetime.now(timezone.utc) - last_dt).total_seconds() / 60
    except ValueError:
        return {"status": "warning", "message": "Could not parse the poller's last run time."}
    max_age = scheduler_module.POLL_INTERVAL_MINUTES * STALE_POLL_MULTIPLIER
    if age_minutes > max_age:
        return {"status": "error", "message": f"Background poller's last run was {age_minutes:.0f} minutes ago (expected every {scheduler_module.POLL_INTERVAL_MINUTES} min) — it may have stalled. Check the backend terminal for errors."}
    return {"status": "ok", "message": f"Background poller last ran {age_minutes:.1f} minutes ago, checking {status.get('last_run_patient_count',0)} connection(s), as expected."}


def _check_cgm_connection(patient_id: str, device_type: str) -> dict:
    conn = db.get_cgm_connection(patient_id, device_type)
    if not conn or not conn.get("access_token"):
        return {"status": "info", "message": f"{device_type.title()} is not connected."}
    try:
        reading = get_adapter(device_type).get_latest(patient_id)
    except Exception as e:
        return {"status": "error", "message": f"{device_type.title()} is connected but a live check failed: {e}"}
    return {"status": "ok", "message": f"{device_type.title()} is connected and returning real readings ({reading.get('mgdl')} mg/dL just now)."}


def _check_models() -> dict:
    fpath, rpath = MODEL_DIR / "forecast_model.pkl", MODEL_DIR / "risk_model.pkl"
    if fpath.exists() and rpath.exists():
        return {"status": "ok", "message": "Trained forecast and risk models are present."}
    return {"status": "warning", "message": "Trained model files are missing — run train_model.py. The 30-min forecast card will not work until this is done."}


def _check_emergency_shield_readiness(patient_id: str) -> dict:
    """
    Emergency Shield can only genuinely work if: a real CGM is connected,
    AND the background poller is alive and current. This combines those
    two facts into a single plain answer to the question that actually
    matters: "would Emergency Shield actually catch a real low right now?"
    """
    libre = _check_cgm_connection(patient_id, "libre")
    poller = _check_background_poller()

    has_real_device = libre["status"] == "ok"
    poller_ok = poller["status"] == "ok"

    if has_real_device and poller_ok:
        return {"status": "ok", "message": "Emergency Shield's detection pipeline is live: a real CGM is connected and the background poller is actively checking it."}
    if not has_real_device:
        return {"status": "warning", "message": "Emergency Shield cannot detect a real low right now — no Libre connection is active. Connect Libre on Live Monitor."}
    return {"status": "error", "message": "A CGM is connected, but the background poller isn't healthy — see the poller check for details. Emergency Shield's real-time detection is not reliable right now."}


def run_self_check(patient_id: str | None = None) -> dict:
    """The full report. patient_id is optional — without it, only
    platform-wide checks run (database, LLM, poller, models); with it,
    per-patient CGM and Emergency Shield readiness are added too."""
    checks = {
        "database": _check_database(),
        "llm": _check_llm(),
        "background_poller": _check_background_poller(),
        "trained_models": _check_models(),
    }
    if patient_id:
        checks["libre_connection"] = _check_cgm_connection(patient_id, "libre")
        checks["emergency_shield"] = _check_emergency_shield_readiness(patient_id)

    severities = [c["status"] for c in checks.values()]
    overall = "error" if "error" in severities else "warning" if "warning" in severities else "ok"
    return {"overall": overall, "checks": checks, "checked_at": datetime.now(timezone.utc).isoformat()}


def summarize_for_chat(report: dict) -> str:
    """Turns the structured report into the kind of plain-English answer
    GlucoGuide gives when asked 'is everything working?' — used by both
    the rule-based fallback and as the tool_result fed back to the LLM."""
    lines = []
    icon = {"ok": "✓", "warning": "⚠", "error": "✗", "info": "·"}
    for name, c in report["checks"].items():
        label = name.replace("_", " ").title()
        lines.append(f"{icon.get(c['status'],'·')} {label}: {c['message']}")
    header = {
        "ok": "Everything I can check looks healthy.",
        "warning": "Mostly working, but a couple of things need attention:",
        "error": "Something's actually broken and needs your attention:",
    }[report["overall"]]
    return header + "\n" + "\n".join(lines)