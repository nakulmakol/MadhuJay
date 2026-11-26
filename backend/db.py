"""MongoDB persistence for MadhuJay application data."""
import json
import logging
import math
import os
import secrets
import time
import uuid
from collections.abc import Callable
from io import BytesIO
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TypeVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv
from gridfs import GridFSBucket
from gridfs.errors import NoFile
from pymongo import ASCENDING, DESCENDING, MongoClient, ReturnDocument
from pymongo.errors import AutoReconnect, DuplicateKeyError, PyMongoError
from pymongo.collection import Collection
from pymongo.database import Database

_T = TypeVar("_T")
logger = logging.getLogger("madhujay.db")

load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

# Keep the Atlas SRV DNS hostname from Atlas in this URI; do not pin a
# resolved cluster IP because Atlas can rotate its backing addresses.
MONGODB_URI = os.getenv("MONGODB_URI")
if not MONGODB_URI:
    raise RuntimeError(
        "MONGODB_URI is not set. Add the MongoDB Atlas connection string to backend/.env."
    )

client = MongoClient(
    MONGODB_URI,
    serverSelectionTimeoutMS=10000,
    connectTimeoutMS=10000,
    tz_aware=True,
    retryReads=True,
    retryWrites=True,
)
database: Database = client.get_default_database(default="madhujay")

patients = database["patients"]
profiles = database["profiles"]
reports = database["reports"]
cgm_connections = database["cgm_connections"]
log_entries = database["log_entries"]
glucose_readings = database["glucose_readings"]
background_alerts = database["background_alerts"]
chat_sessions = database["chat_sessions"]
chat_messages = database["chat_messages"]
system_alerts = database["system_alerts"]
emergency_contacts = database["emergency_contacts"]
patient_locations = database["patient_locations"]
emergency_events = database["emergency_events"]
counters = database["counters"]
report_files = GridFSBucket(database, bucket_name="report_files")


def normalize_glucose_timestamp(value: datetime | str | int | float) -> datetime:
    """Convert Libre timestamps and common epoch forms to an aware UTC datetime."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        epoch = float(value)
        if abs(epoch) > 100_000_000_000:
            epoch /= 1000
        parsed = datetime.fromtimestamp(epoch, timezone.utc)
    elif isinstance(value, str):
        timestamp = value.strip()
        try:
            parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError:
            parsed = None
            for date_format in (
                "%m/%d/%Y %I:%M:%S %p",
                "%m/%d/%Y %I:%M %p",
                "%m/%d/%Y %H:%M:%S",
            ):
                try:
                    parsed = datetime.strptime(timestamp, date_format)
                    break
                except ValueError:
                    continue
            if parsed is None:
                raise ValueError("Unsupported glucose timestamp format")
    else:
        raise TypeError("Glucose timestamp must be a datetime, string, or epoch")

    if parsed.tzinfo is None:
        timezone_name = os.getenv("LIBRELINKUP_TIMEZONE", "Asia/Kolkata")
        try:
            local_timezone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError:
            if timezone_name != "Asia/Kolkata":
                raise ValueError(
                    f"Timezone data is unavailable for LIBRELINKUP_TIMEZONE={timezone_name}"
                )
            local_timezone = timezone(timedelta(hours=5, minutes=30))
        parsed = parsed.replace(tzinfo=local_timezone)
    return parsed.astimezone(timezone.utc)


def _create_indexes() -> None:
    patients.create_index([("contact", ASCENDING)], unique=True)
    profiles.create_index([("patient_id", ASCENDING)], unique=True)
    reports.create_index([("patient_id", ASCENDING), ("uploaded_at", DESCENDING)])
    cgm_connections.create_index(
        [("patient_id", ASCENDING), ("device_type", ASCENDING)], unique=True
    )
    glucose_readings.create_index(
        [("patient_id", ASCENDING), ("reading_at", ASCENDING)], unique=True
    )
    glucose_readings.create_index([("patient_id", ASCENDING), ("reading_at", DESCENDING)])
    background_alerts.create_index([("patient_id", ASCENDING), ("detected_at", DESCENDING)])
    chat_sessions.create_index([("patient_id", ASCENDING), ("updated_at", DESCENDING)])
    chat_messages.create_index([("session_id", ASCENDING), ("created_at", ASCENDING)])
    system_alerts.create_index([("patient_id", ASCENDING), ("detected_at", DESCENDING)])
    emergency_contacts.create_index([("patient_id", ASCENDING), ("created_at", ASCENDING)])
    emergency_events.create_index([("patient_id", ASCENDING), ("triggered_at", DESCENDING)])
    emergency_events.create_index([("status", ASCENDING), ("triggered_at", ASCENDING)])


def _retry_atlas(operation: Callable[[], _T]) -> _T:
    for attempt in range(5):
        try:
            return operation()
        except AutoReconnect:
            if attempt == 4:
                raise
            time.sleep(0.5 * (attempt + 1))


def ping_database() -> None:
    _retry_atlas(lambda: client.admin.command("ping"))


ping_database()
_retry_atlas(_create_indexes)

_PROFILE_DEFAULTS = {
    "full_name": None,
    "age": None,
    "sex": None,
    "height_cm": None,
    "weight_kg": None,
    "diabetes_type": None,
    "hba1c": None,
    "isf": None,
    "cir": None,
    "cgm_device": None,
    "diagnosis_year": None,
    "notes": None,
    "diet_type": None,
    "allergies": None,
    "cuisine_pref": None,
    "meals_per_day": None,
    "shield_enabled": False,
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(value: datetime | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def _next_id(name: str) -> int:
    result = counters.find_one_and_update(
        {"_id": name},
        {"$inc": {"value": 1}},
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    return result["value"]


def _without_id(document: dict) -> dict:
    document["id"] = document.pop("_id")
    return document


def _documents(collection: Collection, query: dict, limit: int, sort: list) -> list[dict]:
    return [_without_id(doc) for doc in collection.find(query).sort(sort).limit(limit)]


def get_or_create_patient(contact: str) -> tuple[str, str, bool]:
    patient = patients.find_one({"contact": contact})
    if patient:
        return patient["_id"], patient["token"], False

    patient_id = str(uuid.uuid4())
    token = secrets.token_urlsafe(32)
    try:
        patients.insert_one({
            "_id": patient_id,
            "contact": contact,
            "token": token,
            "created_at": _utcnow(),
        })
    except DuplicateKeyError:
        patient = patients.find_one({"contact": contact})
        if patient is None:
            raise
        return patient["_id"], patient["token"], False
    profiles.insert_one({"patient_id": patient_id, **_PROFILE_DEFAULTS, "updated_at": _utcnow()})
    return patient_id, token, True


def get_profile(patient_id: str) -> dict | None:
    profile = profiles.find_one({"patient_id": patient_id})
    if not profile:
        return None
    profile.pop("_id", None)
    return profile


def update_profile(patient_id: str, data: dict) -> dict:
    allowed = set(_PROFILE_DEFAULTS)
    updates = {key: value for key, value in data.items() if key in allowed and value is not None}
    profiles.update_one(
        {"patient_id": patient_id},
        {"$set": {**updates, "updated_at": _utcnow()},
         "$setOnInsert": {
             "patient_id": patient_id,
             **{key: value for key, value in _PROFILE_DEFAULTS.items() if key not in updates},
         }},
        upsert=True,
    )
    return get_profile(patient_id) or {}


def add_report(patient_id: str, filename: str, kind: str,
               extracted_json: str | None, contents: bytes) -> int:
    report_id = _next_id("reports")
    file_id = report_files.upload_from_stream(
        filename, BytesIO(contents), metadata={"patient_id": patient_id, "report_id": report_id}
    )
    try:
        reports.insert_one({
            "_id": report_id,
            "patient_id": patient_id,
            "filename": filename,
            "file_id": file_id,
            "kind": kind,
            "extracted_json": extracted_json,
            "uploaded_at": _utcnow(),
        })
    except PyMongoError:
        report_files.delete(file_id)
        raise
    return report_id


def get_reports(patient_id: str, limit: int = 20) -> list[dict]:
    rows = _documents(
        reports, {"patient_id": patient_id}, limit, [("uploaded_at", DESCENDING)]
    )
    for report in rows:
        report["uploaded_at"] = _iso_utc(report.get("uploaded_at"))
    return [{
        "id": report["id"], "filename": report["filename"], "kind": report["kind"],
        "extracted_json": report.get("extracted_json"), "uploaded_at": report["uploaded_at"],
    } for report in rows]


def get_report(patient_id: str, report_id: int) -> dict | None:
    report = reports.find_one({"_id": report_id, "patient_id": patient_id})
    if not report:
        return None
    return {"id": report["_id"], "filename": report["filename"], "file_id": report["file_id"]}


def get_report_file(patient_id: str, report_id: int):
    report = reports.find_one(
        {"_id": report_id, "patient_id": patient_id}, {"file_id": 1}
    )
    if not report:
        return None
    try:
        return report_files.open_download_stream(report["file_id"])
    except NoFile:
        return None


def get_report_context(patient_id: str, max_chars: int = 6000, max_reports: int = 4) -> str:
    chunks = []
    used = 0
    for report in get_reports(patient_id, limit=max_reports):
        try:
            extracted = json.loads(report["extracted_json"]) if report.get("extracted_json") else {}
        except (TypeError, ValueError):
            extracted = {}
        if extracted.get("status") != "ok" or not extracted.get("text"):
            continue
        block = (
            f"[{report['kind']} report — {report['filename']} — "
            f"uploaded {report['uploaded_at']}]\n{extracted['text']}"
        )
        if used + len(block) > max_chars:
            block = block[:max_chars - used]
        chunks.append(block)
        used += len(block)
        if used >= max_chars:
            break
    return "\n\n---\n\n".join(chunks)


def verify_token(patient_id: str, token: str) -> bool:
    return patients.find_one({"_id": patient_id, "token": token}, {"_id": 1}) is not None


def save_cgm_connection(patient_id: str, device_type: str, **fields) -> None:
    allowed = {
        "access_token", "refresh_token", "token_expires_at",
        "libre_patient_id", "libre_api_base_url", "libre_account_id_hash",
        "last_graph_sync_at",
    }
    updates = {key: value for key, value in fields.items() if key in allowed}
    cgm_connections.update_one(
        {"patient_id": patient_id, "device_type": device_type},
        {"$set": {**updates, "connected_at": _utcnow()},
         "$setOnInsert": {"patient_id": patient_id, "device_type": device_type}},
        upsert=True,
    )


def get_cgm_connection(patient_id: str, device_type: str) -> dict | None:
    connection = cgm_connections.find_one(
        {"patient_id": patient_id, "device_type": device_type}
    )
    if not connection:
        return None
    return {
        "device_type": connection["device_type"],
        "access_token": connection.get("access_token"),
        "refresh_token": connection.get("refresh_token"),
        "token_expires_at": connection.get("token_expires_at"),
        "libre_patient_id": connection.get("libre_patient_id"),
        "libre_api_base_url": connection.get("libre_api_base_url"),
        "libre_account_id_hash": connection.get("libre_account_id_hash"),
        "last_graph_sync_at": _iso_utc(connection.get("last_graph_sync_at")),
        "connected_at": _iso_utc(connection.get("connected_at")),
    }


def mark_cgm_graph_sync(patient_id: str, device_type: str) -> None:
    cgm_connections.update_one(
        {"patient_id": patient_id, "device_type": device_type},
        {"$set": {"last_graph_sync_at": _utcnow()}},
    )


def mark_shield_reading_evaluated(patient_id: str, timestamp: str | datetime) -> bool:
    reading_at = normalize_glucose_timestamp(timestamp)
    result = cgm_connections.update_one(
        {
            "patient_id": patient_id,
            "device_type": "libre",
            "$or": [
                {"last_shield_evaluated_at": {"$exists": False}},
                {"last_shield_evaluated_at": {"$lt": reading_at}},
            ],
        },
        {"$set": {"last_shield_evaluated_at": reading_at}},
    )
    return result.modified_count == 1


def save_shield_evaluation(patient_id: str, mgdl: float, reading_at: str,
                           status: str, steps: list[dict]) -> None:
    cgm_connections.update_one(
        {"patient_id": patient_id, "device_type": "libre"},
        {"$set": {
            "last_shield_evaluation": {
                "mgdl": mgdl,
                "reading_at": normalize_glucose_timestamp(reading_at),
                "evaluated_at": _utcnow(),
                "status": status,
                "steps": steps,
            },
        }},
    )


def get_last_shield_evaluation(patient_id: str) -> dict | None:
    connection = cgm_connections.find_one(
        {"patient_id": patient_id, "device_type": "libre"},
        {"last_shield_evaluation": 1},
    )
    evaluation = connection.get("last_shield_evaluation") if connection else None
    if not evaluation:
        return None
    return {
        "mgdl": evaluation["mgdl"],
        "reading_at": _iso_utc(evaluation.get("reading_at")),
        "evaluated_at": _iso_utc(evaluation.get("evaluated_at")),
        "status": evaluation["status"],
        "steps": evaluation.get("steps", []),
    }


def get_shield_timeline_reset_at(patient_id: str) -> str | None:
    profile = profiles.find_one({"patient_id": patient_id}, {"shield_timeline_reset_at": 1})
    return _iso_utc(profile.get("shield_timeline_reset_at")) if profile else None


def reset_shield_timeline(patient_id: str) -> str:
    reset_at = _utcnow()
    profiles.update_one(
        {"patient_id": patient_id}, {"$max": {"shield_timeline_reset_at": reset_at}}, upsert=True,
    )
    cgm_connections.update_one(
        {
            "patient_id": patient_id,
            "device_type": "libre",
            "last_shield_evaluation.evaluated_at": {"$lte": reset_at},
        },
        {"$unset": {"last_shield_evaluation": ""}},
    )
    return reset_at.isoformat()


def clear_cgm_connection(patient_id: str, device_type: str) -> None:
    cgm_connections.delete_one({"patient_id": patient_id, "device_type": device_type})


def add_log_entry(patient_id: str, kind: str, label: str | None, carbs_g: float | None,
                  insulin_u: float | None, glucose_mgdl: float | None, note: str | None) -> dict:
    entry = {
        "_id": _next_id("log_entries"),
        "patient_id": patient_id,
        "kind": kind,
        "label": label,
        "carbs_g": carbs_g,
        "insulin_u": insulin_u,
        "glucose_mgdl": glucose_mgdl,
        "note": note,
        "logged_at": _utcnow(),
    }
    log_entries.insert_one(entry)
    return _log_to_dict(entry)


def get_log_entries(patient_id: str, limit: int = 20) -> list[dict]:
    rows = _documents(
        log_entries, {"patient_id": patient_id}, limit, [("logged_at", DESCENDING)]
    )
    return [{
        "id": row["id"], "kind": row["kind"], "label": row.get("label"),
        "carbs_g": row.get("carbs_g"), "insulin_u": row.get("insulin_u"),
        "glucose_mgdl": row.get("glucose_mgdl"), "note": row.get("note"),
        "logged_at": _iso_utc(row.get("logged_at")),
    } for row in rows]


def get_latest_log(patient_id: str) -> dict | None:
    entries = get_log_entries(patient_id, limit=1)
    return entries[0] if entries else None


def _log_to_dict(entry: dict) -> dict:
    return {
        "id": entry["_id"],
        "kind": entry["kind"],
        "label": entry.get("label"),
        "carbs_g": entry.get("carbs_g"),
        "insulin_u": entry.get("insulin_u"),
        "glucose_mgdl": entry.get("glucose_mgdl"),
        "note": entry.get("note"),
        "logged_at": _iso_utc(entry.get("logged_at")),
    }


def save_glucose_readings(patient_id: str, device_type: str, points: list[dict]) -> int:
    from pymongo import UpdateOne

    operations = []
    seen_timestamps = set()
    invalid_count = 0
    duplicate_count = 0
    for point in points:
        if not isinstance(point, dict):
            invalid_count += 1
            continue
        try:
            timestamp = next(
                (point[key] for key in ("timestamp", "Timestamp", "reading_at")
                 if point.get(key) is not None),
                None,
            )
            raw_mgdl = next(
                (point[key] for key in ("mgdl", "mg_dl", "ValueInMgPerDl", "Value", "value")
                 if point.get(key) is not None),
                None,
            )
            if timestamp is None or raw_mgdl is None:
                raise ValueError("Glucose point is missing a timestamp or value")
            reading_at = normalize_glucose_timestamp(timestamp)
            mgdl = float(raw_mgdl)
            if not math.isfinite(mgdl) or mgdl <= 0:
                raise ValueError("Glucose value must be finite and positive")
            if reading_at in seen_timestamps:
                duplicate_count += 1
                continue
            seen_timestamps.add(reading_at)
        except (OverflowError, TypeError, ValueError):
            invalid_count += 1
            continue
        operations.append(UpdateOne(
            {"patient_id": patient_id, "reading_at": reading_at},
            {
                "$set": {
                    "device_type": device_type,
                    "mgdl": float(mgdl),
                    "trend": point.get("trend"),
                },
                "$setOnInsert": {
                    "patient_id": patient_id,
                    "reading_at": reading_at,
                },
            },
            upsert=True,
        ))
    if invalid_count or duplicate_count:
        logger.warning(
            "Glucose normalization: fetched=%d accepted=%d invalid=%d duplicate_timestamps=%d",
            len(points), len(operations), invalid_count, duplicate_count,
        )
    if not operations:
        logger.info(
            "Glucose persistence: fetched=%d normalized=0 upserted=0",
            len(points),
        )
        return 0
    try:
        result = glucose_readings.bulk_write(operations, ordered=False)
    except Exception:
        logger.exception(
            "MongoDB glucose_readings bulk upsert failed for %d normalized point(s)",
            len(operations),
        )
        raise
    persisted_count = result.upserted_count + result.matched_count
    logger.info(
        "Glucose persistence: fetched=%d normalized=%d upserted=%d",
        len(points), len(operations), persisted_count,
    )
    return persisted_count


def get_glucose_readings(patient_id: str, since_days: int) -> list[dict]:
    return get_glucose_readings_since(
        patient_id, _utcnow() - timedelta(days=since_days)
    )


def get_glucose_readings_since(patient_id: str, since: datetime) -> list[dict]:
    if since.tzinfo is None:
        since = since.replace(tzinfo=timezone.utc)
    else:
        since = since.astimezone(timezone.utc)
    rows = glucose_readings.find(
        {"patient_id": patient_id, "reading_at": {"$gte": since}},
        {"mgdl": 1, "trend": 1, "reading_at": 1},
    ).sort("reading_at", ASCENDING)
    return [
        {"mgdl": row["mgdl"], "trend": row.get("trend"),
         "timestamp": _iso_utc(row["reading_at"])}
        for row in rows
    ]


def get_last_n_readings(patient_id: str, n: int = 2,
                        before: str | None = None) -> list[dict]:
    query = {"patient_id": patient_id}
    if before is not None:
        query["reading_at"] = {"$lt": normalize_glucose_timestamp(before)}
    rows = glucose_readings.find(
        query, {"mgdl": 1, "trend": 1, "reading_at": 1}
    ).sort("reading_at", DESCENDING).limit(n)
    return [
        {"mgdl": row["mgdl"], "trend": row.get("trend"),
         "timestamp": _iso_utc(row["reading_at"])}
        for row in rows
    ]


def get_glucose_data_span_days(patient_id: str) -> float:
    oldest = glucose_readings.find_one(
        {"patient_id": patient_id}, {"reading_at": 1}, sort=[("reading_at", ASCENDING)]
    )
    newest = glucose_readings.find_one(
        {"patient_id": patient_id}, {"reading_at": 1}, sort=[("reading_at", DESCENDING)]
    )
    if not oldest or not newest:
        return 0.0
    return round((newest["reading_at"] - oldest["reading_at"]).total_seconds() / 86400, 1)


def get_all_active_cgm_connections() -> list[dict]:
    rows = cgm_connections.find(
        {
            "device_type": "libre",
            "access_token": {"$exists": True, "$nin": [None, ""]},
        },
        {"patient_id": 1, "device_type": 1},
    )
    return [{"patient_id": row["patient_id"], "device_type": row["device_type"]} for row in rows]


def add_background_alert(patient_id: str, device_type: str, mgdl: float, severity: str) -> int:
    alert_id = _next_id("background_alerts")
    background_alerts.insert_one({
        "_id": alert_id,
        "patient_id": patient_id,
        "device_type": device_type,
        "mgdl": mgdl,
        "severity": severity,
        "detected_at": _utcnow(),
        "acknowledged": False,
    })
    return alert_id


def get_recent_background_alerts(patient_id: str, limit: int = 10) -> list[dict]:
    rows = _documents(
        background_alerts, {"patient_id": patient_id}, limit, [("detected_at", DESCENDING)]
    )
    return [{
        "id": row["id"], "mgdl": row["mgdl"], "severity": row["severity"],
        "detected_at": _iso_utc(row.get("detected_at")),
        "acknowledged": row.get("acknowledged", False),
    } for row in rows]


def create_chat_session(patient_id: str, title: str = "New chat") -> dict:
    now = _utcnow()
    session = {
        "_id": str(uuid.uuid4()),
        "patient_id": patient_id,
        "title": title,
        "created_at": now,
        "updated_at": now,
    }
    chat_sessions.insert_one(session)
    return {
        "id": session["_id"], "title": session["title"],
        "created_at": _iso_utc(now), "updated_at": _iso_utc(now),
    }


def list_chat_sessions(patient_id: str, limit: int = 50) -> list[dict]:
    rows = _documents(
        chat_sessions, {"patient_id": patient_id}, limit, [("updated_at", DESCENDING)]
    )
    return [{
        "id": row["id"], "title": row["title"],
        "created_at": _iso_utc(row.get("created_at")),
        "updated_at": _iso_utc(row.get("updated_at")),
    } for row in rows]


def get_chat_session(session_id: str, patient_id: str) -> dict | None:
    session = chat_sessions.find_one({"_id": session_id, "patient_id": patient_id})
    if not session:
        return None
    return {"id": session["_id"], "title": session["title"]}


def rename_chat_session(session_id: str, patient_id: str, title: str) -> bool:
    result = chat_sessions.update_one(
        {"_id": session_id, "patient_id": patient_id},
        {"$set": {"title": title[:80], "updated_at": _utcnow()}},
    )
    return result.matched_count > 0


def delete_chat_session(session_id: str, patient_id: str) -> bool:
    result = chat_sessions.delete_one({"_id": session_id, "patient_id": patient_id})
    if not result.deleted_count:
        return False
    chat_messages.delete_many({"session_id": session_id})
    return True


def add_chat_message(session_id: str, role: str, content: str, source: str | None = None) -> dict:
    now = _utcnow()
    message = {
        "_id": _next_id("chat_messages"),
        "session_id": session_id,
        "role": role,
        "content": content,
        "source": source,
        "created_at": now,
    }
    chat_messages.insert_one(message)
    chat_sessions.update_one({"_id": session_id}, {"$set": {"updated_at": now}})
    return {
        "id": message["_id"], "role": role, "content": content,
        "source": source, "created_at": _iso_utc(now),
    }


def get_chat_messages(session_id: str, limit: int = 200) -> list[dict]:
    rows = _documents(
        chat_messages, {"session_id": session_id}, limit, [("created_at", ASCENDING)]
    )
    return [{
        "id": row["id"], "role": row["role"], "content": row["content"],
        "source": row.get("source"), "created_at": _iso_utc(row.get("created_at")),
    } for row in rows]


def add_system_alert(category: str, severity: str, message: str,
                     patient_id: str | None = None) -> int:
    alert_id = _next_id("system_alerts")
    system_alerts.insert_one({
        "_id": alert_id, "patient_id": patient_id, "category": category,
        "severity": severity, "message": message, "detected_at": _utcnow(),
        "resolved": False,
    })
    return alert_id


def get_recent_system_alerts(patient_id: str | None = None, limit: int = 20) -> list[dict]:
    query = {"patient_id": {"$in": [patient_id, None]}} if patient_id else {"patient_id": None}
    rows = _documents(system_alerts, query, limit, [("detected_at", DESCENDING)])
    return [{
        "id": row["id"], "category": row["category"], "severity": row["severity"],
        "message": row["message"], "detected_at": _iso_utc(row.get("detected_at")),
        "resolved": row.get("resolved", False),
    } for row in rows]


def has_recent_system_alert(patient_id: str, category: str, within_minutes: int = 60) -> bool:
    cutoff = _utcnow() - timedelta(minutes=within_minutes)
    return system_alerts.find_one({
        "patient_id": patient_id,
        "category": category,
        "detected_at": {"$gte": cutoff},
    }, {"_id": 1}) is not None


def add_emergency_contact(patient_id: str, name: str, phone: str) -> dict:
    count = emergency_contacts.count_documents({"patient_id": patient_id})
    if count >= 5:
        raise ValueError("Maximum of 5 emergency contacts allowed")
    contact_id = _next_id("emergency_contacts")
    emergency_contacts.insert_one({
        "_id": contact_id, "patient_id": patient_id, "name": name,
        "phone": phone, "created_at": _utcnow(),
    })
    return {"id": contact_id, "name": name, "phone": phone}


def get_emergency_contacts(patient_id: str) -> list[dict]:
    rows = emergency_contacts.find({"patient_id": patient_id}).sort(
        [("created_at", ASCENDING), ("_id", ASCENDING)]
    )
    return [{"id": row["_id"], "name": row["name"], "phone": row["phone"]} for row in rows]


def delete_emergency_contact(patient_id: str, contact_id: int) -> bool:
    result = emergency_contacts.delete_one({"_id": contact_id, "patient_id": patient_id})
    return result.deleted_count > 0


def save_patient_location(patient_id: str, latitude: float, longitude: float,
                          address: str | None = None,
                          manual_address: str | None = None) -> dict:
    existing = patient_locations.find_one({"_id": patient_id})
    values = {"latitude": latitude, "longitude": longitude, "updated_at": _utcnow()}
    if address:
        values["address"] = address
    if manual_address is not None or not existing:
        values["manual_address"] = manual_address
    patient_locations.update_one(
        {"_id": patient_id},
        {"$set": values, "$setOnInsert": {"patient_id": patient_id}},
        upsert=True,
    )
    return get_patient_location(patient_id) or {}


def get_patient_location(patient_id: str) -> dict | None:
    location = patient_locations.find_one({"_id": patient_id})
    if not location:
        return None
    return {
        "latitude": location["latitude"], "longitude": location["longitude"],
        "address": location.get("address"), "manual_address": location.get("manual_address"),
        "updated_at": _iso_utc(location.get("updated_at")),
    }


def add_emergency_event(patient_id: str, mgdl: float, live: bool, steps: list[dict],
                        triggered_by: str, status: str = "completed",
                        reading_at: str | None = None) -> dict:
    now = _utcnow()
    event_id = _next_id("emergency_events")
    emergency_events.insert_one({
        "_id": event_id, "patient_id": patient_id, "mgdl": mgdl, "live": live,
        "steps_json": json.dumps(steps), "triggered_at": now,
        "reading_at": normalize_glucose_timestamp(reading_at) if reading_at else None,
        "updated_at": now,
        "triggered_by": triggered_by, "status": status,
    })
    return {"id": event_id, "triggered_at": _iso_utc(now)}


def _event_to_dict(event: dict) -> dict:
    return {
        "id": event["_id"], "mgdl": event["mgdl"], "live": event["live"],
        "steps": json.loads(event["steps_json"]), "triggered_at": _iso_utc(event["triggered_at"]),
        "reading_at": _iso_utc(event.get("reading_at")),
        "updated_at": _iso_utc(event.get("updated_at")),
        "triggered_by": event["triggered_by"], "status": event["status"],
    }


def get_emergency_events(patient_id: str, limit: int = 10) -> list[dict]:
    rows = emergency_events.find({"patient_id": patient_id}).sort(
        "triggered_at", DESCENDING
    ).limit(limit)
    return [_event_to_dict(row) for row in rows]


def update_emergency_event(event_id: int, status: str, steps: list[dict]) -> bool:
    result = emergency_events.update_one(
        {"_id": event_id, "status": "processing"},
        {"$set": {"status": status, "steps_json": json.dumps(steps), "updated_at": _utcnow()}},
    )
    return result.matched_count == 1


def save_emergency_voice_alert(event_id: int, call_id: str, message: str) -> None:
    result = emergency_events.update_one(
        {"_id": event_id},
        {"$set": {
            "vobiz_call_id": call_id,
            "vobiz_message": message,
            "updated_at": _utcnow(),
        }},
    )
    if result.matched_count != 1:
        raise RuntimeError(f"Emergency event {event_id} was not found for Vobiz call.")


def get_emergency_voice_alert(call_id: str) -> str | None:
    event = emergency_events.find_one(
        {"vobiz_call_id": call_id},
        {"vobiz_message": 1},
    )
    return event.get("vobiz_message") if event else None


def resolve_emergency_event_by_patient(patient_id: str, event_id: int) -> bool:
    now = _utcnow()
    result = emergency_events.update_one(
        {"_id": event_id, "patient_id": patient_id, "status": "processing"},
        {"$set": {"status": "stopped", "updated_at": now, "resolved_at": now}},
    )
    return result.modified_count == 1


def resolve_active_emergency_events(patient_id: str, status: str) -> int:
    now = _utcnow()
    result = emergency_events.update_many(
        {"patient_id": patient_id, "status": "processing"},
        {"$set": {"status": status, "updated_at": now, "resolved_at": now}},
    )
    return result.modified_count


def can_trigger_new_emergency(patient_id: str, cooldown_minutes: int = 30) -> bool:
    cutoff = _utcnow() - timedelta(minutes=cooldown_minutes)
    return emergency_events.find_one(
        {"patient_id": patient_id, "live": True, "triggered_at": {"$gte": cutoff},
         "triggered_by": {"$ne": "manual_test"}},
        {"_id": 1},
    ) is None
