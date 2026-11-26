"""
Patient profile + report upload endpoints (the post-login onboarding page).

Profile fields, report metadata, and uploaded report files are saved to
MongoDB Atlas. Real extraction (OCR / vision LLM) is stubbed with a clear TODO —
swap in the vision-LLM call from
chatbot-style code and store the JSON in extracted_json.
"""
import io
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from typing import Literal

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Header, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import db
import trends as trends_module
from chatbot import generate_cgm_report_summary
from extraction import extract_text
from profile_autofill import extract_profile_fields

router = APIRouter(prefix="/api/profile", tags=["profile"])


class ProfileUpdate(BaseModel):
    full_name: str | None = None
    age: int | None = None
    sex: str | None = None
    height_cm: float | None = None
    weight_kg: float | None = None
    diabetes_type: str | None = None      # T1 / T2 / prediabetic
    hba1c: float | None = None
    isf: float | None = None
    cir: float | None = None
    cgm_device: Literal["libre"] | None = None
    diagnosis_year: int | None = None
    notes: str | None = None
    diet_type: str | None = None          # vegetarian / non_vegetarian / eggetarian / vegan
    allergies: str | None = None
    cuisine_pref: str | None = None
    meals_per_day: int | None = None


def _auth(patient_id: str, authorization: str | None):
    token = (authorization or "").replace("Bearer ", "")
    if not db.verify_token(patient_id, token):
        raise HTTPException(401, "Invalid or missing session token")


@router.get("/{patient_id}")
def get_profile(patient_id: str, authorization: str | None = Header(default=None)):
    _auth(patient_id, authorization)
    prof = db.get_profile(patient_id)
    if prof is None:
        raise HTTPException(404, "No profile")
    return prof


@router.put("/{patient_id}")
def update_profile(patient_id: str, body: ProfileUpdate,
                   authorization: str | None = Header(default=None)):
    _auth(patient_id, authorization)
    return db.update_profile(patient_id, body.model_dump(exclude_none=True))


@router.post("/{patient_id}/report")
async def upload_report(patient_id: str, kind: str = Form(...),
                        file: UploadFile = File(...),
                        authorization: str | None = Header(default=None)):
    _auth(patient_id, authorization)
    if kind not in ("lab", "prescription"):
        raise HTTPException(400, "kind must be 'lab' or 'prescription'")

    ext = Path(file.filename or "upload").suffix
    contents = await file.read()

    # Real extraction: pypdf for digital PDFs works out of the box; images
    # need OCR set up locally (see extraction.py / README_REPORTS.md). Extract
    # from a temporary local copy, then persist the document itself in GridFS.
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as temp_file:
        temp_file.write(contents)
        temp_path = Path(temp_file.name)
    try:
        result = extract_text(temp_path, file.filename or "upload")
    finally:
        temp_path.unlink(missing_ok=True)
    extracted = json.dumps(result)

    report_id = db.add_report(
        patient_id, file.filename or "upload", kind, extracted, contents
    )

    # ---- Automatic profile update -----------------------------------
    # APPLY POLICY (see profile_autofill.py for what can even be found):
    #   hba1c, weight_kg  -> always refreshed to the new value. These are
    #                        "latest reading" fields by nature (the UI even
    #                        labels HbA1c "last reading") — a new report
    #                        SHOULD move them forward.
    #   height_cm         -> only filled if currently empty. Adult height
    #                        doesn't meaningfully change; overwriting a
    #                        value someone already entered off an OCR guess
    #                        isn't worth the risk.
    #   diabetes_type     -> only filled if currently empty, and only from
    #                        an explicit diagnosis phrase — never inferred
    #                        from a drug name (insulin is used for both
    #                        Type 1 and Type 2).
    # Every applied change is returned in the response so the frontend can
    # show exactly what changed — nothing here is silent.
    profile_updates = {}
    if result["status"] == "ok":
        candidate = extract_profile_fields(result["text"])
        current = db.get_profile(patient_id) or {}
        to_apply = {}
        if "hba1c" in candidate:
            to_apply["hba1c"] = candidate["hba1c"]
        if "weight_kg" in candidate:
            to_apply["weight_kg"] = candidate["weight_kg"]
        if "height_cm" in candidate and not current.get("height_cm"):
            to_apply["height_cm"] = candidate["height_cm"]
        if "diabetes_type" in candidate and not current.get("diabetes_type"):
            to_apply["diabetes_type"] = candidate["diabetes_type"]
        if to_apply:
            db.update_profile(patient_id, to_apply)
            profile_updates = to_apply

    return {"report_id": report_id, "stored": True, "kind": kind, "filename": file.filename,
            "extraction_status": result["status"], "extraction_method": result["method"],
            "text_preview": result["text"][:400] if result["status"] == "ok" else None,
            "profile_updates": profile_updates}


@router.get("/{patient_id}/reports")
def list_reports(patient_id: str, authorization: str | None = Header(default=None)):
    """List of uploaded documents with their extraction status — powers the
    'Your uploaded documents' list on the Reports & Meds page."""
    _auth(patient_id, authorization)
    reports = db.get_reports(patient_id)
    out = []
    for r in reports:
        extracted = json.loads(r["extracted_json"]) if r["extracted_json"] else {}
        out.append({
            "id": r["id"], "filename": r["filename"], "kind": r["kind"],
            "uploaded_at": r["uploaded_at"],
            "extraction_status": extracted.get("status", "unavailable"),
            "extraction_method": extracted.get("method", ""),
        })
    return {"reports": out}


@router.post("/{patient_id}/reports/pdf")
def download_cgm_report(
    patient_id: str,
    days: int = Query(default=30, ge=1, le=90),
    authorization: str | None = Header(default=None),
):
    """Generate an authenticated CGM summary and return it as a PDF download."""
    _auth(patient_id, authorization)
    readings = db.get_glucose_readings(patient_id, since_days=days)
    metrics = trends_module.compute_trend_metrics(readings)
    if readings:
        first = datetime.fromisoformat(readings[0]["timestamp"].replace("Z", "+00:00"))
        last = datetime.fromisoformat(readings[-1]["timestamp"].replace("Z", "+00:00"))
        data_span = round(max(0.0, (last - first).total_seconds() / 86400), 1)
    else:
        data_span = 0.0
    summary = generate_cgm_report_summary(days, metrics, data_span)

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from xml.sax.saxutils import escape

    def pdf_text(value: object) -> str:
        return escape(str(value).encode("ascii", "replace").decode("ascii"))

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="MadhuJay FreeStyle Libre CGM Report",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportSummary",
        parent=styles["BodyText"],
        alignment=TA_LEFT,
        leading=16,
        spaceAfter=12,
    ))
    story = [
        Paragraph("FreeStyle Libre Glucose Report", styles["Title"]),
        Paragraph(
            f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} "
            f"| Selected period: {days} day(s)",
            styles["BodyText"],
        ),
        Spacer(1, 16),
        Paragraph("Summary", styles["Heading2"]),
        Paragraph(pdf_text(summary), styles["ReportSummary"]),
        Paragraph("CGM metrics", styles["Heading2"]),
    ]
    metric_rows = [
        ["Metric", "Result"],
        ["Real readings", str(metrics["n_readings"])],
        ["Mean glucose", f"{metrics['mean_mgdl']} mg/dL" if metrics["mean_mgdl"] is not None else "Not available"],
        ["Time in range (70-180 mg/dL)", f"{metrics['tir_pct']}%" if metrics["tir_pct"] is not None else "Not available"],
        ["Time above range", f"{metrics['tar_pct']}%" if metrics["tar_pct"] is not None else "Not available"],
        ["Time below range", f"{metrics['tbr_pct']}%" if metrics["tbr_pct"] is not None else "Not available"],
        ["Estimated GMI", f"{metrics['gmi_pct']}%" if metrics["gmi_pct"] is not None else "Not available"],
        ["Glucose variability (CV)", f"{metrics['cv_pct']}%" if metrics["cv_pct"] is not None else "Not available"],
        ["Data span on file", f"{data_span} day(s)"],
    ]
    metrics_table = Table(metric_rows, colWidths=[3.2 * inch, 3.2 * inch])
    metrics_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14383B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B7C7C8")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F3F7F7")),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.extend([
        metrics_table,
        Spacer(1, 18),
        Paragraph(
            "For discussion with your treating clinician. This report is decision support, "
            "not a diagnosis or treatment recommendation.",
            styles["BodyText"],
        ),
    ])
    document.build(story)
    buffer.seek(0)
    filename = f"madhujay-libre-report-{datetime.now(timezone.utc):%Y%m%d}.pdf"
    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/{patient_id}/reports/{report_id}/file")
def open_report(patient_id: str, report_id: int,
                authorization: str | None = Header(default=None)):
    _auth(patient_id, authorization)
    report = db.get_report(patient_id, report_id)
    if not report:
        raise HTTPException(404, "Report not found")
    report_file = db.get_report_file(patient_id, report_id)
    if not report_file:
        raise HTTPException(404, "Report file not found")

    preview_types = {
        ".pdf": "application/pdf",
        ".gif": "image/gif",
        ".jpeg": "image/jpeg",
        ".jpg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    extension = Path(report["filename"]).suffix.lower()
    media_type = preview_types.get(extension, "application/octet-stream")
    disposition = "inline" if extension in preview_types else "attachment"

    def stream_file():
        try:
            while chunk := report_file.read(64 * 1024):
                yield chunk
        finally:
            report_file.close()

    return StreamingResponse(
        stream_file(),
        media_type=media_type,
        headers={
            "Content-Disposition": f"{disposition}; filename*=UTF-8''{quote(report['filename'], safe='')}",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/{patient_id}/context")
def get_context(patient_id: str, authorization: str | None = Header(default=None)):
    """
    The RAG hand-off point: concatenated text from the patient's own
    uploaded reports/prescriptions, most recent first, capped so it stays a
    reasonable size to splice into an LLM prompt. Used by both /api/chat
    and the diet-plan generator so answers/plans are grounded in what this
    specific patient actually uploaded — not the general population.
    """
    _auth(patient_id, authorization)
    return {"context": db.get_report_context(patient_id)}


class LogEntryIn(BaseModel):
    kind: str = "meal"                 # meal / insulin / meal+insulin
    label: str | None = None           # e.g. "Lunch", "Correction"
    carbs_g: float | None = None
    insulin_u: float | None = None
    glucose_mgdl: float | None = None
    note: str | None = None


@router.post("/{patient_id}/log")
def add_log(patient_id: str, body: LogEntryIn,
            authorization: str | None = Header(default=None)):
    _auth(patient_id, authorization)
    return db.add_log_entry(
        patient_id, kind=body.kind, label=body.label, carbs_g=body.carbs_g,
        insulin_u=body.insulin_u, glucose_mgdl=body.glucose_mgdl, note=body.note,
    )


@router.get("/{patient_id}/log")
def list_log(patient_id: str, limit: int = 20,
             authorization: str | None = Header(default=None)):
    _auth(patient_id, authorization)
    return {"entries": db.get_log_entries(patient_id, limit=limit),
            "latest": db.get_latest_log(patient_id)}