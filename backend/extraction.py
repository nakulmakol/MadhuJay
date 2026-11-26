"""
Document text extraction for uploaded lab reports / prescriptions.

PDF path is REAL right now: pypdf pulls the actual embedded text out of any
digital PDF (the kind exported from a lab portal or typed by a clinic system)
with no extra setup — it's in requirements.txt already.

Image path (photo of a printed report, or a scanned PDF with no embedded
text layer) needs OCR, which needs a system binary (Tesseract), not just a
Python package — that's not something pip can install for you, so it's
wired as optional. Without it, images are still stored and usable as a
file, they just don't get their text pulled out automatically; the person
can review it themselves. See README_REPORTS.md for the 5-minute setup to
turn this on.

Either way, this module NEVER guesses. If it can't get real text, it says
so explicitly (`status: "unavailable"`) rather than fabricating content —
the same principle as the confidence-threshold rule the chat assistant
follows.
"""
from pathlib import Path


def extract_text(file_path: Path, original_filename: str) -> dict:
    """Returns {"status": "ok"|"unavailable", "text": str, "method": str}."""
    ext = Path(original_filename).suffix.lower()

    if ext == ".pdf":
        return _extract_pdf(file_path)
    if ext in (".png", ".jpg", ".jpeg", ".webp"):
        return _extract_image(file_path)
    return {"status": "unavailable", "text": "", "method": "unsupported file type"}


def _extract_pdf(file_path: Path) -> dict:
    try:
        from pypdf import PdfReader
    except ImportError:
        return {"status": "unavailable", "text": "",
                "method": "pypdf not installed — run: pip install pypdf"}

    try:
        reader = PdfReader(str(file_path))
        pages = [p.extract_text() or "" for p in reader.pages]
        text = "\n".join(pages).strip()
        if not text:
            # this happens for scanned PDFs with no real text layer — an
            # image of a document saved as PDF, not a "digital" PDF
            return {"status": "unavailable", "text": "",
                    "method": "PDF has no embedded text (likely a scan) — OCR needed, see README_REPORTS.md"}
        return {"status": "ok", "text": text[:12000], "method": "pypdf (embedded text)"}
    except Exception as e:  # noqa: BLE001 — never crash the upload over a bad PDF
        return {"status": "unavailable", "text": "", "method": f"pypdf error: {e}"}


def _extract_image(file_path: Path) -> dict:
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return {"status": "unavailable", "text": "",
                "method": "OCR not configured — pytesseract/Pillow/Tesseract not installed, see README_REPORTS.md"}

    try:
        text = pytesseract.image_to_string(Image.open(file_path)).strip()
        if not text:
            return {"status": "unavailable", "text": "", "method": "OCR ran but found no readable text"}
        return {"status": "ok", "text": text[:12000], "method": "pytesseract OCR"}
    except Exception as e:  # noqa: BLE001
        return {"status": "unavailable", "text": "", "method": f"OCR error: {e}"}