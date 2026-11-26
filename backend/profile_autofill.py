"""
Turns extracted document text into profile field updates — the "automatic"
half of report/prescription upload.

Deliberately conservative:
  - Every match requires the value to be explicitly labeled in the text
    (e.g. "HbA1c: 7.4%"), never inferred from context.
  - Every match is bounds-checked against a physiologically plausible range,
    so a garbled OCR read (e.g. misreading "74" as "7400") can't silently
    write a nonsense value into a patient's profile.
  - Diabetes type is only matched on an explicit diagnosis phrase
    ("Type 2 Diabetes Mellitus"), never inferred from a drug name — insulin
    is prescribed for both types, so seeing "insulin" is not evidence of
    which type the patient has.

This module only DECIDES what a document supports; profile.py separately
decides which of these are safe to apply automatically (see APPLY POLICY
in profile.py) versus which only fill in a currently-empty field.
"""
import re

_NUMERIC_PATTERNS = {
    "hba1c": (re.compile(r"hba1c[:\s]*([\d.]+)\s*%?", re.IGNORECASE), 3, 20),
    "weight_kg": (re.compile(r"weight[:\s]*([\d.]+)\s*kg", re.IGNORECASE), 20, 300),
    "height_cm": (re.compile(r"height[:\s]*([\d.]+)\s*cm", re.IGNORECASE), 100, 250),
}

_TYPE_PATTERNS = [
    (re.compile(r"type\s*1\s*diabetes", re.IGNORECASE), "T1"),
    (re.compile(r"type\s*2\s*diabetes", re.IGNORECASE), "T2"),
    (re.compile(r"pre[-\s]?diabet", re.IGNORECASE), "prediabetic"),
]


def extract_profile_fields(text: str) -> dict:
    """Returns only the fields that were explicitly found and pass a sanity
    bound — e.g. {"hba1c": 7.4, "weight_kg": 61.0}. Missing/implausible
    fields are simply absent from the dict, never filled with a guess."""
    if not text:
        return {}

    found = {}
    for field, (pattern, lo, hi) in _NUMERIC_PATTERNS.items():
        m = pattern.search(text)
        if not m:
            continue
        try:
            val = float(m.group(1))
        except ValueError:
            continue
        if lo <= val <= hi:
            found[field] = val

    for pattern, label in _TYPE_PATTERNS:
        if pattern.search(text):
            found["diabetes_type"] = label
            break

    return found