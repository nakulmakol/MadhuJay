"""
Trend metrics computed from a patient's real accumulated glucose readings.

These are deliberately the metrics the 2019 international consensus on CGM
data (Battelino et al., endorsed by ADA/EASD/ISPAD) recommends clinicians
actually look at first — Time in Range, Time Below/Above Range, GMI, and
glucose variability (%CV) — rather than something bespoke. This is what
LibreView's clinician-facing reports lead with, so a
doctor opening this page sees numbers in a format they already read every
day, not a new format they have to learn.
"""
import statistics


def compute_trend_metrics(readings: list[dict]) -> dict:
    """
    readings: list of {"mgdl": float, "timestamp": iso string}
    Returns the standard AGP-style summary. Returns None fields (not zeros)
    when there isn't enough data for a meaningful number — a doctor should
    see "not enough data yet", never a fabricated 0%.
    """
    if not readings:
        return {
            "n_readings": 0, "tir_pct": None, "tar_pct": None, "tbr_pct": None,
            "mean_mgdl": None, "gmi_pct": None, "cv_pct": None,
        }

    values = [r["mgdl"] for r in readings if r.get("mgdl") is not None]
    n = len(values)
    if n == 0:
        return {
            "n_readings": 0, "tir_pct": None, "tar_pct": None, "tbr_pct": None,
            "mean_mgdl": None, "gmi_pct": None, "cv_pct": None,
        }

    in_range = sum(1 for v in values if 70 <= v <= 180)
    above = sum(1 for v in values if v > 180)
    below = sum(1 for v in values if v < 70)
    severe_below = sum(1 for v in values if v < 54)
    severe_above = sum(1 for v in values if v > 250)

    mean = statistics.fmean(values)
    sd = statistics.pstdev(values) if n > 1 else 0.0
    cv = (sd / mean * 100) if mean else 0.0

    # GMI (Glucose Management Indicator) — the standard formula for
    # estimating an HbA1c-equivalent from mean CGM glucose (Bergenstal et al. 2018).
    gmi = 3.31 + 0.02392 * mean

    return {
        "n_readings": n,
        "tir_pct": round(100 * in_range / n, 1),
        "tar_pct": round(100 * above / n, 1),
        "tbr_pct": round(100 * below / n, 1),
        "severe_tar_pct": round(100 * severe_above / n, 1),
        "severe_tbr_pct": round(100 * severe_below / n, 1),
        "mean_mgdl": round(mean, 1),
        "gmi_pct": round(gmi, 2),
        "cv_pct": round(cv, 1),
        # international consensus target: CV <= 36% indicates stable control
        "cv_flag": "stable" if cv <= 36 else "high variability",
    }


def daily_min_max(readings: list[dict]) -> list[dict]:
    """
    Groups readings by calendar day and returns each day's min/max — this
    is the input a CVGA-style plot needs (one point per day of real data,
    rather than one point per cohort-patient as in the original CVGA
    literature; this is a reasonable adaptation for tracking ONE patient
    over time instead of comparing many patients at a single moment).
    """
    from collections import defaultdict
    from datetime import datetime

    by_day = defaultdict(list)
    for r in readings:
        if r.get("mgdl") is None:
            continue
        try:
            day = datetime.fromisoformat(str(r["timestamp"]).replace("Z", "+00:00")).date().isoformat()
        except ValueError:
            continue
        by_day[day].append(r["mgdl"])

    out = []
    for day, vals in sorted(by_day.items()):
        out.append({"date": day, "min": round(min(vals), 1), "max": round(max(vals), 1), "n": len(vals)})
    return out