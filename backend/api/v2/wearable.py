"""Smartwatch data import: parse a vendor-neutral export, check quality, derive model inputs.

Input format (see backend/wearable/generate_smartwatch_csv.py and docs/wearable-data.md): one
measurement per record with ``timestamp, metric, value`` (required) and ``unit, context, source,
device_id, detail`` (optional). The same records can arrive as CSV text (a watch export) or as a
JSON list (a future live sensor bridge), so both paths share one parser.

Mapping to model inputs (definitions follow the NHANES variables the models were trained on):

=========================  ====================================================================
model input                derived from
=========================  ====================================================================
mean_pulse                 median of the device's daily ``resting_heart_rate`` (fallback: 10th
                           percentile of waking ``rest`` heart-rate samples per day, median)
physical_activity_level    exercise sessions >= 10 min per week: high = vigorous >= 3 or
                           moderate >= 5, low = none, moderate otherwise (NHANES PAD790/PAD810)
sedentary_minutes          mean daily waking sedentary minutes on valid days (NHANES PAD680)
bmi                        latest profile weight / height^2
mean_sbp / mean_dbp        mean of cuffless spot checks. Cuffless smartwatch BP is not accurate
                           enough for clinical use, so these are never applied by default.
=========================  ====================================================================

Steps, SpO2, HRV and sleep are summarised for display only; the models do not use them.
"""
from __future__ import annotations

import csv
import io
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime

from backend.api.v2.schemas import (
    DerivedInput,
    WearableDay,
    WearableQuality,
    WearableSummary,
)

REQUIRED_COLUMNS = ("timestamp", "metric", "value")
OPTIONAL_COLUMNS = ("unit", "context", "source", "device_id", "detail")
MAX_RECORDS = 100_000

# Plausibility limits per metric; values outside are rejected (sensor glitches, typos).
PLAUSIBLE: dict[str, tuple[float, float]] = {
    "heart_rate": (30, 220),
    "resting_heart_rate": (30, 130),
    "steps": (0, 5000),  # per sample interval (<= 15 min)
    "spo2": (70, 100),
    "hrv_rmssd": (3, 250),
    "blood_pressure_systolic": (70, 250),
    "blood_pressure_diastolic": (40, 150),
    "sedentary_minutes": (0, 1440),
    "sleep_duration": (0, 1200),
    "exercise_session": (1, 600),
    "body_weight": (25, 300),
    "height": (100, 230),
}
KNOWN_METRICS = frozenset(PLAUSIBLE)

MIN_VALID_WEAR_MINUTES = 10 * 60  # a "valid day" has >= 10 h of heart-rate samples (accelerometry convention)
MIN_VALID_DAYS = 4
MIN_SESSION_MINUTES = 10  # NHANES leisure activity counts bouts of >= 10 minutes
MIN_BP_READINGS = 3


class WearableParseError(ValueError):
    """The upload is not a usable export (wrong columns, nothing parseable, too large)."""


@dataclass(frozen=True)
class Record:
    ts: datetime
    metric: str
    value: float
    context: str
    source: str


def records_from_csv(text: str) -> tuple[list[dict], int]:
    """CSV text -> raw dict rows. Returns (rows, data_line_count)."""
    text = text.lstrip("﻿")
    if not text.strip():
        raise WearableParseError("The file is empty.")
    reader = csv.DictReader(io.StringIO(text))
    header = [h.strip().lower() for h in (reader.fieldnames or [])]
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise WearableParseError(
            f"Missing required column(s): {', '.join(missing)}. Expected at least: {', '.join(REQUIRED_COLUMNS)}."
        )
    reader.fieldnames = header
    rows = []
    for i, row in enumerate(reader):
        if i >= MAX_RECORDS:
            raise WearableParseError(f"Too many records (limit {MAX_RECORDS:,}).")
        rows.append(row)
    return rows, len(rows)


def _parse(rows: list[dict]) -> tuple[list[Record], Counter]:
    rejected: Counter = Counter()
    out: list[Record] = []
    for row in rows:
        metric = str(row.get("metric") or "").strip().lower()
        if metric not in KNOWN_METRICS:
            rejected["unknown metric"] += 1
            continue
        try:
            ts = datetime.fromisoformat(str(row.get("timestamp") or "").strip())
        except ValueError:
            rejected["unreadable timestamp"] += 1
            continue
        try:
            value = float(str(row.get("value")).strip())
        except (TypeError, ValueError):
            rejected["non-numeric value"] += 1
            continue
        lo, hi = PLAUSIBLE[metric]
        if not math.isfinite(value) or not (lo <= value <= hi):
            rejected["implausible value (sensor glitch)"] += 1
            continue
        out.append(Record(ts, metric, value, str(row.get("context") or "").strip().lower(),
                          str(row.get("source") or "").strip().lower()))
    return out, rejected


def _median_interval_minutes(times: list[datetime]) -> float:
    if len(times) < 2:
        return 5.0
    gaps = [(b - a).total_seconds() / 60 for a, b in zip(times, times[1:]) if b > a]
    return statistics.median(gaps) if gaps else 5.0


def _r(x: float | None, nd: int = 1) -> float | None:
    return None if x is None else round(x, nd)


def summarize(rows: list[dict], total_lines: int | None = None) -> WearableSummary:
    records, rejected = _parse(rows)
    if not records:
        raise WearableParseError("No usable measurements were found in the upload.")

    by_metric: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        by_metric[r.metric].append(r)
    for v in by_metric.values():
        v.sort(key=lambda r: r.ts)

    days = sorted({r.ts.date() for r in records if r.metric not in ("body_weight", "height")})
    hr = by_metric.get("heart_rate", [])
    interval = _median_interval_minutes([r.ts for r in hr])
    wear: dict[date, float] = Counter()
    for r in hr:
        wear[r.ts.date()] += interval
    valid_days = [d for d in days if wear.get(d, 0) >= MIN_VALID_WEAR_MINUTES]
    period_days = (days[-1] - days[0]).days + 1 if days else 0

    def daily(metric: str, agg=statistics.fmean) -> dict[date, float]:
        per: dict[date, list[float]] = defaultdict(list)
        for r in by_metric.get(metric, []):
            per[r.ts.date()].append(r.value)
        return {d: agg(v) for d, v in per.items()}

    rhr_daily = daily("resting_heart_rate", statistics.median)
    steps_daily = daily("steps", sum)
    sed_daily = daily("sedentary_minutes", statistics.fmean)
    sleep_daily = daily("sleep_duration", sum)
    sbp_daily = daily("blood_pressure_systolic")
    dbp_daily = daily("blood_pressure_diastolic")
    if not rhr_daily:  # fallback: low end of waking rest heart rate
        per: dict[date, list[float]] = defaultdict(list)
        for r in hr:
            if r.context == "rest":
                per[r.ts.date()].append(r.value)
        rhr_daily = {d: sorted(v)[max(0, int(0.1 * len(v)) - 1)] for d, v in per.items() if len(v) >= 12}

    derived: list[DerivedInput] = []
    warnings: list[str] = []
    if len(valid_days) < MIN_VALID_DAYS:
        warnings.append(
            f"Only {len(valid_days)} day(s) with at least 10 h of wear; at least {MIN_VALID_DAYS} are recommended "
            "for stable weekly estimates."
        )
    if period_days and period_days < 7:
        warnings.append(f"The export covers {period_days} day(s); weekly activity is extrapolated to 7 days.")

    # mean_pulse
    rhr_vals = [v for d, v in rhr_daily.items() if d in valid_days] or list(rhr_daily.values())
    if rhr_vals:
        derived.append(DerivedInput(
            name="mean_pulse", value=round(statistics.median(rhr_vals)), unit="bpm",
            method=f"Median daily resting heart rate over {len(rhr_vals)} day(s)",
            confidence="good", apply_by_default=True,
            note="Smartwatch resting heart rate agrees well with clinical measurement at rest; the model was "
                 "trained on a seated clinic pulse, which is usually a few bpm higher.",
        ))

    # physical_activity_level
    sessions = [r for r in by_metric.get("exercise_session", []) if r.value >= MIN_SESSION_MINUTES]
    weeks = max(period_days, 1) / 7
    vig = sum(1 for r in sessions if r.context == "vigorous") / weeks
    mod = sum(1 for r in sessions if r.context == "moderate") / weeks
    if days:
        if vig >= 3 or mod >= 5:
            level = "high"
        elif vig == 0 and mod == 0:
            level = "low"
        else:
            level = "moderate"
        derived.append(DerivedInput(
            name="physical_activity_level", value=level, unit=None,
            method=f"{vig:.1f} vigorous and {mod:.1f} moderate sessions per week (sessions of at least "
                   f"{MIN_SESSION_MINUTES} min)",
            confidence="good" if period_days >= 7 else "approximate", apply_by_default=True,
            note="Same rule as the training data: high = vigorous >= 3 or moderate >= 5 sessions/week; "
                 "low = no sessions; moderate otherwise.",
        ))

    # sedentary_minutes
    sed_vals = [v for d, v in sed_daily.items() if d in valid_days] or list(sed_daily.values())
    if sed_vals:
        derived.append(DerivedInput(
            name="sedentary_minutes", value=round(min(statistics.fmean(sed_vals), 1380)), unit="min/day",
            method=f"Mean waking sedentary minutes over {len(sed_vals)} day(s)",
            confidence="approximate", apply_by_default=True,
            note="Device-measured sitting time; the training data used self-reported sitting time, which people "
                 "often underestimate.",
        ))

    # bmi
    weights, heights = by_metric.get("body_weight", []), by_metric.get("height", [])
    if weights and heights:
        bmi = weights[-1].value / (heights[-1].value / 100) ** 2
        if 10 <= bmi <= 80:
            derived.append(DerivedInput(
                name="bmi", value=round(bmi, 1), unit="kg/m2",
                method=f"Profile weight {weights[-1].value:g} kg and height {heights[-1].value:g} cm",
                confidence="approximate", apply_by_default=True,
                note="Profile values are entered by the wearer; confirm with a measured height and weight.",
            ))

    # blood pressure (never applied by default)
    sbp = [r.value for r in by_metric.get("blood_pressure_systolic", [])]
    dbp = [r.value for r in by_metric.get("blood_pressure_diastolic", [])]
    if len(sbp) >= MIN_BP_READINGS and len(dbp) >= MIN_BP_READINGS:
        note = ("Cuffless smartwatch blood pressure is not accurate enough for clinical use; prefer a cuff "
                "measurement. Apply only if no cuff reading is available.")
        derived.append(DerivedInput(name="mean_sbp", value=round(statistics.fmean(sbp)), unit="mmHg",
                                    method=f"Mean of {len(sbp)} cuffless readings", confidence="low",
                                    apply_by_default=False, note=note))
        derived.append(DerivedInput(name="mean_dbp", value=round(statistics.fmean(dbp)), unit="mmHg",
                                    method=f"Mean of {len(dbp)} cuffless readings", confidence="low",
                                    apply_by_default=False, note=note))
    elif sbp or dbp:
        warnings.append(f"Only {min(len(sbp), len(dbp))} blood-pressure reading(s); at least {MIN_BP_READINGS} are needed.")

    spo2 = [r.value for r in by_metric.get("spo2", [])]
    hrv = [r.value for r in by_metric.get("hrv_rmssd", [])]
    info = {
        "mean_daily_steps": _r(statistics.fmean([steps_daily[d] for d in valid_days if d in steps_daily]) if
                               any(d in steps_daily for d in valid_days) else None, 0),
        "mean_sleep_minutes": _r(statistics.fmean(sleep_daily.values()) if sleep_daily else None, 0),
        "mean_spo2": _r(statistics.fmean(spo2) if spo2 else None),
        "min_spo2": _r(min(spo2) if spo2 else None, 0),
        "mean_hrv_rmssd": _r(statistics.fmean(hrv) if hrv else None),
        "mean_heart_rate": _r(statistics.fmean(r.value for r in hr) if hr else None, 0),
    }
    if spo2 and min(spo2) < 90:
        warnings.append("Night-time SpO2 dropped below 90% at least once; this is not used by the models but may "
                        "merit clinical follow-up.")

    day_rows = [
        WearableDay(
            date=d.isoformat(), wear_minutes=round(wear.get(d, 0)), valid=d in valid_days,
            resting_heart_rate=_r(rhr_daily.get(d), 0), steps=_r(steps_daily.get(d), 0),
            sedentary_minutes=_r(sed_daily.get(d), 0), sleep_minutes=_r(sleep_daily.get(d), 0),
            systolic=_r(sbp_daily.get(d), 0), diastolic=_r(dbp_daily.get(d), 0),
            vigorous_sessions=sum(1 for r in sessions if r.context == "vigorous" and r.ts.date() == d),
            moderate_sessions=sum(1 for r in sessions if r.context == "moderate" and r.ts.date() == d),
        )
        for d in days
    ]
    devices = sorted({str(r.get("device_id") or "").strip() for r in rows if r.get("device_id")} - {""})
    quality = WearableQuality(
        records_total=total_lines if total_lines is not None else len(rows),
        records_used=len(records),
        records_rejected=dict(sorted(rejected.items())),
        period_start=days[0].isoformat() if days else None,
        period_end=days[-1].isoformat() if days else None,
        period_days=period_days,
        valid_days=len(valid_days),
        heart_rate_interval_minutes=round(interval, 1),
        devices=devices[:5],
    )
    return WearableSummary(derived_inputs=derived, quality=quality, days=day_rows, info=info, warnings=warnings)
