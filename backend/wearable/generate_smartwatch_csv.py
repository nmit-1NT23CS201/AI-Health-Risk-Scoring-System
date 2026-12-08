"""Simulated smartwatch export (vendor-neutral CSV) for demonstrating wearable data import.

No real device export is available yet, so this generator produces a realistic, deterministic
stand-in. The format is deliberately vendor-neutral and "tidy" (one measurement per row) so that a
real exporter or, later, a live sensor bridge can emit exactly the same records:

    timestamp,device_id,metric,value,unit,context,source,detail

* ``timestamp``  ISO-8601 local time with UTC offset (e.g. 2026-11-30T06:35:00+05:30)
* ``metric``     one of METRICS below
* ``context``    sleep | rest | active | workout | awake | moderate | vigorous | profile
* ``source``     ppg_sensor | accelerometer | device_algorithm | cuffless_estimate | user_profile
* ``detail``     free text (e.g. workout type)

Physiology (per simulated day): sleep ~23:00-06:30 with lower heart rate and SpO2 sampling;
daytime heart rate around resting + 10-15 bpm; walking bouts and scheduled workouts raise heart rate
(moderate ~60%, vigorous ~78% of 220-age) and step counts; ~1 h off-wrist while charging (no
samples); occasional optical-sensor glitches (0 or >220 bpm) that a parser must reject; twice-daily
cuffless blood-pressure spot checks with realistic error; nightly HRV (RMSSD) and sleep duration;
daily device summaries (resting heart rate, waking sedentary minutes); profile weight and height.

Usage (repo root):
    python -m backend.wearable.generate_smartwatch_csv            # writes all personas
    python -m backend.wearable.generate_smartwatch_csv --days 14  # longer period
"""
from __future__ import annotations

import argparse
import csv
import io
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIRS = (REPO_ROOT / "backend" / "wearable" / "samples", REPO_ROOT / "frontend" / "public" / "samples")

COLUMNS = ("timestamp", "device_id", "metric", "value", "unit", "context", "source", "detail")
METRICS = {
    "heart_rate": "bpm",
    "steps": "count",
    "spo2": "%",
    "hrv_rmssd": "ms",
    "blood_pressure_systolic": "mmHg",
    "blood_pressure_diastolic": "mmHg",
    "resting_heart_rate": "bpm",
    "sedentary_minutes": "min",
    "sleep_duration": "min",
    "exercise_session": "min",
    "body_weight": "kg",
    "height": "cm",
}
TZ = timezone(timedelta(hours=5, minutes=30))
HR_INTERVAL_MIN = 5
STEP_INTERVAL_MIN = 15


@dataclass(frozen=True)
class Workout:
    weekday: int  # 0 = Monday
    start: str  # "HH:MM"
    minutes: int
    intensity: str  # "moderate" | "vigorous"
    kind: str


@dataclass(frozen=True)
class Persona:
    key: str
    description: str
    age: int
    resting_hr: float
    sbp: float
    dbp: float
    spo2_night: float
    hrv: float
    weight_kg: float
    height_cm: float
    walking_bouts: int  # short daily walks (not workouts)
    desk_steps: tuple[int, int]  # steps per 15 min while sitting
    workouts: tuple[Workout, ...] = field(default_factory=tuple)
    partial_day: int | None = None  # day index with poor wear (forgot the watch)


PERSONAS: dict[str, Persona] = {
    p.key: p
    for p in (
        Persona(
            key="sedentary_hypertensive_58m",
            description="58-year-old office worker, little leisure activity, elevated blood pressure",
            age=58, resting_hr=78, sbp=148, dbp=94, spo2_night=94.5, hrv=22, weight_kg=96, height_cm=172,
            walking_bouts=1, desk_steps=(0, 40), workouts=(),
        ),
        Persona(
            key="average_adult_47m",
            description="47-year-old with a few brisk walks a week and one weekend game",
            age=47, resting_hr=68, sbp=128, dbp=82, spo2_night=96.0, hrv=34, weight_kg=80, height_cm=176,
            walking_bouts=2, desk_steps=(0, 70),
            workouts=(
                Workout(1, "18:30", 35, "moderate", "brisk walk"),
                Workout(3, "18:30", 35, "moderate", "brisk walk"),
                Workout(5, "07:30", 30, "moderate", "cycling"),
                Workout(6, "08:00", 45, "vigorous", "badminton"),
            ),
            partial_day=4,
        ),
        Persona(
            key="active_adult_34f",
            description="34-year-old who runs four times a week and does yoga",
            age=34, resting_hr=56, sbp=114, dbp=72, spo2_night=97.5, hrv=58, weight_kg=58, height_cm=165,
            walking_bouts=3, desk_steps=(10, 120),
            workouts=(
                Workout(0, "06:30", 40, "vigorous", "running"),
                Workout(2, "06:30", 45, "vigorous", "running"),
                Workout(4, "06:30", 40, "vigorous", "running"),
                Workout(5, "07:00", 60, "vigorous", "running"),
                Workout(1, "19:00", 50, "moderate", "yoga"),
                Workout(6, "17:30", 45, "moderate", "swimming"),
            ),
        ),
    )
}


def _hm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def _fmt(x: float, nd: int = 0) -> str:
    return f"{x:.{nd}f}" if nd else str(int(round(x)))


def generate_rows(persona: Persona, start: date, days: int, seed: int = 42) -> list[dict]:
    """All rows for ``days`` days starting at ``start`` (local midnight), sorted by timestamp."""
    rng = np.random.default_rng(seed + sum(map(ord, persona.key)))
    device = f"SIMWATCH-{sum(map(ord, persona.key)) % 9000 + 1000}"  # stable across runs (no hash())
    hr_max = 220 - persona.age
    rows: list[dict] = []

    def add(ts: datetime, metric: str, value: str, context: str, source: str, detail: str = "") -> None:
        rows.append({"timestamp": ts.isoformat(), "device_id": device, "metric": metric, "value": value,
                     "unit": METRICS[metric], "context": context, "source": source, "detail": detail})

    t0 = datetime.combine(start, datetime.min.time(), tzinfo=TZ)
    add(t0, "body_weight", _fmt(persona.weight_kg + rng.normal(0, 0.3), 1), "profile", "user_profile")
    add(t0, "height", _fmt(persona.height_cm), "profile", "user_profile")

    for d in range(days):
        day0 = t0 + timedelta(days=d)
        weekday = day0.weekday()
        poor_wear = persona.partial_day == d
        # sleep window (minutes from this day's midnight): previous night until wake, and tonight
        wake = _hm("06:30") + int(rng.normal(0, 20))
        bed = _hm("23:00") + int(rng.normal(0, 25))
        charge_start = _hm("20:00") + int(rng.integers(0, 60))
        charge = (charge_start, charge_start + 60)
        off_wrist = (_hm("05:00"), _hm("23:30")) if poor_wear else None  # left on the charger all day

        workouts = [w for w in persona.workouts if w.weekday == weekday]
        workout_windows = [(_hm(w.start), _hm(w.start) + w.minutes, w) for w in workouts]
        walk_starts = sorted(rng.choice(np.arange(_hm("08:00"), _hm("20:00"), 15), size=persona.walking_bouts, replace=False))
        walks = [(int(s), int(s) + int(rng.integers(15, 31))) for s in walk_starts]

        def state(minute: int) -> str:
            if off_wrist and off_wrist[0] <= minute < off_wrist[1]:
                return "off"
            if charge[0] <= minute < charge[1]:
                return "off"
            if minute < wake or minute >= bed:
                return "sleep"
            for s, e, w in workout_windows:
                if s <= minute < e:
                    return f"workout:{w.intensity}"
            for s, e in walks:
                if s <= minute < e:
                    return "active"
            return "rest"

        # heart rate every 5 minutes
        hr_values_rest: list[float] = []
        for minute in range(0, 24 * 60, HR_INTERVAL_MIN):
            st = state(minute)
            if st == "off":
                continue
            circadian = 3 * math.sin(2 * math.pi * (minute - 14 * 60) / (24 * 60))
            if st == "sleep":
                hr, ctx = persona.resting_hr - 7 + rng.normal(0, 2.0), "sleep"
            elif st == "rest":
                hr, ctx = persona.resting_hr + 11 + circadian + rng.normal(0, 4.0), "rest"
                hr_values_rest.append(hr)
            elif st == "active":
                hr, ctx = persona.resting_hr + 30 + rng.normal(0, 6.0), "active"
            else:
                frac = 0.78 if st.endswith("vigorous") else 0.60
                hr, ctx = hr_max * frac + rng.normal(0, 5.0), "workout"
            if rng.random() < 0.002:  # optical glitch the importer must reject
                hr = float(rng.choice([0, 255]))
            add(day0 + timedelta(minutes=minute), "heart_rate", _fmt(hr), ctx, "ppg_sensor")

        # steps every 15 minutes (+ waking sedentary minutes from the same buckets)
        sedentary = 0
        for minute in range(0, 24 * 60, STEP_INTERVAL_MIN):
            states = [state(minute + k) for k in range(STEP_INTERVAL_MIN)]
            if all(s == "off" for s in states):
                continue
            if all(s == "sleep" for s in states):
                steps, ctx = 0, "sleep"
            elif any(s == "workout:vigorous" for s in states):
                steps, ctx = int(rng.integers(1700, 2300)), "workout"
            elif any(s.startswith("workout") for s in states):
                steps, ctx = int(rng.integers(900, 1500)), "workout"
            elif any(s == "active" for s in states):
                steps, ctx = int(rng.integers(700, 1300)), "active"
            else:
                steps, ctx = int(rng.integers(*persona.desk_steps)), "rest"
                if steps < 50 and not any(s == "sleep" for s in states):
                    sedentary += STEP_INTERVAL_MIN
            add(day0 + timedelta(minutes=minute), "steps", str(steps), ctx, "accelerometer")

        # night-time SpO2 every 30 minutes (morning part of this day's sleep)
        for minute in range(0, max(wake, 0), 30):
            if state(minute) == "sleep":
                spo2 = min(100.0, persona.spo2_night + rng.normal(0, 1.0))
                add(day0 + timedelta(minutes=minute), "spo2", _fmt(spo2), "sleep", "ppg_sensor")

        # nightly summaries at wake time
        wake_ts = day0 + timedelta(minutes=wake)
        sleep_min = (24 * 60 - (bed + int(rng.normal(0, 10)))) + wake if d > 0 else wake + 30
        add(wake_ts, "sleep_duration", _fmt(max(240, sleep_min)), "sleep", "device_algorithm")
        add(wake_ts, "hrv_rmssd", _fmt(max(8.0, persona.hrv + rng.normal(0, persona.hrv * 0.15))), "sleep", "ppg_sensor")

        # cuffless blood-pressure spot checks (morning + evening), deliberately noisy
        if not poor_wear:
            for hhmm in ("07:15", "21:30"):
                ts = day0 + timedelta(minutes=_hm(hhmm) + int(rng.integers(0, 10)))
                add(ts, "blood_pressure_systolic", _fmt(persona.sbp + rng.normal(0, 8)), "rest", "cuffless_estimate")
                add(ts, "blood_pressure_diastolic", _fmt(persona.dbp + rng.normal(0, 5)), "rest", "cuffless_estimate")

        # workout sessions
        for s, e, w in workout_windows:
            add(day0 + timedelta(minutes=s), "exercise_session", str(w.minutes), w.intensity, "device_algorithm", w.kind)

        # end-of-day device summaries
        eod = day0 + timedelta(hours=23, minutes=59)
        if not poor_wear:
            rhr = np.percentile(hr_values_rest, 10) - 4 if hr_values_rest else persona.resting_hr
            add(eod, "resting_heart_rate", _fmt(rhr), "awake", "device_algorithm")
        add(eod, "sedentary_minutes", str(sedentary), "awake", "device_algorithm")

    rows.sort(key=lambda r: (r["timestamp"], r["metric"]))
    return rows


def to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--start", default="2026-11-30", help="first local date (YYYY-MM-DD)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    start = date.fromisoformat(args.start)
    for out_dir in SAMPLE_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
    for persona in PERSONAS.values():
        text = to_csv(generate_rows(persona, start, args.days, args.seed))
        for out_dir in SAMPLE_DIRS:
            (out_dir / f"smartwatch_{persona.key}.csv").write_text(text, encoding="utf-8")
        print(f"{persona.key}: {text.count(chr(10)) - 1} rows, {len(text.encode()) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
