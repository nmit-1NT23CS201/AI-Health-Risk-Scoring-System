"""Smartwatch import: simulated export generator, parser/quality checks, input derivation, endpoint."""
from __future__ import annotations

import json
from datetime import date

import pytest

from backend.api.v2 import wearable
from backend.wearable import generate_smartwatch_csv as gen

START = date(2026, 11, 30)


def _csv(key: str, days: int = 7) -> str:
    return gen.to_csv(gen.generate_rows(gen.PERSONAS[key], START, days))


def _summary(text: str):
    rows, n = wearable.records_from_csv(text)
    return wearable.summarize(rows, n)


def _derived(summary) -> dict:
    return {d.name: d for d in summary.derived_inputs}


# ------------------------------------------------------------------ generator
def test_generator_is_deterministic_and_well_formed():
    a, b = _csv("average_adult_47m"), _csv("average_adult_47m")
    assert a == b
    header, *lines = a.strip().split("\n")
    assert header.split(",") == list(gen.COLUMNS)
    metrics = {line.split(",")[2] for line in lines}
    assert metrics <= set(gen.METRICS) and {"heart_rate", "steps", "exercise_session", "resting_heart_rate"} <= metrics


def test_committed_samples_match_the_generator():
    """backend/wearable/samples and frontend/public/samples are regenerated, not hand-edited."""
    for key in gen.PERSONAS:
        expected = _csv(key)
        for d in gen.SAMPLE_DIRS:
            path = d / f"smartwatch_{key}.csv"
            assert path.read_text(encoding="utf-8") == expected, path


# ------------------------------------------------------------------ derivation per persona
@pytest.mark.parametrize("key,level", [
    ("active_adult_34f", "high"), ("average_adult_47m", "moderate"), ("sedentary_hypertensive_58m", "low"),
])
def test_activity_level_follows_training_definition(key, level):
    assert _derived(_summary(_csv(key)))["physical_activity_level"].value == level


def test_resting_pulse_bmi_and_sedentary_track_the_persona():
    for key, p in gen.PERSONAS.items():
        d = _derived(_summary(_csv(key)))
        assert abs(d["mean_pulse"].value - p.resting_hr) <= 4, key
        assert d["bmi"].value == pytest.approx(p.weight_kg / (p.height_cm / 100) ** 2, abs=0.3)
    sed = {k: _derived(_summary(_csv(k)))["sedentary_minutes"].value for k in gen.PERSONAS}
    assert sed["sedentary_hypertensive_58m"] > sed["average_adult_47m"] > sed["active_adult_34f"]


def test_cuffless_bp_is_offered_but_never_applied_by_default():
    d = _derived(_summary(_csv("sedentary_hypertensive_58m")))
    assert d["mean_sbp"].apply_by_default is False and d["mean_dbp"].apply_by_default is False
    assert d["mean_sbp"].confidence == "low" and "not accurate enough" in d["mean_sbp"].note
    assert 135 <= d["mean_sbp"].value <= 160
    assert all(x.apply_by_default for n, x in d.items() if n not in ("mean_sbp", "mean_dbp"))


def test_derived_values_are_valid_model_inputs():
    from backend.api.v2.schemas import ModeAInputs

    for key in gen.PERSONAS:
        d = _derived(_summary(_csv(key)))
        inputs = {n: x.value for n, x in d.items()}
        ModeAInputs(age=50, gender="male", **inputs)  # raises if any derived value is out of bounds


# ------------------------------------------------------------------ quality checks
def test_glitches_are_rejected_and_counted():
    text = _csv("sedentary_hypertensive_58m")
    glitches = sum(1 for line in text.split("\n") if ",heart_rate,0," in line or ",heart_rate,255," in line)
    s = _summary(text)
    assert glitches > 0 and s.quality.records_rejected == {"implausible value (sensor glitch)": glitches}
    assert s.quality.records_used + glitches == s.quality.records_total


def test_poor_wear_day_is_not_valid():
    s = _summary(_csv("average_adult_47m"))
    assert s.quality.valid_days == 6 and [d.valid for d in s.days].count(False) == 1


def test_short_export_warns():
    s = _summary(_csv("active_adult_34f", days=3))
    assert any("at least 4" in w for w in s.warnings) and any("extrapolated" in w for w in s.warnings)


def test_bad_rows_are_classified():
    text = ("timestamp,metric,value\n"
            "2026-12-01T08:00:00+05:30,heart_rate,70\n"
            "not-a-date,heart_rate,70\n"
            "2026-12-01T08:05:00+05:30,heart_rate,abc\n"
            "2026-12-01T08:10:00+05:30,blood_glucose,99\n")
    s = _summary(text)
    assert s.quality.records_rejected == {"non-numeric value": 1, "unknown metric": 1, "unreadable timestamp": 1}


@pytest.mark.parametrize("text,needle", [
    ("", "empty"),
    ("time,metric,value\n2026-12-01T08:00:00,heart_rate,70\n", "timestamp"),
    ("timestamp,metric,value\nnope,heart_rate,70\n", "No usable"),
])
def test_unusable_uploads_raise(text, needle):
    with pytest.raises(wearable.WearableParseError, match=needle):
        _summary(text)


def test_header_is_case_insensitive_and_bom_tolerant():
    s = _summary("﻿Timestamp,Metric,Value\n2026-12-01T08:00:00+05:30,heart_rate,70\n")
    assert s.quality.records_used == 1


# ------------------------------------------------------------------ endpoint
def test_endpoint_accepts_csv(client):
    r = client.post("/v2/wearable/summary", content=_csv("active_adult_34f").encode(), headers={"Content-Type": "text/csv"})
    assert r.status_code == 200
    j = r.json()
    assert {d["name"] for d in j["derived_inputs"]} >= {"mean_pulse", "physical_activity_level", "sedentary_minutes"}
    assert j["quality"]["period_days"] == 7 and len(j["days"]) == 7


def test_endpoint_accepts_sensor_json_records(client):
    records = [{"timestamp": f"2026-12-01T08:{m:02d}:00+05:30", "metric": "heart_rate", "value": 70 + m % 5,
                "context": "rest"} for m in range(0, 60, 5)]
    records.append({"timestamp": "2026-12-01T09:00:00+05:30", "metric": "exercise_session", "value": 30,
                    "context": "vigorous"})
    r = client.post("/v2/wearable/summary", json={"records": records})
    assert r.status_code == 200 and r.json()["quality"]["records_used"] == 13


def test_endpoint_errors(client):
    bad = client.post("/v2/wearable/summary", content=b"a,b\n1,2\n", headers={"Content-Type": "text/csv"})
    assert bad.status_code == 422 and bad.json()["error"] == "invalid_wearable_data"
    assert client.post("/v2/wearable/summary", content=b"x", headers={"Content-Type": "image/png"}).status_code == 415
    assert client.post("/v2/wearable/summary", json={"records": []}).status_code == 422
    assert client.post("/v2/wearable/summary", content=b"\xff\xfe", headers={"Content-Type": "text/csv"}).status_code == 422


def test_endpoint_body_limit_is_larger_than_predict(client):
    text = _csv("active_adult_34f")
    assert len(text.encode()) > 64 * 1024  # bigger than the general limit, still accepted here
    big = b"timestamp,metric,value\n" + b"2026-12-01T08:00:00+05:30,heart_rate,70\n" * 140_000  # ~5.6 MB
    r = client.post("/v2/wearable/summary", content=big, headers={"Content-Type": "text/csv"})
    assert r.status_code == 413


def test_endpoint_stores_nothing(client):
    import sqlite3

    import backend.database.database as db

    before = sqlite3.connect(db.DB_PATH).execute("SELECT COUNT(*) FROM v2_assessments").fetchone()[0]
    client.post("/v2/wearable/summary", content=_csv("active_adult_34f").encode(), headers={"Content-Type": "text/csv"})
    assert sqlite3.connect(db.DB_PATH).execute("SELECT COUNT(*) FROM v2_assessments").fetchone()[0] == before


def test_openapi_documents_both_content_types(client):
    spec = client.get("/openapi.json").json()["paths"]["/v2/wearable/summary"]["post"]["requestBody"]["content"]
    assert set(spec) == {"text/csv", "application/json"}
    assert json.dumps(spec)  # serialisable
