from __future__ import annotations

import json
import sqlite3
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

import backend.database.database as db

pytestmark = pytest.mark.artifacts

A = {"age": 52, "gender": "female", "bmi": 29, "mean_sbp": 128, "mean_dbp": 82}
B = {**A, "hba1c": 5.9, "total_cholesterol": 205}


def _rows(sql="SELECT * FROM v2_assessments ORDER BY id"):
    conn = sqlite3.connect(db.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql).fetchall()]
    finally:
        conn.close()


DEFAULT_ID = "test-client-0"


def _post(client, mode="A", inputs=A, headers=None, **kw):
    r = client.post("/v2/predict", json={"mode": mode, "inputs": inputs, "include_explanation": False, **kw},
                    headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


def _wipe():
    """Remove every row regardless of client (test housekeeping, bypasses the scoped API)."""
    conn = sqlite3.connect(db.DB_PATH)
    try:
        conn.execute("DELETE FROM v2_assessments")
        conn.commit()
    finally:
        conn.close()


@pytest.fixture(autouse=True)
def clean_history(client):
    """Every request in this module carries a default client id unless a test overrides/removes it."""
    _wipe()
    client.headers["X-Client-ID"] = DEFAULT_ID
    yield
    client.headers.pop("X-Client-ID", None)
    _wipe()


# ------------------------------------------------------------------ schema / lifecycle
def test_tables_created_by_lifespan_not_import(monkeypatch, tmp_path, preserve_v2_state):
    from backend.api.main import app

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "fresh.db")
    assert not (tmp_path / "fresh.db").exists()  # nothing at import time
    with TestClient(app):
        pass
    cols = {r["name"]: r for r in _rows("PRAGMA table_info(v2_assessments)")}
    assert list(cols) == ["id", "submission_id", "created_at", "disease", "mode", "config_key", "inputs_json",
                          "model_input_json", "probability", "threshold", "predicted_positive", "imputed_json",
                          "model_version", "artifact_sha256", "schema_version", "patient_name", "client_id"]
    idx = {r["name"] for r in _rows("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"idx_v2_assessments_submission", "idx_v2_assessments_created"} <= idx


def test_create_v2_tables_is_idempotent(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "fresh2.db")
    db.create_v2_tables()
    db.create_v2_tables()
    tables = {r["name"] for r in _rows("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "v2_assessments" in tables and "assessments" not in tables  # V1 table is no longer created


def test_check_constraints_reject_bad_rows():
    base = dict(submission_id="s", created_at="t", disease="cvd", mode="A", config_key="k", inputs_json="{}",
                model_input_json="{}", probability=0.1, threshold=0.2, predicted_positive=0, imputed_json="[]",
                model_version="v", artifact_sha256="x", schema_version=1)
    for bad in ({"disease": "flu"}, {"mode": "C"}, {"predicted_positive": 2}):
        with pytest.raises(sqlite3.IntegrityError):
            db.save_v2_submission("c", [{**base, **bad}])


def test_submission_insert_is_atomic():
    base = dict(submission_id="atomic", created_at="t", disease="cvd", mode="A", config_key="k", inputs_json="{}",
                model_input_json="{}", probability=0.1, threshold=0.2, predicted_positive=0, imputed_json="[]",
                model_version="v", artifact_sha256="x", schema_version=1)
    rows = [base, {**base, "disease": "diabetes"}, {**base, "disease": "not-a-disease"}]
    with pytest.raises(sqlite3.IntegrityError):
        db.save_v2_submission("c", rows)
    assert _rows() == []  # nothing stored


# ------------------------------------------------------------------ persistence via /v2/predict
def test_three_disease_predict_creates_three_rows_sharing_submission_id(client):
    body = _post(client)
    rows = _rows()
    assert body["history_saved"] is True and body["warnings"] == []
    assert len(rows) == 3
    assert {r["submission_id"] for r in rows} == {body["submission_id"]}
    assert [r["disease"] for r in rows] == ["cvd", "diabetes", "hypertension"]
    for r, res in zip(rows, body["results"]):
        assert r["probability"] == res["probability"] and r["threshold"] == res["threshold"]
        assert r["predicted_positive"] == int(res["predicted_positive"])
        assert r["config_key"] == res["config_key"] and r["model_version"] == res["model_version"]
        assert r["artifact_sha256"] == res["artifact_sha256"] and r["schema_version"] == 1 and r["mode"] == "A"
        assert json.loads(r["imputed_json"]) == res["imputed_features"]
    # timestamps: UTC ISO-8601 with Z, identical across the submission
    assert len({r["created_at"] for r in rows}) == 1
    assert rows[0]["created_at"].endswith("Z")
    datetime.fromisoformat(rows[0]["created_at"].replace("Z", "+00:00"))
    # inputs as submitted (human enums), encoded vector in model order with NaN as null
    assert json.loads(rows[0]["inputs_json"]) == {**A}
    vec = json.loads(rows[0]["model_input_json"])
    assert vec["gender"] == 2.0 and vec["bmi"] == 29.0 and vec["smoking_status"] is None
    assert list(vec)[:3] == ["age", "gender", "education_level"]


def test_save_to_history_false_creates_no_rows(client):
    body = _post(client, save_to_history=False)
    assert body["history_saved"] is False and body["warnings"] == []
    assert _rows() == []


def test_subset_of_diseases_and_mode_b(client):
    body = _post(client, mode="B", inputs=B, diseases=["diabetes", "cvd"])
    rows = _rows()
    assert len(rows) == 2 and {r["mode"] for r in rows} == {"B"} and body["history_saved"] is True


def test_failed_validation_stores_nothing(client):
    r = client.post("/v2/predict", json={"mode": "A", "inputs": {"age": 52}})
    assert r.status_code == 422 and _rows() == []


# ------------------------------------------------------------------ failure policy
def test_db_failure_after_prediction_returns_200_with_warning(client, monkeypatch):
    def boom(*a, **k):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(db, "save_v2_submission", boom)
    r = client.post("/v2/predict", json={"mode": "A", "inputs": A})
    assert r.status_code == 200
    body = r.json()
    assert body["history_saved"] is False
    assert len(body["warnings"]) == 1 and "could not be saved" in body["warnings"][0]
    assert "disk I/O" not in json.dumps(body)  # no internal detail leaked
    assert len(body["results"]) == 3 and all(x["explanation"] for x in body["results"])  # prediction intact


# ------------------------------------------------------------------ list / get / delete
def test_list_is_newest_first_grouped_and_paginated(client):
    ids = [_post(client)["submission_id"] for _ in range(3)]
    full = client.get("/v2/history").json()
    assert [i["submission_id"] for i in full["items"]] == ids[::-1]
    assert full["next_before_id"] is None
    first = full["items"][0]
    assert first["mode"] == "A" and len(first["results"]) == 3 and first["created_at"].endswith("Z")
    assert set(first["results"][0]) == {"disease", "config_key", "probability", "threshold", "predicted_positive",
                                        "model_version"}

    p1 = client.get("/v2/history?limit=2").json()
    assert [i["submission_id"] for i in p1["items"]] == ids[::-1][:2] and p1["next_before_id"] is not None
    p2 = client.get(f"/v2/history?limit=2&before_id={p1['next_before_id']}").json()
    assert [i["submission_id"] for i in p2["items"]] == ids[::-1][2:] and p2["next_before_id"] is None


def test_no_next_page_when_total_is_a_multiple_of_the_limit(client):
    ids = [_post(client)["submission_id"] for _ in range(4)]
    p1 = client.get("/v2/history?limit=2").json()
    p2 = client.get(f"/v2/history?limit=2&before_id={p1['next_before_id']}").json()
    assert [i["submission_id"] for i in p2["items"]] == ids[::-1][2:]
    assert p2["next_before_id"] is None  # previously reported "more" and led to an empty page
    assert client.get("/v2/history?limit=4").json()["next_before_id"] is None


@pytest.mark.parametrize("q", ["limit=0", "limit=101", "before_id=0", "limit=abc"])
def test_list_query_validation(client, q):
    assert client.get(f"/v2/history?{q}").status_code == 422


def test_get_submission_detail_and_404(client):
    sid = _post(client, mode="B", inputs=B)["submission_id"]
    d = client.get(f"/v2/history/{sid}")
    assert d.status_code == 200
    j = d.json()
    assert j["submission_id"] == sid and j["mode"] == "B" and j["inputs"] == B
    assert [r["disease"] for r in j["results"]] == ["cvd", "diabetes", "hypertension"]
    r0 = j["results"][0]
    assert r0["model_input"]["hba1c"] == 5.9 and r0["model_input"]["smoking_status"] is None
    assert "smoking_status" in r0["imputed_features"] and len(r0["artifact_sha256"]) == 64
    assert client.get("/v2/history/does-not-exist").status_code == 404


def test_delete_one_and_404(client):
    keep, drop = _post(client)["submission_id"], _post(client)["submission_id"]
    r = client.delete(f"/v2/history/{drop}")
    assert r.status_code == 200 and r.json() == {"deleted_rows": 3, "submission_id": drop}
    assert [i["submission_id"] for i in client.get("/v2/history").json()["items"]] == [keep]
    assert client.delete(f"/v2/history/{drop}").status_code == 404
    assert client.get(f"/v2/history/{drop}").status_code == 404


def test_delete_all_requires_confirm_true(client):
    _post(client)
    _post(client)
    for q in ("", "?confirm=false", "?confirm=0", "?confirm=maybe"):
        assert client.delete(f"/v2/history{q}").status_code == 422
    assert len(_rows()) == 6  # guard held
    r = client.delete("/v2/history?confirm=true")
    assert r.status_code == 200 and r.json()["deleted_rows"] == 6
    assert _rows() == [] and client.get("/v2/history").json() == {"items": [], "next_before_id": None}


def test_history_works_while_registry_is_unavailable(client, monkeypatch, tmp_path, preserve_v2_state):
    sid = _post(client)["submission_id"]
    monkeypatch.setenv("V2_RESULTS_JSON", str(tmp_path / "missing.json"))
    from backend.api.main import app

    with TestClient(app, headers={"X-Client-ID": DEFAULT_ID}) as c:
        assert c.post("/v2/predict", json={"mode": "A", "inputs": A}).status_code == 503
        assert [i["submission_id"] for i in c.get("/v2/history").json()["items"]] == [sid]
        assert c.delete(f"/v2/history/{sid}").status_code == 200


def test_history_db_error_is_503_not_500(client, monkeypatch):
    def boom(*a, **k):
        raise sqlite3.OperationalError("no such table")

    monkeypatch.setattr(db, "list_v2_history", boom)
    r = client.get("/v2/history")
    assert r.status_code == 503 and r.json()["error"] == "v2_history_unavailable"
    assert "no such table" not in r.text

# ------------------------------------------------------------------ patient_name
def test_patient_name_saved_listed_and_in_detail(client):
    sid = _post(client, patient_name="  Aarav Sharma  ")["submission_id"]
    assert _rows()[0]["patient_name"] == "Aarav Sharma"  # trimmed
    listed = client.get("/v2/history").json()["items"][0]
    assert listed["submission_id"] == sid and listed["patient_name"] == "Aarav Sharma"
    assert client.get(f"/v2/history/{sid}").json()["patient_name"] == "Aarav Sharma"


def test_patient_name_defaults_to_none_and_blank_is_none(client):
    sid_a = _post(client)["submission_id"]
    sid_b = _post(client, patient_name="   ")["submission_id"]
    assert all(r["patient_name"] is None for r in _rows())
    items = {i["submission_id"]: i for i in client.get("/v2/history").json()["items"]}
    assert items[sid_a]["patient_name"] is None and items[sid_b]["patient_name"] is None
    assert client.get(f"/v2/history/{sid_a}").json()["patient_name"] is None


def test_patient_name_length_limit(client):
    ok = client.post("/v2/predict", json={"mode": "A", "inputs": A, "include_explanation": False,
                                          "patient_name": "x" * 120})
    assert ok.status_code == 200
    bad = client.post("/v2/predict", json={"mode": "A", "inputs": A, "patient_name": "x" * 121})
    assert bad.status_code == 422


def test_patient_name_not_stored_when_history_disabled(client):
    _post(client, patient_name="Nobody", save_to_history=False)
    assert _rows() == []


def test_existing_database_is_upgraded_without_data_loss(monkeypatch, tmp_path):
    """A DB created before patient_name existed gains the column; old rows survive with NULL."""
    path = tmp_path / "old.db"
    monkeypatch.setattr(db, "DB_PATH", path)
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE v2_assessments (
        id INTEGER PRIMARY KEY AUTOINCREMENT, submission_id TEXT NOT NULL, created_at TEXT NOT NULL,
        disease TEXT NOT NULL CHECK (disease IN ('cvd','diabetes','hypertension')),
        mode TEXT NOT NULL CHECK (mode IN ('A','B')), config_key TEXT NOT NULL, inputs_json TEXT NOT NULL,
        model_input_json TEXT NOT NULL, probability REAL NOT NULL, threshold REAL NOT NULL,
        predicted_positive INTEGER NOT NULL CHECK (predicted_positive IN (0,1)), imputed_json TEXT,
        model_version TEXT NOT NULL, artifact_sha256 TEXT NOT NULL, schema_version INTEGER NOT NULL DEFAULT 1)""")
    conn.execute("INSERT INTO v2_assessments (submission_id, created_at, disease, mode, config_key, inputs_json,"
                 " model_input_json, probability, threshold, predicted_positive, model_version, artifact_sha256)"
                 " VALUES ('old','2026-01-01T00:00:00.000Z','cvd','A','cvd_mode_a','{}','{}',0.1,0.13,0,'v','x')")
    conn.commit()
    conn.close()
    db.create_v2_tables()
    db.create_v2_tables()  # idempotent
    rows = db.get_v2_submission("anonymous", "old")  # pre-upgrade rows belong to "anonymous"
    assert len(rows) == 1 and rows[0]["patient_name"] is None and rows[0]["probability"] == 0.1
    assert rows[0]["client_id"] == "anonymous"
    row = {**rows[0]}
    row.pop("id")
    row.update(submission_id="new", patient_name="Priya")
    row.pop("client_id", None)
    db.save_v2_submission("dev-1", [row])
    assert db.get_v2_submission("dev-1", "new")[0]["patient_name"] == "Priya"
    assert db.get_v2_submission("anonymous", "new") == []

# ------------------------------------------------------------------ per-client isolation
A_ID = {"X-Client-ID": "client-a"}
B_ID = {"X-Client-ID": "client-b"}


def test_clients_see_only_their_own_history(client):
    sid_a = _post(client, headers=A_ID, patient_name="Alice")["submission_id"]
    sid_b = _post(client, headers=B_ID, patient_name="Bob")["submission_id"]
    a = [i["submission_id"] for i in client.get("/v2/history", headers=A_ID).json()["items"]]
    b = [i["submission_id"] for i in client.get("/v2/history", headers=B_ID).json()["items"]]
    assert a == [sid_a] and b == [sid_b]
    assert {r["client_id"] for r in _rows()} == {"client-a", "client-b"}


def test_headerless_callers_share_no_bucket(client):
    """No shared "anonymous" history: without a client id nothing is saved and history is refused."""
    client.headers.pop("X-Client-ID")
    body = _post(client, patient_name="Alice Secret")
    assert body["history_saved"] is False and "X-Client-ID" in body["warnings"][0]
    assert len(body["results"]) == 3  # the prediction itself still works
    assert _rows() == []
    for method, path in (("get", "/v2/history"), ("get", "/v2/history/x"), ("delete", "/v2/history/x"),
                         ("delete", "/v2/history?confirm=true")):
        assert getattr(client, method)(path).status_code == 400


def test_legacy_anonymous_rows_are_not_served(client):
    row = dict(submission_id="legacy", created_at="2026-01-01T00:00:00.000Z", disease="cvd", mode="A",
               config_key="cvd_mode_a", inputs_json="{}", model_input_json="{}", probability=0.1, threshold=0.2,
               predicted_positive=0, imputed_json="[]", model_version="v", artifact_sha256="x", schema_version=1)
    db.save_v2_submission(db.DEFAULT_CLIENT_ID, [row])
    client.headers.pop("X-Client-ID")
    assert client.get("/v2/history/legacy").status_code == 400
    assert client.get("/v2/history/legacy", headers=A_ID).status_code == 404


def test_client_cannot_fetch_another_clients_submission(client):
    sid_b = _post(client, headers=B_ID)["submission_id"]
    assert client.get(f"/v2/history/{sid_b}", headers=A_ID).status_code == 404
    assert client.get(f"/v2/history/{sid_b}").status_code == 404  # the default test client is another client
    assert client.get(f"/v2/history/{sid_b}", headers=B_ID).status_code == 200


def test_client_cannot_delete_another_clients_submission(client):
    sid_b = _post(client, headers=B_ID)["submission_id"]
    assert client.delete(f"/v2/history/{sid_b}", headers=A_ID).status_code == 404
    assert len(_rows()) == 3  # untouched
    assert db.delete_v2_submission("client-a", sid_b) == 0  # DB layer: 0 rows
    assert len(_rows()) == 3
    assert client.delete(f"/v2/history/{sid_b}", headers=B_ID).json()["deleted_rows"] == 3


def test_delete_all_only_clears_the_callers_rows(client):
    _post(client, headers=A_ID)
    _post(client, headers=A_ID)
    sid_b = _post(client, headers=B_ID)["submission_id"]
    assert client.delete("/v2/history?confirm=true", headers=A_ID).json()["deleted_rows"] == 6
    assert client.get("/v2/history", headers=A_ID).json()["items"] == []
    assert [i["submission_id"] for i in client.get("/v2/history", headers=B_ID).json()["items"]] == [sid_b]
    assert {r["client_id"] for r in _rows()} == {"client-b"}


def test_pagination_is_scoped_per_client(client):
    a_ids = [_post(client, headers=A_ID)["submission_id"] for _ in range(3)]
    _post(client, headers=B_ID)
    p1 = client.get("/v2/history?limit=2", headers=A_ID).json()
    assert [i["submission_id"] for i in p1["items"]] == a_ids[::-1][:2] and p1["next_before_id"] is not None
    p2 = client.get(f"/v2/history?limit=2&before_id={p1['next_before_id']}", headers=A_ID).json()
    assert [i["submission_id"] for i in p2["items"]] == a_ids[::-1][2:]


def test_client_id_trimmed_blank_means_none_and_format_rules(client):
    _post(client, headers={"X-Client-ID": "  padded-id  "})
    blank = _post(client, headers={"X-Client-ID": "   "})
    assert blank["history_saved"] is False
    assert {r["client_id"] for r in _rows()} == {"padded-id"}
    assert client.get("/v2/history", headers={"X-Client-ID": "x" * 128}).status_code == 200
    assert client.get("/v2/history", headers={"X-Client-ID": "3f2b8c1e-9d4a-4f6b-8a2e-1c5d7e9f0a3b"}).status_code == 200
    for bad in ("x" * 129, "short", "has space inside", "semi;colon-id", "../../etc/passwd", "a'or'1'='1xx"):
        assert client.get("/v2/history", headers={"X-Client-ID": bad}).status_code == 422, bad


def test_client_id_never_leaks_into_responses(client):
    body = _post(client, headers=A_ID)
    assert "client-a" not in json.dumps(body)
    item = client.get("/v2/history", headers=A_ID).json()
    assert "client-a" not in json.dumps(item)


def test_health_reports_sqlite_backend_without_connection_details(client):
    h = client.get("/v2/health").json()
    assert h["database_backend"] == "sqlite" and "DATABASE_URL" not in json.dumps(h)


def test_backend_selection_and_placeholder_translation(monkeypatch):
    for url, expected in (("", "sqlite"), ("sqlite:///x", "sqlite"), ("postgres://u:p@h/db", "postgresql"),
                          ("postgresql://u:p@h/db", "postgresql")):
        monkeypatch.setenv("DATABASE_URL", url)
        assert db.backend_name() == expected
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h/db")
    assert db._q("SELECT * FROM t WHERE a = ? AND b = ?") == "SELECT * FROM t WHERE a = %s AND b = %s"
    monkeypatch.delenv("DATABASE_URL")
    assert db._q("a = ?") == "a = ?"


def test_cors_allows_client_id_header_and_env_origins(monkeypatch):
    from backend.api import main

    r = TestClient(main.app).options("/v2/history", headers={
        "Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": "x-client-id"})
    assert r.status_code == 200 and "x-client-id" in r.headers["access-control-allow-headers"].lower()
    monkeypatch.setenv("CORS_ORIGINS", " https://app.example.com , https://b.example.com ")
    assert main.cors_origins() == ["https://app.example.com", "https://b.example.com"]
    monkeypatch.delenv("CORS_ORIGINS")
    assert main.cors_origins() == ["http://localhost:3000", "http://127.0.0.1:3000"]