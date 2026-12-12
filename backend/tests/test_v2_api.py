from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from backend.api.v2 import config

pytestmark = pytest.mark.artifacts

A = {"age": 52, "gender": "female", "bmi": 29, "mean_sbp": 128, "mean_dbp": 82}


def test_predict_mode_a_all_diseases(client):
    r = client.post("/v2/predict", json={"mode": "A", "inputs": A, "save_to_history": False})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "A" and body["history_saved"] is False and body["warnings"] == [] and "disclaimer" in body
    assert {"risk_score", "overall_score", "risk_level"}.isdisjoint(body)
    assert [x["disease"] for x in body["results"]] == ["cvd", "diabetes", "hypertension"]
    htn = body["results"][2]
    assert {"mean_sbp", "mean_dbp"} <= set(htn["ignored_inputs"])  # leakage exclusions reported, not silent
    assert "mean_sbp" not in htn["imputed_features"]
    for x in body["results"]:
        assert 0 <= x["probability"] <= 1 and x["decision_label"] in ("screen_positive", "screen_negative")
        assert x["predicted_positive"] == (x["probability"] >= x["threshold"])
        assert x["explanation"]["additive_to_calibrated_probability"] is False


def test_predict_mode_b_subset_and_options(client):
    body = {"mode": "B", "diseases": ["diabetes"], "include_explanation": False, "save_to_history": False,
            "inputs": {**A, "hba1c": 6.8, "fasting_glucose": 130, "total_cholesterol": 200}}
    r = client.post("/v2/predict", json=body)
    assert r.status_code == 200
    res = r.json()["results"][0]
    assert res["explanation"] is None and res["config_key"] == "diabetes_mode_b"
    assert {"hba1c", "fasting_glucose"} <= set(res["ignored_inputs"])  # excluded for diabetes (target-defining)


def test_age_top_coding_reported(client):
    r = client.post("/v2/predict", json={"mode": "A", "inputs": {**A, "age": 90}, "include_explanation": False})
    assert r.status_code == 200 and r.json()["input_adjustments"]


@pytest.mark.parametrize(
    "body",
    [
        {"mode": "A", "inputs": {**A, "hba1c": 5.5}},
        {"mode": "A", "inputs": {"age": 52, "gender": "female"}},
        {"mode": "A", "inputs": {**A, "bmi": 3}},
        {"mode": "C", "inputs": A},
        {"mode": "A", "inputs": A, "diseases": []},
    ],
)
def test_invalid_requests_are_422(client, body):
    assert client.post("/v2/predict", json=body).status_code == 422


def test_health(client):
    h = client.get("/v2/health")
    assert h.status_code == 200
    j = h.json()
    assert j["status"] == "ok" and len(j["configs"]) == 6 and j["sklearn_version_matches"] is True


def test_model_metrics_are_offline_only(client):
    j = client.get("/v2/model-metrics").json()
    assert j["evaluation"] == "offline_held_out_nhanes_test_split" and j["caveats"]
    assert len(j["configs"]) == 6
    rec = next(r for r in json.loads(config.DEFAULT_RESULTS_JSON.read_text())["results"] if r["config_key"] == "cvd_mode_a")
    c = j["configs"]["cvd_mode_a"]
    assert c["locked_threshold"] == rec["selected_threshold"] and c["test_metrics"] == rec["test_metrics"]
    assert "exploratory_risk_bands" not in str(j)


def test_model_visuals_match_locked_metrics(client):
    j = client.get("/v2/model-visuals").json()
    assert j["evaluation"] == "offline_held_out_nhanes_test_split" and len(j["configs"]) == 6
    recs = {r["config_key"]: r for r in json.loads(config.DEFAULT_RESULTS_JSON.read_text())["results"]}
    for key, c in j["configs"].items():
        rec = recs[key]
        assert c["threshold"] == rec["selected_threshold"] and c["n_test"] == rec["n_test"]
        cf, stored = c["confusion"], rec["test_binary_at_optimized_threshold"]
        assert {k: stored[k] for k in ("tp", "fp", "fn", "tn")} == cf
        assert sum(cf.values()) == c["n_test"] == sum(c["histogram"]["positive"]) + sum(c["histogram"]["negative"])
        assert sum(c["histogram"]["positive"]) == c["n_positive"] == cf["tp"] + cf["fn"]
        assert len(c["histogram"]["edges"]) == len(c["histogram"]["positive"]) + 1
        assert abs(c["roc_auc"] - rec["test_metrics"]["roc_auc"]) < 6e-4
        roc = c["roc"]
        assert roc[0][:2] == [0.0, 0.0] and roc[-1][:2] == [1.0, 1.0] and len(roc) <= 120
        assert all(a[0] <= b[0] and a[1] <= b[1] for a, b in zip(roc, roc[1:]))  # monotone curve
        # trapezoid AUC from the downsampled points stays close to the exact value
        auc = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(roc, roc[1:]))
        assert abs(auc - c["roc_auc"]) < 0.01
        assert sum(b["count"] for b in c["calibration"]) == c["n_test"]
        assert c["shap_global"] and all(r["label"] for r in c["shap_global"])
        assert [r["rank"] for r in c["shap_global"]] == sorted(r["rank"] for r in c["shap_global"])
    assert "SEQN" not in json.dumps(j)  # aggregates only


def test_model_visuals_reject_stale_asset(client, monkeypatch, tmp_path):
    from backend.api.v2 import router as router_mod

    other = tmp_path / "other_results.json"
    other.write_text('{"results": []}', encoding="utf-8")
    monkeypatch.setattr(router_mod, "_visuals_cache", {})
    monkeypatch.setattr(client.app.state.v2_registry, "results_path", other)
    r = client.get("/v2/model-visuals")
    assert r.status_code == 503 and "not available" in r.json()["detail"]


def test_model_visuals_ignore_line_endings(client, monkeypatch, tmp_path):
    """A results file checked out with CRLF (Windows) or LF (Linux) is the same file."""
    from backend.api.v2 import router as router_mod
    from backend.api.v2.registry import text_fingerprint

    raw = config.DEFAULT_RESULTS_JSON.read_bytes().replace(b"\r\n", b"\n")
    lf, crlf = tmp_path / "lf.json", tmp_path / "crlf.json"
    lf.write_bytes(raw)
    crlf.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert text_fingerprint(lf) == text_fingerprint(crlf)
    for path in (lf, crlf):
        monkeypatch.setattr(router_mod, "_visuals_cache", {})
        monkeypatch.setattr(client.app.state.v2_registry, "results_path", path)
        assert client.get("/v2/model-visuals").status_code == 200, path.name


def test_features_endpoint(client):
    a = client.get("/v2/features/A").json()
    b = client.get("/v2/features/b").json()
    assert len(a["fields"]) == 13 and len(b["fields"]) == 29
    req = {f["name"] for f in a["fields"] if f["required"]}
    assert req == {"age", "gender", "bmi"}
    bm = {f["name"]: f for f in b["fields"]}
    recs = {r["config_key"]: set(r["features"]) for r in json.loads(config.DEFAULT_RESULTS_JSON.read_text())["results"]}
    for name in ("mean_sbp", "hba1c", "physical_activity_level"):
        assert bm[name]["used_by"] == {d: name in recs[f"{d}_mode_b"] for d in ("cvd", "diabetes", "hypertension")}
    assert bm["mean_sbp"]["used_by"]["hypertension"] is False and bm["hba1c"]["used_by"]["diabetes"] is False
    assert bm["gender"]["allowed_values"] == ["male", "female"]
    assert bm["bmi"]["hard_bounds"] == {"min": 10, "max": 80}
    assert client.get("/v2/features/C").status_code == 422


def test_root_and_health_report_v2(client):
    for path in ("/", "/health"):
        r = client.get(path)
        assert r.status_code == 200 and r.json() == {"status": "ok", "version": "2.0"}


def test_openapi_contains_only_v2_routes(client):
    spec = client.get("/openapi.json").json()
    assert spec["info"]["title"] == "Hale API" and spec["info"]["version"] == "2.0"
    paths = set(spec["paths"])
    assert paths == {"/", "/health", "/v2/predict", "/v2/health", "/v2/model-metrics", "/v2/model-visuals", "/v2/features/{mode}",
                     "/v2/history", "/v2/history/{submission_id}", "/v2/wearable/summary", "/v2/parse-lab-report"}


def test_cors_allows_frontend_origin_only(client):
    ok = client.options("/v2/predict", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    bad = client.options("/v2/predict", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


# ------------------------------------------------------------------ hardening
@pytest.mark.parametrize("raw", [
    '{"mode":"A","inputs":{"age":NaN,"gender":"male","bmi":25}}',
    '{"mode":"A","inputs":{"age":40,"gender":"male","bmi":Infinity}}',
    '{"mode":"A","inputs":{"age":40,"gender":"male","bmi":-Infinity}}',
])
def test_nan_and_infinity_are_422_not_500(client, raw):
    r = client.post("/v2/predict", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code == 422, r.text
    assert all(set(d) == {"loc", "msg", "type"} for d in r.json()["detail"])


def test_validation_errors_do_not_echo_submitted_values(client):
    r = client.post("/v2/predict", json={"mode": "A", "inputs": {**A, "bmi": 3.14159, "hba1c": 9.87654}})
    assert r.status_code == 422
    assert "3.14159" not in r.text and "9.87654" not in r.text
    assert r.json()["detail"][0]["loc"][:3] == ["body", "A", "inputs"]


def test_security_headers_on_api_responses(client):
    for path in ("/v2/health", "/v2/features/A", "/does-not-exist"):
        h = client.get(path).headers
        assert h["x-content-type-options"] == "nosniff" and h["x-frame-options"] == "DENY"
        assert h["referrer-policy"] == "no-referrer" and h["cache-control"] == "no-store"
        assert "default-src 'none'" in h["content-security-policy"]
    assert "content-security-policy" not in client.get("/docs").headers  # Swagger UI needs its CDN assets


def test_cors_does_not_allow_credentials(client):
    r = client.options("/v2/predict", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-credentials") is None
    assert "PUT" not in r.headers["access-control-allow-methods"]


def test_oversized_body_is_413(client):
    big = json.dumps({"mode": "A", "inputs": A, "patient_name": "x" * 200_000})
    r = client.post("/v2/predict", content=big, headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and r.json()["error"] == "request_too_large"


def test_oversized_streamed_body_without_content_length_is_413():
    import asyncio

    from backend.api.v2.security import BodySizeLimitMiddleware

    async def app(scope, receive, send):
        while (await receive()).get("more_body"):
            pass
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    chunks = [{"type": "http.request", "body": b"x" * 600, "more_body": True} for _ in range(3)]
    sent = []

    async def receive():
        return chunks.pop(0)

    async def send(msg):
        sent.append(msg)

    asyncio.run(BodySizeLimitMiddleware(app, max_bytes=1000)({"type": "http", "headers": []}, receive, send))
    assert sent[0]["status"] == 413


def test_rate_limiter_window():
    from backend.api.v2.security import RateLimiter

    now = [0.0]
    rl = RateLimiter(3, window_seconds=60, clock=lambda: now[0])
    assert [rl.check("a") for _ in range(3)] == [None, None, None]
    assert rl.check("a") == pytest.approx(60)  # 4th within the window is refused
    assert rl.check("b") is None  # per-client
    now[0] = 60.0
    assert rl.check("a") is None  # window slid
    assert RateLimiter(0).check("a") is None  # 0 disables


def test_predict_is_rate_limited_per_client(monkeypatch, preserve_v2_state):
    from backend.api import main

    monkeypatch.setenv("PREDICT_RATE_LIMIT_PER_MINUTE", "2")
    main.app.middleware_stack = None  # rebuild the stack so the middleware re-reads the limit
    try:
        with TestClient(main.app) as c:
            body = {"mode": "A", "inputs": A, "include_explanation": False, "save_to_history": False}
            codes = [c.post("/v2/predict", json=body).status_code for _ in range(3)]
            assert codes == [200, 200, 429]
            r = c.post("/v2/predict", json=body)
            assert r.json()["error"] == "rate_limited" and int(r.headers["retry-after"]) >= 1
            assert c.get("/v2/health").status_code == 200  # only predict is limited
    finally:
        monkeypatch.setenv("PREDICT_RATE_LIMIT_PER_MINUTE", "0")
        main.app.middleware_stack = None


def test_docs_disabled_in_production(monkeypatch):
    from backend.api import main

    monkeypatch.setenv("APP_ENV", "production")
    assert main.docs_enabled() is False
    monkeypatch.setenv("APP_ENV", "development")
    assert main.docs_enabled() is True


def test_explanation_unavailable_reason_is_generic(registry, monkeypatch):
    import dataclasses

    from backend.api.v2 import service
    from backend.api.v2.preprocessing import encode_inputs
    from backend.api.v2.schemas import ModeAInputs

    b = dataclasses.replace(registry.get("cvd", "A"), explainer=None, explanation_error="FileNotFoundError: C:\\secret\\path")
    res = service.disease_result(b, encode_inputs(ModeAInputs(**A)), include_explanation=True)
    assert res.explanation is None and "secret" not in res.explanation_unavailable_reason
