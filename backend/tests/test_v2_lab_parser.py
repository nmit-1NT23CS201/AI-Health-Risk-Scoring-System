from __future__ import annotations

import pytest

from backend.api.v2 import lab_parser
from backend.api.v2.lab_parser import LAB_FEATURES, parse_lab_text

SAMPLE_INDIAN = """
PATHOLOGY REPORT - Patient: Test
HbA1c (Glycated Hemoglobin)      5.8   %      4.0 - 5.6
Fasting Blood Sugar (FBS)        102   mg/dL  70 - 100
Post Prandial Blood Sugar        150   mg/dL
Total Cholesterol                212   mg/dL  < 200
HDL Cholesterol                  41    mg/dL  > 40
LDL Cholesterol (Calculated)     138   mg/dL  < 100
VLDL Cholesterol                 33    mg/dL
Triglycerides                    165   mg/dL  < 150
Total Cholesterol / HDL Ratio    5.2
SGPT (ALT)                       38    U/L
SGOT (AST)                       29    U/L
Serum Albumin                    4.3   g/dL
Albumin / Globulin Ratio         1.4
Serum Creatinine                 0.92  mg/dL
Blood Urea Nitrogen (BUN)        14    mg/dL
Uric Acid                        6.1   mg/dL
Haemoglobin (Hb)                 14.1  g/dL
Total Leukocyte Count (TLC)      7500  /cumm
Platelet Count                   2.6   Lakh/cumm
RDW-CV                           13.4  %
RDW-SD                           42    fL
Mean Platelet Volume             9.8   fL
"""


def test_extracts_all_sixteen_with_indian_aliases():
    r = parse_lab_text(SAMPLE_INDIAN)
    assert set(r.extracted) == set(LAB_FEATURES)
    e = r.extracted
    assert e["hba1c"] == 5.8 and e["fasting_glucose"] == 102
    assert e["total_cholesterol"] == 212 and e["hdl_cholesterol"] == 41 and e["ldl_cholesterol"] == 138
    assert e["triglycerides"] == 165
    assert e["alt_enzyme"] == 38 and e["ast_enzyme"] == 29  # SGPT / SGOT
    assert e["serum_albumin"] == 4.3 and e["serum_creatinine"] == 0.92 and e["blood_urea_nitrogen"] == 14
    assert e["serum_uric_acid"] == 6.1 and e["hemoglobin"] == 14.1
    assert e["wbc_count"] == 7.5 and e["platelet_count"] == 260 and e["rdw"] == 13.4
    assert r.converted["wbc_count"] == "from cells/uL" and r.converted["platelet_count"] == "from lakh/cumm"


def test_hemoglobin_is_not_confused_with_hba1c_and_ratios_are_ignored():
    r = parse_lab_text("Glycated Hemoglobin 6.1 %\nTotal Cholesterol / HDL Ratio 4.2\nAST/ALT Ratio 1.1\n")
    assert r.extracted == {"hba1c": 6.1}


def test_vldl_and_non_hdl_do_not_match_ldl_hdl():
    r = parse_lab_text("VLDL Cholesterol 30 mg/dL\nNon-HDL Cholesterol 150 mg/dL\n")
    assert "ldl_cholesterol" not in r.extracted and "hdl_cholesterol" not in r.extracted


def test_random_and_postprandial_glucose_are_not_fasting():
    r = parse_lab_text("Random Blood Sugar 180 mg/dL\nPost Prandial Blood Sugar 190 mg/dL\nGlucose 99 mg/dL\n")
    assert "fasting_glucose" not in r.extracted
    assert parse_lab_text("Fasting Plasma Glucose 91 mg/dL").extracted["fasting_glucose"] == 91
    assert parse_lab_text("Glucose - Fasting 88 mg/dL").extracted["fasting_glucose"] == 88


def test_si_unit_conversions():
    text = """HbA1c 42 mmol/mol
Fasting Glucose 5.5 mmol/L
Total Cholesterol 5.2 mmol/L
HDL Cholesterol 1.2 mmol/L
LDL Cholesterol 3.1 mmol/L
Triglycerides 1.7 mmol/L
Creatinine 80 umol/L
Uric Acid 360 umol/L
Albumin 43 g/L
Hemoglobin 135 g/L
Platelets 250000 /cumm
"""
    e = parse_lab_text(text).extracted
    assert e["hba1c"] == pytest.approx(6.0, abs=0.05)
    assert e["fasting_glucose"] == pytest.approx(99.1, abs=0.2)
    assert e["total_cholesterol"] == pytest.approx(201.1, abs=0.3)
    assert e["hdl_cholesterol"] == pytest.approx(46.4, abs=0.2)
    assert e["ldl_cholesterol"] == pytest.approx(119.9, abs=0.3)
    assert e["triglycerides"] == pytest.approx(150.6, abs=0.3)
    assert e["serum_creatinine"] == pytest.approx(0.905, abs=0.01)
    assert e["serum_uric_acid"] == pytest.approx(6.05, abs=0.05)
    assert e["serum_albumin"] == 4.3 and e["hemoglobin"] == 13.5 and e["platelet_count"] == 250


def test_blood_urea_is_converted_to_bun_but_bun_is_not():
    assert parse_lab_text("Blood Urea 30 mg/dL").extracted["blood_urea_nitrogen"] == pytest.approx(14.0, abs=0.1)
    assert parse_lab_text("Blood Urea Nitrogen 14 mg/dL").extracted["blood_urea_nitrogen"] == 14


def test_implausible_values_are_rejected_and_reported():
    r = parse_lab_text("Hemoglobin 2.0 g/dL\nSerum Albumin 4.2 g/dL\nSGPT 5000 U/L\n")
    assert "hemoglobin" not in r.extracted and "alt_enzyme" not in r.extracted
    assert set(r.rejected) == {"hemoglobin", "alt_enzyme"} and r.extracted == {"serum_albumin": 4.2}


def test_values_with_inequality_signs_are_skipped():
    assert parse_lab_text("Triglycerides < 10 mg/dL").extracted == {}


def test_bounds_come_from_the_api_schema():
    from backend.api.v2.schemas import ModeBInputs

    assert lab_parser.BOUNDS["hba1c"] == (3.0, 20.0)
    for f in LAB_FEATURES:
        assert f in ModeBInputs.model_fields


# ------------------------------------------------------------------ PDF handling
def make_pdf(lines: list[str]) -> bytes:
    """Minimal single-page text PDF (no extra libraries)."""
    esc = lambda s: s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = "BT /F1 10 Tf 40 800 Td 13 TL " + " ".join(f"({esc(l)}) Tj T*" for l in lines) + " ET"
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 5 0 R /Resources << /Font << /F1 4 0 R >> >> >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def blank_pdf() -> bytes:
    return make_pdf([])


def test_pdf_text_is_extracted_and_parsed():
    res = lab_parser.parse_lab_report(make_pdf(["HbA1c 5.9 %", "Total Cholesterol 205 mg/dL", "SGPT 31 U/L"]))
    assert res["extracted"] == {"hba1c": 5.9, "total_cholesterol": 205, "alt_enzyme": 31}
    assert res["matched_count"] == 3 and "Not found" in res["unmatched_note"]


def test_pdf_without_matches_and_pdf_without_text():
    none = lab_parser.parse_lab_report(make_pdf(["Dear patient, thank you for visiting."]))
    assert none["matched_count"] == 0 and "No matching" in none["unmatched_note"]
    scanned = lab_parser.parse_lab_report(blank_pdf())
    assert scanned["matched_count"] == 0 and "scanned" in scanned["unmatched_note"]


def test_corrupt_pdf_raises_read_error():
    with pytest.raises(lab_parser.PdfReadError):
        lab_parser.extract_pdf_text(b"%PDF-1.4\nthis is not really a pdf")


# ------------------------------------------------------------------ HTTP endpoint
def _post(client, content, ctype="application/pdf", **kw):
    return client.post("/v2/parse-lab-report", content=content, headers={"Content-Type": ctype}, **kw)


def test_endpoint_parses_pdf(client):
    r = _post(client, make_pdf(["Fasting Blood Sugar 99 mg/dL", "SGOT 27 U/L", "Platelet Count 2.4 Lakh/cumm"]))
    assert r.status_code == 200
    body = r.json()
    assert body["matched_count"] == 3
    assert body["extracted"] == {"fasting_glucose": 99, "ast_enzyme": 27, "platelet_count": 240}
    assert body["converted"] == {"platelet_count": "from lakh/cumm"}


def test_endpoint_rejects_non_pdf(client):
    assert _post(client, b"hello world, not a pdf").status_code == 415
    assert _post(client, b"\x89PNG\r\n\x1a\n" + b"0" * 50, ctype="image/png").status_code == 415
    assert _post(client, b"<html></html>", ctype="text/html").status_code == 415


def test_endpoint_size_limit(client):
    big = b"%PDF-1.4\n" + b"0" * (lab_parser.MAX_PDF_BYTES + 10)
    assert _post(client, big).status_code == 413


def test_endpoint_empty_and_corrupt(client):
    r = _post(client, blank_pdf())
    assert r.status_code == 200 and r.json()["matched_count"] == 0 and "scanned" in r.json()["unmatched_note"]
    bad = _post(client, b"%PDF-1.4\ngarbage garbage garbage")
    assert bad.status_code == 422


def test_endpoint_never_writes_to_disk(client, monkeypatch):
    """No temp file may be created while parsing (privacy: in-memory only)."""
    import tempfile

    def boom(*a, **k):
        raise AssertionError("temporary file created")

    for name in ("NamedTemporaryFile", "TemporaryFile", "SpooledTemporaryFile", "mkstemp"):
        monkeypatch.setattr(tempfile, name, boom)
    assert _post(client, make_pdf(["Uric Acid 5.5 mg/dL"])).json()["extracted"] == {"serum_uric_acid": 5.5}


def test_endpoint_works_without_model_registry(client):
    """The parser has no dependency on the model registry."""
    from fastapi.testclient import TestClient
    from backend.api.main import app

    assert hasattr(app.state, "v2_registry")
    assert _post(client, make_pdf(["RDW 13.1 %"])).status_code == 200
