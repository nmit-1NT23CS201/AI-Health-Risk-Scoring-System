"""Local, in-memory lab-report parser for Mode B biomarkers.

Privacy: the uploaded PDF is only ever held as bytes in memory (``BytesIO``); it is never written to
disk and never sent anywhere. Text is extracted with ``pypdf`` and matched with regular expressions.

Extracted numbers are checked against the same hard plausibility bounds the API enforces for Mode B
(``ModeBInputs``) after normalising common SI units (mmol/L, umol/L, g/L, lakh/cumm) to the
conventional units the models were trained on. Nothing here changes model behaviour: the result only
pre-fills form fields, which the user reviews before any estimate is made.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO

import annotated_types
from pypdf import PdfReader

from backend.api.v2.preprocessing import FEATURE_SPECS
from backend.api.v2.schemas import ModeBInputs

MAX_PDF_BYTES = 5 * 1024 * 1024
MAX_PAGES = 30

LAB_FEATURES = [
    "hba1c", "fasting_glucose", "total_cholesterol", "hdl_cholesterol", "triglycerides", "ldl_cholesterol",
    "serum_creatinine", "blood_urea_nitrogen", "serum_uric_acid", "alt_enzyme", "ast_enzyme", "hemoglobin",
    "wbc_count", "platelet_count", "rdw", "serum_albumin",
]

# (?<![A-Za-z/\-]) stops "VLDL", "non-HDL", "Cholesterol/HDL" from matching HDL/LDL.
_NOT_AFTER = r"(?<![A-Za-z/\-])"
ALIASES: dict[str, list[str]] = {
    "hba1c": [r"hb\s*a1c", r"glyc(?:at|osylat)ed\s+h(?:a)?emoglobin", r"\ba1c\b"],
    "fasting_glucose": [
        r"fasting\s+(?:blood\s+|plasma\s+)?(?:sugar|glucose)", r"glucose\s*[-,(:]?\s*fasting", r"\bFBS\b", r"\bFBG\b",
        r"\bFPG\b", r"\bFBG\b",
    ],
    "total_cholesterol": [r"total\s+cholesterol", r"cholesterol\s*[-,:(]?\s*total", r"\bTC\b", r"^\s*cholesterol\b"],
    "hdl_cholesterol": [_NOT_AFTER + r"HDL(?:\s*[-]?\s*C(?:holesterol)?)?\b", r"h\.?d\.?l\.?\s+cholesterol"],
    "ldl_cholesterol": [_NOT_AFTER + r"LDL(?:\s*[-]?\s*C(?:holesterol)?)?\b", r"l\.?d\.?l\.?\s+cholesterol"],
    "triglycerides": [r"triglycerides?", r"\bTG\b", r"\bTRIG\b"],
    "serum_creatinine": [r"(?:serum\s+)?creatinine"],
    "blood_urea_nitrogen": [r"blood\s+urea\s+nitrogen", r"\bBUN\b", r"blood\s+urea\b", r"^\s*urea\b"],
    "serum_uric_acid": [r"(?:serum\s+)?uric\s+acid"],
    "alt_enzyme": [r"\bALT\b", r"\bSGPT\b", r"alanine\s+(?:amino)?transaminase", r"alanine\s+aminotransferase"],
    "ast_enzyme": [r"\bAST\b", r"\bSGOT\b", r"aspartate\s+(?:amino)?transaminase", r"aspartate\s+aminotransferase"],
    "hemoglobin": [r"h(?:a)?emoglobin", r"\bHb\b", r"\bHGB\b"],
    "wbc_count": [r"total\s+leuk(?:o)?cyte\s+count", r"\bTLC\b", r"\bWBC\b", r"white\s+blood\s+cells?(?:\s+count)?",
                  r"leuk(?:o)?cyte\s+count"],
    "platelet_count": [r"platelet\s+count", r"platelets?", r"\bPLT\b"],
    "rdw": [r"\bRDW(?:[-\s]*CV)?\b", r"red\s+cell\s+distribution\s+width"],
    "serum_albumin": [r"(?:serum\s+)?albumin\b"],
}

# Lines containing any of these words are skipped for the given feature (ratios, other analytes, urine tests...).
EXCLUDE: dict[str, str] = {
    "total_cholesterol": r"ratio|hdl|ldl|vldl|non[-\s]?hdl",
    "hdl_cholesterol": r"ratio|non[-\s]?hdl",
    "ldl_cholesterol": r"ratio|vldl",
    "triglycerides": r"ratio",
    "serum_creatinine": r"clearance|urine|ratio|egfr|e-gfr|gfr",
    "blood_urea_nitrogen": r"urine|creatinine|ratio",
    "serum_uric_acid": r"urine",
    "alt_enzyme": r"ratio",
    "ast_enzyme": r"ratio",
    "hemoglobin": r"glyc|a1c|mean|\bMCH|mchc|corpuscular",
    "hba1c": r"estimated\s+average|eag",
    "platelet_count": r"mean\s+platelet|\bMPV\b|\bPDW\b|distribution|crit|large\s+cell|p-lcr|ratio",
    "rdw": r"\bSD\b|\bRDW-SD",
    "serum_albumin": r"globulin|ratio|a\s*/\s*g|urine|micro|creatinine",
    "wbc_count": r"differential|neutro|lympho|mono|eosino|baso|%",
    "fasting_glucose": r"post\s*prandial|\bPP\b|random|\bPPBS\b|\bRBS\b|tolerance",
}

_NUM = r"(?<![\d.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_UNIT_RE = re.compile(
    r"(mmol\s*/\s*mol|mmol\s*/\s*l|umol\s*/\s*l|µmol\s*/\s*l|μmol\s*/\s*l|mg\s*/\s*dl|g\s*/\s*dl|g\s*/\s*l|u\s*/\s*l|iu\s*/\s*l|"
    r"lakhs?\s*/\s*(?:cumm|cu\s*mm|mm3|µl|ul)|lakhs?|10\s*\^?\s*3\s*/\s*(?:µl|ul|l)|x\s*10\s*\^?\s*3|"
    r"thou(?:sand)?\s*/\s*(?:µl|ul|cumm)|/\s*(?:cumm|cu\s*mm|mm3|µl|ul)|%)",
    re.IGNORECASE,
)


@dataclass
class ParseResult:
    extracted: dict[str, float]
    converted: dict[str, str]
    rejected: list[str]
    text_found: bool

    @property
    def matched_count(self) -> int:
        return len(self.extracted)


# ------------------------------------------------------------------ bounds from the API schema
def _bounds() -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for name in LAB_FEATURES:
        lo = hi = None
        for m in ModeBInputs.model_fields[name].metadata:
            if isinstance(m, annotated_types.Ge):
                lo = float(m.ge)
            elif isinstance(m, annotated_types.Le):
                hi = float(m.le)
        out[name] = (lo if lo is not None else float("-inf"), hi if hi is not None else float("inf"))
    return out


BOUNDS = _bounds()


# ------------------------------------------------------------------ unit normalisation
def _norm_unit(u: str | None) -> str:
    return re.sub(r"\s+", "", (u or "").lower()).replace("µ", "u").replace("μ", "u")


def _convert(feature: str, value: float, unit: str, alias_text: str) -> tuple[float, str | None]:
    """Return (value in model units, note describing a conversion or None)."""
    u = _norm_unit(unit)
    if feature == "hba1c":
        if "mmol/mol" in u or value > 20:
            return round(value / 10.929 + 2.15, 2), "from mmol/mol (IFCC)"
    elif feature == "fasting_glucose":
        if "mmol/l" in u or (not u and value < 25):
            return round(value * 18.016, 1), "from mmol/L"
    elif feature in ("total_cholesterol", "hdl_cholesterol", "ldl_cholesterol"):
        if "mmol/l" in u or (not u and value < 15):
            return round(value * 38.67, 1), "from mmol/L"
    elif feature == "triglycerides":
        if "mmol/l" in u or (not u and value < 12):
            return round(value * 88.57, 1), "from mmol/L"
    elif feature == "serum_creatinine":
        if "umol/l" in u or value > 20:
            return round(value / 88.4, 2), "from umol/L"
    elif feature == "blood_urea_nitrogen":
        if "mmol/l" in u:
            return round(value * 2.801, 1), "from urea mmol/L"
        if re.search(r"blood\s+urea\b(?!\s+nitrogen)|^\s*urea\b", alias_text, re.IGNORECASE):
            return round(value * 0.4667, 1), "urea (mg/dL) converted to BUN"
    elif feature == "serum_uric_acid":
        if "umol/l" in u or value > 25:
            return round(value / 59.48, 2), "from umol/L"
    elif feature in ("serum_albumin", "hemoglobin"):
        if u == "g/l" or value > 30:
            return round(value / 10, 2), "from g/L"
    elif feature == "wbc_count":
        if "lakh" in u:
            return round(value * 100, 2), "from lakh/cumm"
        if value > 100:  # e.g. 7,500 /cumm
            return round(value / 1000, 2), "from cells/uL"
    elif feature == "platelet_count":
        if "lakh" in u or (not u and value < 10):
            return round(value * 100, 1), "from lakh/cumm"
        if value > 1500:  # e.g. 250,000 /cumm
            return round(value / 1000, 1), "from cells/uL"
    return round(value, 3), None


# ------------------------------------------------------------------ text -> values
def _clean_number(s: str) -> float:
    return float(s.replace(",", ""))


def _first_value(rest: str) -> tuple[float, str] | None:
    """First plain number in `rest` (parenthesised text ignored for the number, kept for the unit)."""
    stripped = re.sub(r"\([^)]*\)", " ", rest)
    m = re.search(_NUM, stripped)
    if not m:
        return None
    before = stripped[: m.start()].rstrip()
    if before.endswith(("<", ">", "≤", "≥")):  # "<5.0" is a bound, not a result
        return None
    unit_m = _UNIT_RE.search(rest)
    return _clean_number(m.group(1)), (unit_m.group(1) if unit_m else "")


def parse_lab_text(text: str) -> ParseResult:
    found: dict[str, float] = {}
    converted: dict[str, str] = {}
    rejected: list[str] = []
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for feature in LAB_FEATURES:
        if feature in found:
            continue
        excl = EXCLUDE.get(feature)
        patterns = [re.compile(p, re.IGNORECASE) for p in ALIASES[feature]]
        for line in lines:
            if excl and re.search(excl, line, re.IGNORECASE):
                continue
            hit = None
            for pat in patterns:
                m = pat.search(line)
                if m and (hit is None or m.start() < hit.start()):
                    hit = m
            if not hit:
                continue
            got = _first_value(line[hit.end():])
            if not got:
                continue
            value, unit = got
            value, note = _convert(feature, value, unit, line[: hit.end()])
            lo, hi = BOUNDS[feature]
            if not (lo <= value <= hi):
                if feature not in rejected:
                    rejected.append(feature)
                continue
            found[feature] = value
            if note:
                converted[feature] = note
            break
    return ParseResult(found, converted, rejected, text_found=bool(lines))


# ------------------------------------------------------------------ PDF -> text (in memory only)
class PdfReadError(Exception):
    """The file could not be read as a PDF (corrupt, or encrypted with a password)."""


def extract_pdf_text(data: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PdfReadError("This PDF is password protected.")
        parts = []
        for page in reader.pages[:MAX_PAGES]:
            parts.append(page.extract_text() or "")
        return "\n".join(parts)
    except PdfReadError:
        raise
    except Exception as exc:  # corrupt / unsupported structure
        raise PdfReadError("This file could not be read as a PDF.") from exc


def _label(name: str) -> str:
    return FEATURE_SPECS[name].label


def parse_lab_report(data: bytes) -> dict:
    """Bytes of a PDF -> {"extracted", "matched_count", "converted", "unmatched_note"}."""
    text = extract_pdf_text(data)
    if not text.strip():
        return {
            "extracted": {}, "matched_count": 0, "converted": {},
            "unmatched_note": "No selectable text was found in this PDF (it may be a scanned image). "
                              "Please enter the values manually.",
        }
    res = parse_lab_text(text)
    missing = [_label(f) for f in LAB_FEATURES if f not in res.extracted and f not in res.rejected]
    notes = []
    if res.matched_count == 0:
        notes.append("No matching laboratory values were recognised in this report.")
    elif missing:
        notes.append("Not found in the report: " + ", ".join(missing) + ".")
    if res.rejected:
        notes.append("Ignored because the value looked implausible: " + ", ".join(_label(f) for f in res.rejected) + ".")
    return {
        "extracted": res.extracted,
        "matched_count": res.matched_count,
        "converted": res.converted,
        "unmatched_note": " ".join(notes) or None,
    }
