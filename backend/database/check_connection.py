"""Check that the history database (Neon / PostgreSQL, or the SQLite fallback) is reachable and usable.

USAGE (from the repository root):
    python -m backend.database.check_connection

Reads DATABASE_URL from the environment or the git-ignored .env, then:
  1. describes the target WITHOUT printing the user name or password;
  2. connects (DB_CONNECT_TIMEOUT applies) and reports the server version and round-trip time;
  3. creates / upgrades the v2_assessments table (idempotent, the same call the API makes at startup);
  4. writes, reads back and deletes one throw-away row under a random client id.

Exit code 0 when every step passes, 1 otherwise. Safe to run against production: it never touches
rows that belong to real clients.
"""

from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

from backend.database import database as db  # noqa: E402  (after load_dotenv)


def describe(url: str) -> dict[str, str]:
    """Non-secret facts about a connection string (never the user name or password)."""
    if not url:
        return {"backend": "sqlite", "location": str(db.DB_PATH)}
    u = urlsplit(url)
    host = u.hostname or ""
    params = parse_qs(u.query)
    return {
        "backend": "postgresql" if u.scheme in ("postgres", "postgresql") else f"unsupported scheme '{u.scheme}'",
        "host": host,
        "provider": "Neon" if host.endswith(".neon.tech") else "other",
        "pooled": "yes" if "-pooler." in host else "no",
        "database": u.path.lstrip("/") or "(default)",
        "sslmode": params.get("sslmode", ["(not set)"])[0],
    }


def _row(submission_id: str) -> dict:
    return {
        "submission_id": submission_id, "created_at": "2000-01-01T00:00:00+00:00", "disease": "cvd", "mode": "A",
        "config_key": "cvd_mode_a", "inputs_json": "{}", "model_input_json": "{}", "probability": 0.1,
        "threshold": 0.09, "predicted_positive": 1, "imputed_json": "[]", "model_version": "connection-check",
        "artifact_sha256": "0" * 64, "schema_version": db.V2_SCHEMA_VERSION, "patient_name": None,
    }


def main() -> int:
    url = db._database_url()
    info = describe(url)
    print("Target:", ", ".join(f"{k}={v}" for k, v in info.items()))
    if info["backend"].startswith("unsupported"):
        print("FAIL  DATABASE_URL must start with postgresql:// (or be empty for local SQLite).")
        return 1
    if info["backend"] == "postgresql" and info["sslmode"] != "require":
        print("WARN  add ?sslmode=require to the connection string (Neon requires TLS).")

    try:
        t0 = time.perf_counter()
        with db.get_connection() as conn:
            if info["backend"] == "postgresql":
                version = conn.execute("SHOW server_version").fetchone()
                version = version["server_version"] if isinstance(version, dict) else version[0]
            else:
                version = conn.execute("SELECT sqlite_version()").fetchone()[0]
        print(f"OK    connected ({(time.perf_counter() - t0) * 1000:.0f} ms), server version {version}")

        db.create_v2_tables()
        print("OK    table v2_assessments ready")

        client, sub = f"conncheck-{uuid.uuid4().hex[:12]}", str(uuid.uuid4())
        t0 = time.perf_counter()
        db.save_v2_submission(client, [_row(sub)])
        rows = db.get_v2_submission(client, sub)
        deleted = db.delete_v2_submission(client, sub)
        if len(rows) != 1 or deleted != 1:
            print(f"FAIL  write/read/delete round trip returned rows={len(rows)} deleted={deleted}")
            return 1
        print(f"OK    write / read / delete round trip ({(time.perf_counter() - t0) * 1000:.0f} ms)")
    except db.DB_ERRORS as exc:
        # The exception type and SQLSTATE are enough to diagnose; messages can echo connection details.
        code = getattr(getattr(exc, "diag", None), "sqlstate", None)
        print(f"FAIL  {type(exc).__name__}" + (f" (SQLSTATE {code})" if code else ""))
        print("      Check the connection string, that the Neon project is not suspended, and your network.")
        return 1

    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
