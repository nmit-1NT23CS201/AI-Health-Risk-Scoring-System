"""The database check script must never reveal credentials."""

from backend.database.check_connection import describe


def test_describe_neon_url_hides_credentials():
    url = "postgresql://hale_user:s3cret-pass@ep-cool-name-123456-pooler.ap-southeast-1.aws.neon.tech/neondb?sslmode=require"
    info = describe(url)
    text = " ".join(info.values())
    assert "hale_user" not in text and "s3cret-pass" not in text
    assert info["provider"] == "Neon" and info["pooled"] == "yes"
    assert info["database"] == "neondb" and info["sslmode"] == "require"


def test_describe_flags_missing_sslmode_and_bad_scheme():
    assert describe("postgresql://u:p@db.example.com/app")["sslmode"] == "(not set)"
    assert describe("mysql://u:p@db.example.com/app")["backend"].startswith("unsupported")
    assert describe("")["backend"] == "sqlite"
