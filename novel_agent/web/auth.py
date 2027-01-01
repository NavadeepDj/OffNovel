from __future__ import annotations

import hashlib
import hmac
import time

SESSION_COOKIE_NAME = "novel_agent_session"
SESSION_MAX_AGE_SECONDS = 30 * 24 * 60 * 60


def create_session_token(secret: str, issued_at: int | None = None) -> str:
    """Create an HMAC-SHA256 signed session token stamped with an issue timestamp."""
    ts = str(issued_at if issued_at is not None else int(time.time()))
    sig = hmac.new(secret.encode("utf-8"), ts.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{ts}.{sig}"


def verify_session_token(token: str | None, secret: str) -> bool:
    """Verify a signed session token's signature and 30-day validity window."""
    if not token or "." not in token:
        return False
    ts_str, provided_sig = token.split(".", 1)
    if not ts_str.isdigit():
        return False
    age = int(time.time()) - int(ts_str)
    if age < 0 or age > SESSION_MAX_AGE_SECONDS:
        return False
    expected_sig = hmac.new(secret.encode("utf-8"), ts_str.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(provided_sig, expected_sig)
