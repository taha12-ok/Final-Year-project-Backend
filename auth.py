"""
auth.py — JWT + bcrypt + auth dependencies
==========================================
Security:
  - bcrypt password hashing (passlib)
  - JWT tokens (7-day expiry) — HS256, secret from env (REQUIRED)
  - get_current_user dependency (Bearer token)
  - require_admin — credentials only from env (ADMIN_USERNAME / ADMIN_PASSWORD);
    admin login is disabled if they are missing or weak. No defaults.
  - Admin tokens are signed with a separate key and audience, so a user token
    can never be used as an admin token.
  - login rate limit helper (5 fails / 15 min per ip+email)

Known limitation: failed-login counters live in process memory, so they reset
when the server restarts and are not shared between workers. Fine for a
single-worker deployment (Back4App free tier); a shared store such as Redis or
a DB table would be needed for multi-instance deployments.
"""
import hashlib
import hmac
import os
import time
from datetime import datetime, timedelta, timezone

from fastapi import Depends, Header, HTTPException, Request
from passlib.context import CryptContext
import jwt  # pyjwt

from database import get_db, User
from sqlalchemy.orm import Session

# Values that were committed to the public repo at some point — never accept them.
_KNOWN_LEAKED_SECRETS = {"medai-fyp-secret-change-in-production-2026"}
_WEAK_ADMIN_PASSWORDS = {"admin", "admin123", "password", "12345678", "medai123"}

SECRET_KEY = os.getenv("JWT_SECRET", "").strip()
if len(SECRET_KEY) < 32 or SECRET_KEY in _KNOWN_LEAKED_SECRETS:
    raise RuntimeError(
        "JWT_SECRET env var is missing, too short (< 32 chars) or a known leaked value. "
        "Generate one with:  python -c \"import secrets; print(secrets.token_urlsafe(48))\"  "
        "and set it in the hosting dashboard (Back4App → Environment Variables)."
    )
ALGORITHM = "HS256"
TOKEN_EXPIRE_DAYS = 7

# Admin tokens: separate signing key derived from JWT_SECRET (or ADMIN_JWT_SECRET)
ADMIN_TOKEN_AUDIENCE = "medai-admin"
ADMIN_SECRET_KEY = os.getenv("ADMIN_JWT_SECRET", "").strip() or hmac.new(
    SECRET_KEY.encode(), b"medai-admin-token-v1", hashlib.sha256
).hexdigest()

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "").strip()
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")
ADMIN_ENABLED = bool(
    ADMIN_USERNAME and len(ADMIN_PASSWORD) >= 12
    and ADMIN_PASSWORD.lower() not in _WEAK_ADMIN_PASSWORDS
)
if not ADMIN_ENABLED:
    print("[security] Admin panel DISABLED — set ADMIN_USERNAME and a strong "
          "ADMIN_PASSWORD (12+ chars) to enable it.")

# How many reverse proxies sit in front of the app (Back4App/Render: 1).
# The real client IP is the entry that the outermost trusted proxy appended,
# i.e. the N-th from the RIGHT of X-Forwarded-For. Entries further left are
# client-supplied and can be spoofed, so they are ignored. Set 0 when the app
# is exposed directly (local dev) to use the socket address.
TRUSTED_PROXY_HOPS = max(0, int(os.getenv("TRUSTED_PROXY_HOPS", "1")))

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

_login_fails: dict[tuple, list] = {}
MAX_LOGIN_FAILS = 5
LOGIN_WINDOW_S = 15 * 60


def hash_password(pw: str) -> str:
    return pwd_context.hash(pw)


def verify_password(pw: str, hashed: str) -> bool:
    try:
        return pwd_context.verify(pw, hashed)
    except Exception:
        return False


def create_token(user_id: int, email: str) -> str:
    payload = {
        "sub": str(user_id),
        "email": email,
        "exp": datetime.now(timezone.utc) + timedelta(days=TOKEN_EXPIRE_DAYS),
        "iat": datetime.now(timezone.utc),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> dict | None:
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except Exception:
        return None


def register_login_fail(ip: str, email: str) -> bool:
    key = (ip, email.lower())
    now = time.time()
    fails = [t for t in _login_fails.get(key, []) if now - t < LOGIN_WINDOW_S]
    if len(fails) >= MAX_LOGIN_FAILS:
        _login_fails[key] = fails
        return False
    _login_fails[key] = fails
    return True


def record_login_fail(ip: str, email: str):
    _login_fails.setdefault((ip, email.lower()), []).append(time.time())


def clear_login_fails(ip: str, email: str):
    _login_fails.pop((ip, email.lower()), None)


def client_ip_from(xff: str | None, socket_ip: str | None) -> str:
    """Real client IP given the X-Forwarded-For header and the socket peer."""
    if TRUSTED_PROXY_HOPS and xff:
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        if len(parts) >= TRUSTED_PROXY_HOPS:
            return parts[-TRUSTED_PROXY_HOPS]
    return socket_ip or "unknown"


def get_client_ip(request) -> str:
    return client_ip_from(
        request.headers.get("x-forwarded-for"),
        request.client.host if request.client else None,
    )


def get_current_user(
    request: Request = None,
    db: Session | None = Depends(get_db),
    authorization: str = Header(default=""),
) -> User:
    if db is None:
        raise HTTPException(503, "Database not configured — set DATABASE_URL env.")

    token = ""
    if authorization.startswith("Bearer "):
        token = authorization[7:]
    elif request is not None:
        token = request.cookies.get("medai_token", "")

    payload = decode_token(token)
    if not payload:
        raise HTTPException(401, "Session expired or invalid — please log in again.")

    user = db.query(User).filter(User.id == int(payload.get("sub", 0))).first()
    if not user or not user.is_active:
        raise HTTPException(401, "Account not found or deactivated.")
    return user


def require_admin(username: str = "", password: str = "") -> bool:
    if not ADMIN_ENABLED:
        return False
    # constant-time comparison
    u_ok = hmac.compare_digest(username.encode(), ADMIN_USERNAME.encode())
    p_ok = hmac.compare_digest(password.encode(), ADMIN_PASSWORD.encode())
    return u_ok and p_ok


def create_admin_token() -> str:
    payload = {
        "role": "admin",
        "aud": ADMIN_TOKEN_AUDIENCE,
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) + timedelta(hours=1),
    }
    return jwt.encode(payload, ADMIN_SECRET_KEY, algorithm=ALGORITHM)


def decode_admin_token(token: str) -> dict | None:
    try:
        payload = jwt.decode(token, ADMIN_SECRET_KEY, algorithms=[ALGORITHM],
                             audience=ADMIN_TOKEN_AUDIENCE)
    except Exception:
        return None
    return payload if payload.get("role") == "admin" else None
