import importlib

import pytest

import auth


def test_client_ip_uses_proxy_appended_entry():
    # client spoofs "1.2.3.4"; Back4App's proxy appends the real IP last
    assert auth.client_ip_from("1.2.3.4, 9.9.9.9", "10.0.0.1") == "9.9.9.9"
    assert auth.client_ip_from(None, "10.0.0.1") == "10.0.0.1"
    assert auth.client_ip_from("", None) == "unknown"


def test_admin_token_is_not_a_user_token():
    admin = auth.create_admin_token()
    assert auth.decode_admin_token(admin)["role"] == "admin"
    # A normal user token must never pass the admin check
    user_tok = auth.create_token(1, "a@b.com")
    assert auth.decode_admin_token(user_tok) is None
    # And a token signed with the user key that claims role=admin is rejected
    import jwt
    forged = jwt.encode({"role": "admin", "aud": auth.ADMIN_TOKEN_AUDIENCE}, auth.SECRET_KEY, algorithm="HS256")
    assert auth.decode_admin_token(forged) is None


def test_admin_login_checks_credentials():
    assert auth.require_admin("testadmin", "a-very-strong-test-password")
    assert not auth.require_admin("testadmin", "admin123")
    assert not auth.require_admin("admin", "admin123")


@pytest.mark.parametrize("secret", ["", "short", "medai-fyp-secret-change-in-production-2026"])
def test_app_refuses_weak_or_leaked_jwt_secret(monkeypatch, secret):
    monkeypatch.setenv("JWT_SECRET", secret)
    with pytest.raises(RuntimeError):
        importlib.reload(auth)
    monkeypatch.undo()
    importlib.reload(auth)
