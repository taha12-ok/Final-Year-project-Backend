"""Test setup: required env vars must exist before the app modules are imported."""
import os
import sys

os.environ.setdefault("JWT_SECRET", "test-secret-" + "x" * 40)
os.environ.setdefault("ADMIN_USERNAME", "testadmin")
os.environ.setdefault("ADMIN_PASSWORD", "a-very-strong-test-password")
os.environ.setdefault("PRELOAD_MODELS", "0")
os.environ.pop("DATABASE_URL", None)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
