"""Shared test setup: isolated storage, no network, no AWS credentials needed."""
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

_TMP = tempfile.mkdtemp(prefix="cineraga-test-")
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP}/test.db"
os.environ["CHROMA_PERSIST_DIR"] = f"{_TMP}/chroma"
os.environ["GUARDRAIL_PROVIDER"] = "local"
os.environ["USE_LLM"] = "false"
os.environ["LLM_PROVIDER"] = "none"
os.environ["LOG_LEVEL"] = "WARNING"

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND.parent))  # repo root, for `eval.*`


@pytest.fixture
def settings_env(monkeypatch):
    """Set env vars for one test and rebuild every cached settings/service singleton."""
    from app.config import reset_caches

    def _set(**env):
        for k, v in env.items():
            monkeypatch.setenv(k.upper(), str(v))
        reset_caches()

    yield _set
    monkeypatch.undo()
    reset_caches()


class FakeBody:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode()

    def read(self):
        return self._raw


class FakeAWS:
    """Records calls and returns canned responses keyed by operation name.

    A response may be a dict, a callable(**kwargs) -> dict, or an Exception to raise.
    """

    class exceptions:
        class ValidationException(Exception):
            pass

    def __init__(self, **responses):
        self.responses = responses
        self.calls = []

    def __getattr__(self, op):
        if op.startswith("_") or op not in self.responses:
            raise AttributeError(op)

        def call(**kwargs):
            self.calls.append((op, kwargs))
            r = self.responses[op]
            if isinstance(r, Exception):
                raise r
            return r(**kwargs) if callable(r) else r
        return call


@pytest.fixture
def fake_aws(monkeypatch):
    """Patch app.services.aws.get_client so every service name returns the given fake."""
    def _install(fake):
        import app.services.aws as aws
        monkeypatch.setattr(aws, "get_client", lambda service: fake)
        return fake
    return _install
