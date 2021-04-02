"""HTTP surface: round-trip, limits and the channel simulator."""

from __future__ import annotations

import base64
import json

import pytest
from fastapi.testclient import TestClient

from server.app import MAX_UPLOAD_BYTES, app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def _b64(payload: bytes) -> str:
    return base64.b64encode(payload).decode("ascii")


def test_encode_decode_roundtrip(client):
    payload = b"transfer the signing key at 19 kHz"
    encoded = client.post(
        "/api/encode",
        json={"payload_b64": _b64(payload), "parity": 32, "repeat": 1},
    )
    assert encoded.status_code == 200
    assert encoded.headers["content-type"] == "audio/wav"
    assert encoded.content[:4] == b"RIFF"
    decoded = client.post(
        "/api/decode",
        files={"file": ("burst.wav", encoded.content, "audio/wav")},
    )
    assert decoded.status_code == 200
    body = decoded.json()
    assert base64.b64decode(body["payload_b64"]) == payload
    assert body["length"] == len(payload)
    assert 0.0 <= body["sync_confidence"] <= 1.0


def test_health_and_config(client):
    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    config = client.get("/api/config").json()
    assert config["modem"]["sample_rate"] == 48000
    assert len(config["modem"]["tones"]) == 8
    assert config["max_upload_bytes"] == MAX_UPLOAD_BYTES
    page = client.get("/")
    assert page.status_code == 200
    assert "airgap" in page.text


def test_oversized_upload_is_413(client):
    body = b"RIFF" + b"\x00" * (MAX_UPLOAD_BYTES + 1024)
    response = client.post(
        "/api/decode",
        files={"file": ("huge.wav", body, "audio/wav")},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_non_riff_upload_is_415(client):
    response = client.post(
        "/api/decode",
        files={"file": ("notes.txt", b"this is not audio", "text/plain")},
    )
    assert response.status_code == 415
    payload = response.json()
    assert payload["error"]["code"] == "unsupported_media"
    assert "RIFF" in payload["error"]["message"]


def test_simulate_endpoint(client):
    payload = b"simulated link"
    response = client.post(
        "/api/simulate",
        json={
            "payload_b64": _b64(payload),
            "snr_db": 8.0,
            "parity": 32,
            "repeat": 1,
            "seed": 11,
            "echo": True,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["matched"] is True
    assert base64.b64decode(body["payload_b64"]) == payload
    assert body["snr_db"] == 8.0
    assert body["wav_bytes"] > 44
    json.dumps(body)
