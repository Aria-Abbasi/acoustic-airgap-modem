"""FastAPI transceiver service and the HTML probe page.

The WAV CLI is the primary interface; this module exposes the same codec over
HTTP so a browser (or curl) can generate a burst, inspect the tone plan and
decode a capture.  Uploads are capped, non-RIFF bodies are rejected before they
reach the demodulator, and every error leaves with a structured body.
"""

from __future__ import annotations

import base64
import binascii
import logging
import os
import zlib
from typing import Annotated

from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from modem import __version__, configure_logging
from modem.channel import EchoTap, add_awgn, apply_echo, attenuate
from modem.dsp import (
    DEFAULT_CONFIG,
    ConfigError,
    FrameError,
    ModemConfig,
    SyncError,
    UncorrectableError,
    WavError,
    decode_wav,
    demodulate,
    encode_wav,
    read_wav,
    spectrogram,
)
from modem.ecc import DEFAULT_PARITY as ECC_DEFAULT_PARITY

def _load_env_file(path: str = ".env") -> None:
    """Apply a dotenv file before any module level configuration is read."""
    candidate = Path(path)
    if not candidate.is_file():
        return
    for raw in candidate.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key or not key.replace("_", "").isalnum():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


_load_env_file(os.environ.get("MODEM_ENV_FILE", ".env"))

LOGGER = logging.getLogger("server.app")

DEFAULT_PARITY = int(os.environ.get("MODEM_PARITY", str(ECC_DEFAULT_PARITY)))
MAX_UPLOAD_BYTES = int(os.environ.get("MODEM_MAX_UPLOAD_BYTES", str(1024 * 1024)))
DEFAULT_REPEAT = int(os.environ.get("MODEM_REPEAT", "1"))
SERVICE_NAME = "acoustic-airgap-modem"

MAX_AUDIO_SECONDS = float(os.environ.get("MODEM_MAX_AUDIO_SECONDS", "180"))
CONFIG = ModemConfig.from_env()

app = FastAPI(
    title="Acoustic air-gap modem",
    version=__version__,
    description="Near-ultrasonic WAV transceiver: encode a payload, decode a capture.",
)

_origins = [
    item.strip() for item in os.environ.get("MODEM_CORS_ORIGINS", "").split(",") if item.strip()
]
if _origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    detail = exc.detail
    if isinstance(detail, dict) and "code" in detail:
        body = {"error": detail}
    else:
        body = {"error": {"code": "http_error", "message": str(detail)}}
    return JSONResponse(body, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Keep schema failures inside the documented error envelope."""
    first = exc.errors()[0] if exc.errors() else {}
    location = ".".join(str(part) for part in first.get("loc", ())) or "request"
    return _error(
        422,
        "validation_error",
        f"{location}: {first.get('msg', 'invalid request')}",
    )


def _estimated_samples(payload_bytes: int, parity: int, repeat: int) -> int:
    blocks = max(1, (payload_bytes + 16 + parity + 222) // 223)
    symbols = blocks * (255 + 16)
    return symbols * (CONFIG.symbol_samples + CONFIG.guard_samples) * max(1, repeat) * 2


def _max_payload_for_airtime() -> int:
    """Largest payload the airtime limit actually allows at the default parity and repeat."""
    low, high = 1, CONFIG.max_payload
    while low < high:
        middle = (low + high + 1) // 2
        if _estimated_samples(middle, DEFAULT_PARITY, DEFAULT_REPEAT) / CONFIG.sample_rate <= MAX_AUDIO_SECONDS:
            low = middle
        else:
            high = middle - 1
    return low


def _guard_airtime(payload_bytes: int, parity: int, repeat: int) -> None:
    """Refuse bursts that would allocate an unreasonable buffer before encoding anything."""
    samples = _estimated_samples(payload_bytes, parity, repeat)
    seconds = samples / CONFIG.sample_rate
    if seconds > MAX_AUDIO_SECONDS:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "burst_too_long",
                "message": (
                    f"burst would be {seconds:.1f}s of audio; the limit is {MAX_AUDIO_SECONDS:.0f}s"
                ),
            },
        )


@app.middleware("http")
async def reject_oversized_bodies(request: Request, call_next):
    if request.url.path == "/api/decode":
        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
            return _error(
                413,
                "payload_too_large",
                f"upload exceeds the {MAX_UPLOAD_BYTES} byte limit",
            )
    return await call_next(request)


class EncodeRequest(BaseModel):
    """A payload plus the on-air parameters for one burst."""

    payload_b64: str = Field(..., max_length=200_000)
    parity: int = Field(DEFAULT_PARITY, ge=2, le=128)
    repeat: int = Field(DEFAULT_REPEAT, ge=1, le=16)
    encrypt_to: str | None = Field(None, max_length=128)


class SimulateRequest(BaseModel):
    """Channel-simulation request: encode, impair and decode in one call."""

    payload_b64: str = Field(..., max_length=200_000)
    snr_db: float = Field(10.0, ge=-20.0, le=60.0)
    parity: int = Field(DEFAULT_PARITY, ge=2, le=128)
    repeat: int = Field(1, ge=1, le=16)
    seed: int = Field(7, ge=0, le=2**32 - 1)
    echo: bool = True


def _decode_b64(value: str) -> bytes:
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "invalid_base64", "message": "payload_b64 is not valid base64"},
        ) from exc


def _validate_parity(parity: int) -> None:
    if parity % 2 or not 2 <= parity <= 128:
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_parity", "message": "parity must be even and in 2..128"},
        )


def _sealed_key(hex_key: str | None) -> bytes | None:
    if not hex_key:
        return None
    try:
        key = bytes.fromhex(hex_key)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "invalid_public_key", "message": "encrypt_to is not valid hex"},
        ) from exc
    if len(key) != 32:
        raise HTTPException(
            status_code=400,
            detail={"code": "invalid_public_key", "message": "X25519 keys are 32 bytes"},
        )
    return key


async def _read_upload(file: UploadFile, limit: int = MAX_UPLOAD_BYTES) -> bytes:
    """Read an upload in chunks so a chunked request cannot exceed the cap before it is checked."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(64 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(
                status_code=413,
                detail={"code": "payload_too_large", "message": f"upload exceeds the {limit} byte limit"},
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _decoded_payload(result) -> dict:
    return {
        "payload_b64": base64.b64encode(result.payload).decode("ascii"),
        "crc32": zlib.crc32(result.payload) & 0xFFFFFFFF,
        "corrected_symbols": result.corrected_symbols,
        "sync_confidence": round(result.sync_confidence, 4),
        "length": len(result.payload),
        "parity": result.parity,
    }


@app.get("/healthz")
def healthz() -> dict:
    """Liveness probe used by docker-compose and the Makefile."""
    return {"status": "ok", "service": SERVICE_NAME, "version": __version__}


@app.get("/api/config")
def config() -> dict:
    """Everything a client needs to speak the on-air format."""
    return {
        "service": SERVICE_NAME,
        "version": __version__,
        "modem": CONFIG.to_dict(),
        "default_parity": DEFAULT_PARITY,
        "default_repeat": DEFAULT_REPEAT,
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "max_payload_bytes": _max_payload_for_airtime(),
        "sealed_payloads": True,
        "seal_layout": "ephemeral_pub(32) || nonce(12) || ciphertext+tag",
    }


@app.post("/api/spectrogram")
async def spectrogram_endpoint(
    file: Annotated[UploadFile, File(description="Mono 16-bit WAV capture")],
    fft_size: Annotated[int, Form(ge=64, le=8192)] = 1024,
) -> dict:
    """Return the band-limited magnitude matrix the probe page draws as a waterfall."""
    body = await _read_upload(file)
    try:
        samples = read_wav(body, CONFIG.sample_rate)
    except WavError as exc:
        raise HTTPException(
            status_code=415, detail={"code": "unsupported_media", "message": str(exc)}
        ) from exc
    freqs, matrix = spectrogram(samples, CONFIG, fft_size=fft_size)
    magnitudes = np.abs(matrix)
    peak = float(magnitudes.max()) if magnitudes.size else 0.0
    if peak > 0.0:
        magnitudes = magnitudes / peak
    frames = int(magnitudes.shape[0])
    bins = int(magnitudes.shape[1])
    return {
        "frequencies_hz": [round(float(value), 2) for value in freqs],
        "bins": bins,
        "frames": frames,
        "fft_size": fft_size,
        "seconds": round(samples.size / CONFIG.sample_rate, 3),
        "magnitudes": np.round(magnitudes, 4).reshape(-1).tolist(),
    }


@app.post("/api/encode")
def encode(request: EncodeRequest) -> Response:
    """Encode a base64 payload and return a mono 16-bit WAV burst."""
    _validate_parity(request.parity)
    payload = _decode_b64(request.payload_b64)
    if len(payload) > CONFIG.max_payload:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "payload_too_large",
                "message": f"payload exceeds the {CONFIG.max_payload} byte cap",
            },
        )
    _guard_airtime(len(payload), request.parity, request.repeat)
    key = _sealed_key(request.encrypt_to)
    try:
        wav = encode_wav(
            payload,
            CONFIG,
            parity=request.parity,
            repeat=request.repeat,
            public_key=key,
        )
    except (FrameError, ConfigError) as exc:
        raise HTTPException(
            status_code=422, detail={"code": "encode_failed", "message": str(exc)}
        ) from exc
    LOGGER.info(
        "encoded %d payload bytes into %d WAV bytes (parity %d, repeat %d)%s",
        len(payload),
        len(wav),
        request.parity,
        request.repeat,
        ", sealed" if key else "",
    )
    headers = {"X-Payload-Bytes": str(len(payload))}
    return Response(content=wav, media_type="audio/wav", headers=headers)


@app.post("/api/decode")
async def decode(
    file: Annotated[UploadFile, File(description="Mono 16-bit WAV capture")],
    parity: Annotated[int, Form(ge=2, le=128)] = DEFAULT_PARITY,
) -> dict:
    """Decode an uploaded WAV capture back to a payload."""
    _validate_parity(parity)
    body = await _read_upload(file)
    if not body:
        raise HTTPException(
            status_code=415, detail={"code": "unsupported_media", "message": "empty upload"}
        )
    if len(body) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "payload_too_large",
                "message": f"upload exceeds the {MAX_UPLOAD_BYTES} byte limit",
            },
        )
    if len(body) < 12 or body[:4] != b"RIFF" or body[8:12] != b"WAVE":
        raise HTTPException(
            status_code=415,
            detail={"code": "unsupported_media", "message": "body is not a RIFF/WAVE file"},
        )
    try:
        result = decode_wav(body, CONFIG, parity=parity)
    except WavError as exc:
        raise HTTPException(
            status_code=415, detail={"code": "unsupported_media", "message": str(exc)}
        ) from exc
    except SyncError as exc:
        raise HTTPException(
            status_code=400, detail={"code": "sync_failed", "message": str(exc)}
        ) from exc
    except (UncorrectableError, FrameError) as exc:
        raise HTTPException(
            status_code=422, detail={"code": "frame_error", "message": str(exc)}
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail={"code": "decode_failed", "message": str(exc)}
        ) from exc
    LOGGER.info(
        "decoded %d bytes, %d corrections, sync %.3f",
        len(result.payload),
        result.corrected_symbols,
        result.sync_confidence,
    )
    return _decoded_payload(result)


@app.post("/api/simulate")
def simulate(request: SimulateRequest) -> dict:
    """Encode, run the burst through a channel model and decode again."""
    _validate_parity(request.parity)
    payload = _decode_b64(request.payload_b64)
    if len(payload) > CONFIG.max_payload:
        raise HTTPException(
            status_code=413,
            detail={"code": "payload_too_large", "message": "payload is too large"},
        )
    _guard_airtime(len(payload), request.parity, request.repeat)
    wav = encode_wav(payload, CONFIG, parity=request.parity, repeat=request.repeat)
    samples = read_wav(wav, CONFIG.sample_rate)
    impaired = attenuate(samples, 0.5)
    if request.echo:
        impaired = apply_echo(
            impaired,
            (EchoTap(0.012, 0.35), EchoTap(0.037, 0.22)),
            CONFIG.sample_rate,
        )
    impaired = add_awgn(impaired, request.snr_db, CONFIG.sample_rate, seed=request.seed)
    captured = np.clip(impaired, -1.0, 1.0)
    try:
        result = demodulate(captured, CONFIG, parity=request.parity)
    except SyncError as exc:
        raise HTTPException(
            status_code=400, detail={"code": "sync_failed", "message": str(exc)}
        ) from exc
    except (UncorrectableError, FrameError) as exc:
        raise HTTPException(
            status_code=422, detail={"code": "frame_error", "message": str(exc)}
        ) from exc
    body = _decoded_payload(result)
    body.update(
        {
            "snr_db": request.snr_db,
            "echo": request.echo,
            "seed": request.seed,
            "wav_bytes": len(wav),
            "seconds": round(samples.size / CONFIG.sample_rate, 3),
            "matched": result.payload == payload,
        }
    )
    if result.payload != payload:
        LOGGER.warning("simulation produced a different payload at %.1f dB", request.snr_db)
    return body


PROBE_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>airgap probe</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font: 15px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
         background: #101418; color: #d7e0e8; }
  main { max-width: 760px; margin: 0 auto; padding: 32px 20px 64px; }
  h1 { font-size: 20px; letter-spacing: .04em; font-weight: 600; }
  h1 span { color: #57d3af; }
  section { border: 1px solid #263038; border-radius: 8px; padding: 16px; margin: 18px 0; }
  h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .12em; color: #8ea0b0;
       margin: 0 0 12px; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; }
  td { padding: 3px 8px; border-bottom: 1px solid #1d262d; }
  td:last-child { text-align: right; color: #9fe8cf; }
  textarea, input[type=file], button { font: inherit; color: inherit; }
  textarea { width: 100%; min-height: 68px; background: #0b0f12; border: 1px solid #2a353d;
             border-radius: 6px; padding: 8px; box-sizing: border-box; }
  button { background: #142f27; border: 1px solid #2f6a58; color: #a8f0d6; border-radius: 6px;
           padding: 8px 14px; cursor: pointer; }
  button:hover { background: #1b4236; }
  pre { white-space: pre-wrap; word-break: break-word; background: #0b0f12;
        border: 1px solid #2a353d; border-radius: 6px; padding: 10px; font-size: 12px;
        min-height: 20px; }
  .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-top: 10px; }
  .hint { color: #7c8b98; font-size: 12px; }
</style>
</head>
<body>
<main>
  <h1>acoustic <span>airgap</span> modem</h1>
  <p class="hint">The WAV CLI is the primary interface. This page is a thin probe over the
  same codec so you can hear a burst and decode a capture without leaving the browser.</p>

  <section>
    <h2>on-air plan</h2>
    <table id="plan"><tbody></tbody></table>
  </section>

  <section>
    <h2>encode and play</h2>
    <textarea id="payload" spellcheck="false">airgap-probe</textarea>
    <div class="row">
      <button id="play">encode &amp; play</button>
      <span class="hint" id="encode-status"></span>
    </div>
  </section>

  <section>
    <h2>decode a capture</h2>
    <div class="row">
      <input type="file" id="capture" accept=".wav,audio/wav">
      <button id="decode">decode</button>
    </div>
    <pre id="result">no capture decoded yet</pre>
  </section>
</main>
<script>
const status = document.getElementById("encode-status");
const result = document.getElementById("result");

function row(label, value) {
  const tr = document.createElement("tr");
  const left = document.createElement("td");
  const right = document.createElement("td");
  left.textContent = label;
  right.textContent = value;
  tr.append(left, right);
  return tr;
}

fetch("/api/config").then(r => r.json()).then(cfg => {
  const body = document.querySelector("#plan tbody");
  const tones = cfg.modem.tones.map(t => (t / 1000).toFixed(2)).join(" ");
  body.append(
    row("band", cfg.modem.band_low + " - " + cfg.modem.band_high + " Hz"),
    row("tones", tones + " kHz"),
    row("symbol rate", cfg.modem.symbol_rate + " baud"),
    row("bits / symbol", cfg.modem.bits_per_symbol),
    row("parity", cfg.default_parity + " bytes per block"),
    row("upload cap", cfg.max_upload_bytes + " bytes")
  );
}).catch(err => { result.textContent = "config failed: " + err; });

document.getElementById("play").onclick = async () => {
  status.textContent = "encoding...";
  try {
    const text = document.getElementById("payload").value;
    const bytes = new TextEncoder().encode(text);
    let binary = "";
    bytes.forEach(b => { binary += String.fromCharCode(b); });
    const response = await fetch("/api/encode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ payload_b64: btoa(binary), parity: 32, repeat: 1 })
    });
    if (!response.ok) {
      const detail = await response.json();
      throw new Error(detail.error.message);
    }
    const blob = await response.blob();
    const audio = new Audio(URL.createObjectURL(blob));
    await audio.play();
    status.textContent = "played " + response.headers.get("X-Payload-Bytes") + " payload bytes";
  } catch (err) {
    status.textContent = "encode failed: " + err.message;
  }
};

document.getElementById("decode").onclick = async () => {
  const picker = document.getElementById("capture");
  if (!picker.files.length) {
    result.textContent = "choose a WAV capture first";
    return;
  }
  result.textContent = "decoding...";
  const form = new FormData();
  form.append("file", picker.files[0]);
  try {
    const response = await fetch("/api/decode", { method: "POST", body: form });
    const body = await response.json();
    if (!response.ok) {
      throw new Error(body.error.code + ": " + body.error.message);
    }
    const raw = atob(body.payload_b64);
    const bytes = Uint8Array.from(raw, ch => ch.charCodeAt(0));
    let text = "";
    try { text = new TextDecoder("utf-8", { fatal: true }).decode(bytes); }
    catch (err) { text = "(binary payload)"; }
    result.textContent = JSON.stringify({
      text: text,
      length: body.length,
      crc32: body.crc32,
      corrected_symbols: body.corrected_symbols,
      sync_confidence: body.sync_confidence
    }, null, 2);
  } catch (err) {
    result.textContent = "decode failed: " + err.message;
  }
};
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def probe_page() -> HTMLResponse:
    """Serve the spectrum probe page."""
    return HTMLResponse(PROBE_PAGE)


def main() -> None:
    """Run the service with the environment defaults."""
    configure_logging()
    uvicorn.run(
        "server.app:app",
        host=os.environ.get("MODEM_HOST", "127.0.0.1"),
        port=int(os.environ.get("MODEM_PORT", "8088")),
        log_level=os.environ.get("MODEM_LOG_LEVEL", "info").lower(),
    )


if __name__ == "__main__":
    main()
