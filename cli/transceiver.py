"""Typer transceiver: encode, decode, probe and selftest.

Decoded payload bytes go to stdout untouched; every diagnostic line goes to
stderr through logging so a shell pipeline can redirect the payload safely.
"""

from __future__ import annotations

import base64
import json
import logging
import sys
import zlib
from pathlib import Path

import numpy as np
import typer

from modem import configure_logging
from modem.channel import add_awgn
from modem.crypto import AuthenticationError, open_sealed
from modem.dsp import (
    DEFAULT_CONFIG,
    ConfigError,
    FrameError,
    SyncError,
    UncorrectableError,
    WavError,
    decode_wav,
    demodulate,
    encode_wav,
    find_sync,
    read_wav,
    spectrogram,
    sync_confidence,
    tone_profile,
)
from modem.ecc import DEFAULT_PARITY

LOGGER = logging.getLogger("cli.transceiver")

EXIT_INVALID = 2
EXIT_SYNC = 3
EXIT_UNCORRECTABLE = 4

app = typer.Typer(
    add_completion=False,
    help="Move a small payload between two machines through a speaker and a microphone.",
)


def _die(message: str, code: int) -> None:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code)


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        _die(f"cannot read {path}: {exc}", EXIT_INVALID)
        raise AssertionError("unreachable") from exc


@app.command()
def encode(
    input_path: Path = typer.Option(..., "--in", "-i", help="Payload file to transmit."),
    output_path: Path = typer.Option(..., "--out", "-o", help="WAV file to write."),
    parity: int = typer.Option(DEFAULT_PARITY, min=2, max=128, help="RS parity bytes per block."),
    repeat: int = typer.Option(1, min=1, max=16, help="Times the burst is repeated on air."),
    encrypt_to: str | None = typer.Option(
        None, "--encrypt-to", help="Recipient X25519 public key as hex; seals the payload."
    ),
) -> None:
    """Encode a file into a near-ultrasonic WAV burst."""
    configure_logging()
    if parity % 2:
        _die("parity must be even", EXIT_INVALID)
    payload = _read(input_path)
    public_key: bytes | None = None
    if encrypt_to is not None:
        try:
            public_key = bytes.fromhex(encrypt_to.strip())
        except ValueError:
            _die("--encrypt-to is not valid hex", EXIT_INVALID)
            return
        if len(public_key) != 32:
            _die(f"an X25519 public key is 32 bytes, got {len(public_key)}", EXIT_INVALID)
    try:
        wav = encode_wav(
            payload, DEFAULT_CONFIG, parity=parity, repeat=repeat, public_key=public_key
        )
    except (FrameError, ValueError, ConfigError) as exc:
        _die(str(exc), EXIT_INVALID)
        return
    try:
        output_path.write_bytes(wav)
    except OSError as exc:
        _die(f"cannot write {output_path}: {exc}", EXIT_INVALID)
        return
    seconds = (len(wav) - 44) / 2 / DEFAULT_CONFIG.sample_rate
    LOGGER.info(
        "encoded %d bytes into %s: %.2f s of audio, parity %d, repeat %d%s",
        len(payload),
        output_path,
        seconds,
        parity,
        repeat,
        ", sealed" if public_key else "",
    )


def _read_key(path: Path) -> bytes:
    """Accept either a hex encoded or a raw 32 byte private key file."""
    data = path.read_bytes()
    stripped = data.strip()
    if len(stripped) == 64:
        try:
            decoded = bytes.fromhex(stripped.decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            decoded = None
        if decoded is not None:
            return decoded
    if len(data) != 32:
        raise ValueError("an X25519 private key must be 32 raw bytes or 64 hex characters")
    return data


@app.command()
def decode(
    input_path: Path = typer.Option(..., "--in", "-i", help="WAV file captured by the microphone."),
    output_path: Path | None = typer.Option(None, "--out", "-o", help="Write the payload here."),
    parity: int = typer.Option(DEFAULT_PARITY, min=2, max=128, help="RS parity of the burst."),
    json_output: bool = typer.Option(False, "--json", help="Print a JSON report, not raw bytes."),
    decrypt_with: Path | None = typer.Option(
        None,
        "--decrypt-with",
        help="File holding the X25519 private key (hex or raw) for a sealed payload.",
    ),
) -> None:
    """Decode a WAV burst and write the payload to stdout or a file."""
    configure_logging()
    data = _read(input_path)
    try:
        result = decode_wav(data, DEFAULT_CONFIG, parity=parity)
    except SyncError as exc:
        _die(f"sync failed: {exc}", EXIT_SYNC)
        return
    except (UncorrectableError, FrameError) as exc:
        _die(f"frame could not be recovered: {exc}", EXIT_UNCORRECTABLE)
        return
    except (WavError, ValueError, ConfigError) as exc:
        _die(f"invalid input: {exc}", EXIT_INVALID)
        return
    payload = result.payload
    if decrypt_with is not None:
        try:
            payload = open_sealed(payload, _read_key(decrypt_with))
        except (AuthenticationError, ValueError) as exc:
            _die(f"sealed payload rejected: {exc}", EXIT_UNCORRECTABLE)
            return
    if json_output:
        report = {
            "payload_b64": base64.b64encode(payload).decode("ascii"),
            "length": len(payload),
            "crc32": zlib.crc32(payload) & 0xFFFFFFFF,
            "corrected_symbols": result.corrected_symbols,
            "sync_confidence": round(result.sync_confidence, 4),
            "parity": result.parity,
        }
        typer.echo(json.dumps(report, indent=2))
        return
    if output_path is not None:
        try:
            output_path.write_bytes(payload)
        except OSError as exc:
            _die(f"cannot write {output_path}: {exc}", EXIT_INVALID)
            return
        LOGGER.info("wrote %d bytes to %s", len(payload), output_path)
        return
    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()


@app.command()
def probe(
    input_path: Path = typer.Option(..., "--in", "-i", help="WAV file to inspect."),
) -> None:
    """Report the detected tones, their energy share and the sync confidence."""
    configure_logging()
    data = _read(input_path)
    try:
        samples = read_wav(data, sample_rate=DEFAULT_CONFIG.sample_rate)
    except WavError as exc:
        _die(f"invalid input: {exc}", EXIT_INVALID)
        return
    hits = find_sync(samples, DEFAULT_CONFIG)
    confidence = hits[0].confidence if hits else 0.0
    offset = hits[0].offset if hits else 0
    seconds = samples.size / DEFAULT_CONFIG.sample_rate
    typer.echo(f"file        {input_path} ({seconds:.2f} s, {samples.size} samples)")
    typer.echo(f"band        {DEFAULT_CONFIG.band_low:.0f}..{DEFAULT_CONFIG.band_high:.0f} Hz")
    typer.echo(f"sync        confidence {confidence:.3f} at sample {offset}")
    typer.echo(f"threshold   {DEFAULT_CONFIG.sync_threshold:.2f}")
    ladder = "".join(" .:-=+*#%@"[min(9, int(share * 30))] for _, share in tone_profile(samples))
    typer.echo(f"tone share  {ladder}")
    for frequency, share in tone_profile(samples):
        typer.echo(f"  {frequency:8.1f} Hz  {share * 100:6.2f}%")
    freqs, magnitudes = spectrogram(samples, DEFAULT_CONFIG)
    peak_bin = int(np.argmax(magnitudes.max(axis=0)))
    typer.echo(f"spectrogram {magnitudes.shape[0]} frames x {magnitudes.shape[1]} bins")
    typer.echo(f"peak bin    {freqs[peak_bin]:.1f} Hz")
    if confidence < DEFAULT_CONFIG.sync_threshold:
        LOGGER.warning("no preamble above the %0.2f threshold", DEFAULT_CONFIG.sync_threshold)


@app.command()
def selftest(
    size: int = typer.Option(512, min=1, max=8192, help="Payload size for the loopback."),
    snr_db: float = typer.Option(8.0, help="Channel SNR applied between encode and decode."),
    parity: int = typer.Option(32, min=2, max=100, help="RS parity for the loopback burst."),
    seed: int = typer.Option(7, help="Deterministic payload and noise seed."),
) -> None:
    """Encode, pass the burst through an AWGN channel and decode it again."""
    configure_logging()
    if parity % 2:
        _die("parity must be even", EXIT_INVALID)
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, size, dtype=np.uint8))
    wav = encode_wav(payload, DEFAULT_CONFIG, parity=parity)
    samples = read_wav(wav, DEFAULT_CONFIG.sample_rate)
    noisy = add_awgn(samples, snr_db, DEFAULT_CONFIG.sample_rate, seed=seed)
    try:
        result = demodulate(noisy, DEFAULT_CONFIG, parity=parity)
    except (SyncError, FrameError, UncorrectableError) as exc:
        typer.echo(f"decode failed: {exc}", err=True)
        raise typer.Exit(EXIT_UNCORRECTABLE) from exc
    typer.echo(
        f"burst   {samples.size / DEFAULT_CONFIG.sample_rate:.2f} s, "
        f"{len(wav)} bytes WAV, parity {parity}"
    )
    typer.echo(f"channel {snr_db:.1f} dB AWGN, seed {seed}")
    typer.echo(f"sync    {sync_confidence(noisy, DEFAULT_CONFIG):.3f}")
    typer.echo(f"payload {size} bytes, {len(payload) * 8} bits on the wire")
    pairs = zip(payload, result.payload, strict=False)
    mismatched = sum(bin(left ^ right).count("1") for left, right in pairs)
    ber = mismatched / (len(payload) * 8)
    typer.echo(f"decoded {len(result.payload)} bytes, corrected {result.corrected_symbols} symbols")
    typer.echo(f"ber     {ber:.3e}")
    if result.payload != payload:
        typer.echo("selftest failed: payload differs", err=True)
        raise typer.Exit(EXIT_UNCORRECTABLE)
    typer.echo("selftest ok")


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
