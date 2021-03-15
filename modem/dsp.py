"""Multi-tone FSK modem: tone plan, preamble sync, detection and WAV I/O.

The on-air format is deliberately boring: eight orthogonal tones on a 320 Hz
grid, one tone per slot, three bits per slot in Gray order, a sixteen-slot
preamble built from a fixed tone permutation repeated twice.  A slot is 300
samples at 48 kHz, so adjacent tones differ by two whole cycles inside the
window and the matched filter rejects the neighbour even when the burst starts
a few samples late.
"""

from __future__ import annotations

import io
import logging
import math
import os
import wave
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .ecc import (
    DEFAULT_PARITY,
    MAX_PAYLOAD,
    FrameError,
    UncorrectableError,
    decode_first_block,
    pack_frame,
    parse_header,
    unpack_frame,
)

LOGGER = logging.getLogger(__name__)

TONE_COUNT = 8
BITS_PER_SYMBOL = 3
GRAY_SEED = 0x4152_4750


class ConfigError(ValueError):
    """The requested tone plan cannot be transmitted at this sample rate."""


class SyncError(ValueError):
    """No preamble above the configured confidence threshold was found."""


class WavError(ValueError):
    """The supplied bytes are not a mono 16-bit WAV at the modem rate."""


def _raised_cosine(length: int, edge: int) -> np.ndarray:
    """Flatten the first and last edge samples with a cosine ramp."""
    window = np.ones(length, dtype=np.float64)
    ridge = min(edge, length // 2)
    if ridge <= 1:
        return window
    ramp = 0.5 * (1.0 - np.cos(np.pi * (np.arange(ridge) + 0.5) / ridge))
    window[:ridge] = ramp
    window[-ridge:] = ramp[::-1]
    return window


@dataclass(frozen=True)
class ModemConfig:
    """Everything the transmitter and receiver must agree on."""

    sample_rate: int = 48000
    band_low: float = 18_000.0
    band_high: float = 20_500.0
    tone_spacing: float = 320.0
    tone_offset: float = 100.0
    symbol_samples: int = 300
    guard_samples: int = 48
    sync_threshold: float = 0.55
    preamble_repeats: int = 2
    max_payload: int = MAX_PAYLOAD

    def __post_init__(self) -> None:
        if self.sample_rate < 8_000:
            raise ConfigError(f"sample rate {self.sample_rate} is too low for audio work")
        if not 0.0 < self.band_low < self.band_high:
            raise ConfigError(f"band {self.band_low}..{self.band_high} is not ordered")
        nyquist = self.sample_rate / 2.0
        if self.band_high >= nyquist:
            raise ConfigError(f"band high {self.band_high} Hz is at or above Nyquist {nyquist} Hz")
        if self.tone_spacing <= 0.0:
            raise ConfigError("tone spacing must be positive")
        if self.symbol_samples < 64:
            raise ConfigError("a symbol needs at least 64 samples")
        if not 0 <= self.guard_samples < self.symbol_samples // 2:
            raise ConfigError("guard interval must stay below half a symbol")
        if not 0.0 < self.sync_threshold <= 1.0:
            raise ConfigError("sync threshold must be in (0, 1]")
        if self.preamble_repeats < 2:
            raise ConfigError("the preamble must be repeated at least twice")
        for index in range(TONE_COUNT):
            centre = self.tone_frequency(index)
            if not self.band_low < centre < self.band_high:
                raise ConfigError(
                    f"tone {index} at {centre:.1f} Hz is outside "
                    f"{self.band_low:.1f}..{self.band_high:.1f} Hz"
                )

    @property
    def bits_per_symbol(self) -> int:
        return BITS_PER_SYMBOL

    @property
    def preamble_symbols(self) -> int:
        return TONE_COUNT * self.preamble_repeats

    def tone_frequency(self, index: int) -> float:
        return self.band_low + self.tone_offset + index * self.tone_spacing

    def symbol_rate(self) -> float:
        return self.sample_rate / self.symbol_samples

    def to_dict(self) -> dict[str, float | int | list[float]]:
        return {
            "sample_rate": self.sample_rate,
            "band_low": self.band_low,
            "band_high": self.band_high,
            "tone_spacing": self.tone_spacing,
            "symbol_samples": self.symbol_samples,
            "symbol_rate": round(self.symbol_rate(), 3),
            "bits_per_symbol": self.bits_per_symbol,
            "guard_samples": self.guard_samples,
            "sync_threshold": self.sync_threshold,
            "preamble_symbols": self.preamble_symbols,
            "tones": [round(self.tone_frequency(i), 1) for i in range(TONE_COUNT)],
        }

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> ModemConfig:
        source = os.environ if environ is None else environ

        def number(name: str, cast, default):
            raw = source.get(name)
            if raw is None or raw == "":
                return default
            try:
                return cast(raw)
            except ValueError as exc:
                raise ConfigError(f"{name}={raw!r} is not a valid number") from exc

        return cls(
            sample_rate=number("MODEM_SAMPLE_RATE", int, 48000),
            band_low=number("MODEM_BAND_LOW", float, 18_000.0),
            band_high=number("MODEM_BAND_HIGH", float, 20_500.0),
            tone_spacing=number("MODEM_TONE_SPACING", float, 320.0),
            symbol_samples=number("MODEM_SYMBOL_SAMPLES", int, 300),
            sync_threshold=number("MODEM_SYNC_THRESHOLD", float, 0.55),
        )


DEFAULT_CONFIG = ModemConfig()


@lru_cache(maxsize=8)
def preamble_pattern(config: ModemConfig = DEFAULT_CONFIG) -> tuple[int, ...]:
    """Return the fixed eight-tone permutation, repeated as configured."""
    order = tuple(int(value) for value in np.random.default_rng(GRAY_SEED).permutation(TONE_COUNT))
    return order * config.preamble_repeats


@lru_cache(maxsize=8)
def _symbol_window(config: ModemConfig = DEFAULT_CONFIG) -> np.ndarray:
    window = np.hamming(config.symbol_samples)
    return (window * _raised_cosine(config.symbol_samples, config.guard_samples)).astype(np.float64)


@lru_cache(maxsize=8)
def _tone_waves(config: ModemConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Table of windowed carriers, one row per tone."""
    length = config.symbol_samples
    time = np.arange(length, dtype=np.float64) / config.sample_rate
    window = _symbol_window(config)
    rows = []
    for index in range(TONE_COUNT):
        carrier = np.sin(2.0 * np.pi * config.tone_frequency(index) * time)
        rows.append(carrier * window)
    return np.stack(rows)


@lru_cache(maxsize=8)
def _tone_basis(config: ModemConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Matched-filter matrix (sample by tone) including the symbol window."""
    length = config.symbol_samples
    time = np.arange(length, dtype=np.float64) / config.sample_rate
    window = _symbol_window(config)
    freqs = np.array([config.tone_frequency(i) for i in range(TONE_COUNT)])
    phase = -2.0j * np.pi * np.outer(time, freqs)
    return (window[:, None] * np.exp(phase)).astype(np.complex64)


_GRAY_ENCODE = np.array([value ^ (value >> 1) for value in range(1 << BITS_PER_SYMBOL)])
_GRAY_DECODE = np.zeros(1 << BITS_PER_SYMBOL, dtype=np.int64)
for _value in range(1 << BITS_PER_SYMBOL):
    _GRAY_DECODE[_value ^ (_value >> 1)] = _value


def tones_for_bytes(data: bytes) -> np.ndarray:
    """Map payload bytes to tone indices, three bits per symbol."""
    if len(data) % 3:
        raise ValueError(f"payload of {len(data)} bytes does not pack into 3-byte groups")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    values = bits.reshape(-1, BITS_PER_SYMBOL) @ (1 << np.arange(BITS_PER_SYMBOL - 1, -1, -1))
    return _GRAY_ENCODE[values]


def bytes_for_tones(tones: np.ndarray) -> bytes:
    """Inverse of tones_for_bytes; trailing partial bytes are dropped."""
    values = _GRAY_DECODE[np.asarray(tones, dtype=np.int64)]
    bits = ((values[:, None] >> np.arange(BITS_PER_SYMBOL - 1, -1, -1)) & 1).reshape(-1)
    usable = (bits.size // 8) * 8
    return np.packbits(bits[:usable]).tobytes()


def _synthesise(tones: list[int], config: ModemConfig) -> np.ndarray:
    length = config.symbol_samples
    out = np.zeros(len(tones) * length, dtype=np.float64)
    tables = _tone_waves(config)
    for slot, tone in enumerate(tones):
        out[slot * length:(slot + 1) * length] += tables[tone]
    return out


def modulate(
    payload: bytes,
    config: ModemConfig | None = None,
    parity: int = DEFAULT_PARITY,
    repeat: int = 1,
) -> np.ndarray:
    """Frame, protect and modulate a payload into a float waveform at +/-0.7 FS."""
    config = config or DEFAULT_CONFIG
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    if len(payload) > config.max_payload:
        raise FrameError(f"payload of {len(payload)} bytes exceeds {config.max_payload}")
    encoded = pack_frame(payload, parity=parity)
    while len(encoded) % 3:
        encoded += b"\x00"
    slots = list(preamble_pattern(config)) + tones_for_bytes(encoded).tolist()
    gap = np.zeros(config.symbol_samples // 2, dtype=np.float64)
    chunks: list[np.ndarray] = []
    for _ in range(repeat):
        chunks.append(_synthesise(slots, config))
        chunks.append(gap)
    samples = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 0.0:
        samples = samples * (0.7 / peak)
    return samples.astype(np.float32)


def _moving_energy(samples: np.ndarray, config: ModemConfig) -> tuple[np.ndarray, int]:
    """Box-filtered energy at a quarter-symbol hop, used to seed the sync scan."""
    hop = 4
    decimated = np.square(samples[::hop].astype(np.float64))
    span = max(1, config.symbol_samples // (2 * hop))
    cumulative = np.concatenate(([0.0], np.cumsum(decimated)))
    energy = (cumulative[span:] - cumulative[:-span]) / span
    return energy, hop


def _onset_candidates(samples: np.ndarray, config: ModemConfig, limit: int = 4) -> list[int]:
    energy, hop = _moving_energy(samples, config)
    if energy.size == 0:
        return []
    peak = float(energy.max())
    if peak <= 1e-12:
        return []
    active = energy >= peak * 0.10
    rising = np.flatnonzero(active[1:] & ~active[:-1]) + 1
    if active[0]:
        rising = np.concatenate(([0], rising))
    candidates: list[int] = []
    for entry in rising:
        position = int(entry) * hop
        if candidates and position - candidates[-1] < 2 * config.symbol_samples:
            continue
        candidates.append(position)
        if len(candidates) >= limit:
            break
    return candidates


def _slice_energies(
    samples: np.ndarray, offset: int, count: int, config: ModemConfig
) -> np.ndarray:
    span = count * config.symbol_samples
    segment = samples[offset: offset + span]
    if segment.size < span:
        raise IndexError("offset runs past the end of the signal")
    frames = segment.reshape(count, config.symbol_samples)
    spectrum = frames @ _tone_basis(config)
    return (np.abs(spectrum) ** 2).astype(np.float64)


def _preamble_score(energies: np.ndarray, pattern: tuple[int, ...]) -> float:
    expected = np.zeros_like(energies)
    expected[np.arange(len(pattern)), pattern] = 1.0
    total = energies.sum(axis=1, keepdims=True)
    observed = energies / np.maximum(total, 1e-30)
    observed -= expected.mean()
    expected -= expected.mean()
    denominator = float(np.linalg.norm(observed) * np.linalg.norm(expected))
    if denominator <= 0.0:
        return 0.0
    return float(np.clip(float(np.sum(observed * expected)) / denominator, -1.0, 1.0))


def _score_at(samples: np.ndarray, offset: int, config: ModemConfig) -> float:
    pattern = preamble_pattern(config)
    if offset < 0 or offset + len(pattern) * config.symbol_samples > samples.size:
        return -1.0
    energies = _slice_energies(samples, offset, len(pattern), config)
    return _preamble_score(energies, pattern)


@dataclass(frozen=True)
class SyncHit:
    """A candidate preamble position with its normalised correlation."""

    offset: int
    confidence: float


def find_sync(
    samples: np.ndarray,
    config: ModemConfig | None = None,
    max_candidates: int = 4,
) -> list[SyncHit]:
    """Locate every burst preamble above the threshold, best confidence first."""
    config = config or DEFAULT_CONFIG
    signal = np.asarray(samples, dtype=np.float32)
    if signal.size < config.symbol_samples * config.preamble_symbols:
        return []
    pattern_len = len(preamble_pattern(config))
    coarse_step = max(1, config.symbol_samples // 8)
    limit = signal.size - pattern_len * config.symbol_samples
    hits: list[SyncHit] = []
    for onset in _onset_candidates(signal, config, limit=max_candidates):
        low = max(0, onset - config.symbol_samples)
        high = min(limit, onset + config.symbol_samples)
        if high <= low:
            continue
        best_offset, best_score = low, -1.0
        for offset in range(low, high + 1, coarse_step):
            score = _score_at(signal, offset, config)
            if score > best_score:
                best_offset, best_score = offset, score
        refine_low = max(0, best_offset - coarse_step)
        refine_high = min(limit, best_offset + coarse_step)
        for offset in range(refine_low, refine_high + 1):
            score = _score_at(signal, offset, config)
            if score > best_score:
                best_offset, best_score = offset, score
        hits.append(SyncHit(offset=best_offset, confidence=max(0.0, min(1.0, best_score))))
    hits.sort(key=lambda hit: (-hit.confidence, hit.offset))
    return hits


def sync_confidence(samples: np.ndarray, config: ModemConfig | None = None) -> float:
    """Best preamble correlation anywhere in the signal (0.0 when absent)."""
    hits = find_sync(samples, config)
    return hits[0].confidence if hits else 0.0


@dataclass(frozen=True)
class DemodResult:
    """A decoded payload plus the receiver's view of the link."""

    payload: bytes
    sync_confidence: float
    corrected_symbols: int
    parity: int
    frame_bytes: int
    symbol_count: int
    sync_offset: int
    flags: int = 0


def _decode_from(
    samples: np.ndarray, offset: int, config: ModemConfig, parity: int
) -> DemodResult:
    data_offset = offset + len(preamble_pattern(config)) * config.symbol_samples
    available = (samples.size - data_offset) // config.symbol_samples
    if available <= 0:
        raise FrameError("burst contains no data symbols")
    energies = _slice_energies(samples, data_offset, available, config)
    tones = np.argmax(energies, axis=1)
    raw = bytes_for_tones(tones)
    if len(raw) < 255:
        raise FrameError(f"only {len(raw)} bytes decoded; one RS block needs 255")
    first, _ = decode_first_block(raw[:255], parity)
    header = parse_header(first)
    geometry = 255 - parity
    blocks = (header.total_len + geometry - 1) // geometry
    needed = blocks * 255
    if len(raw) < needed:
        raise FrameError(
            f"frame needs {needed} coded bytes but the burst only carried {len(raw)}"
        )
    frame = unpack_frame(raw[:needed], parity=parity)
    return DemodResult(
        payload=frame.payload,
        sync_confidence=0.0,
        corrected_symbols=frame.corrected_symbols,
        parity=parity,
        frame_bytes=len(frame.payload),
        symbol_count=available,
        sync_offset=offset,
        flags=frame.flags,
    )


def demodulate(
    samples: np.ndarray,
    config: ModemConfig | None = None,
    parity: int = DEFAULT_PARITY,
) -> DemodResult:
    """Recover the payload from a float waveform."""
    config = config or DEFAULT_CONFIG
    signal = np.asarray(samples, dtype=np.float32)
    hits = find_sync(signal, config)
    if not hits or hits[0].confidence < config.sync_threshold:
        observed = hits[0].confidence if hits else 0.0
        raise SyncError(
            f"no preamble above {config.sync_threshold:.2f} (best {observed:.3f})"
        )
    accepted = [hit for hit in hits if hit.confidence >= config.sync_threshold]
    stride = TONE_COUNT * config.symbol_samples
    last_error: Exception | None = None
    for hit in accepted:
        for offset in (hit.offset, hit.offset - stride, hit.offset + stride):
            if offset < 0:
                continue
            if offset + config.preamble_symbols * config.symbol_samples > signal.size:
                continue
            try:
                decoded = _decode_from(signal, offset, config, parity)
            except (FrameError, UncorrectableError, ValueError) as exc:
                last_error = exc
                continue
            return replace(decoded, sync_confidence=max(hit.confidence, 0.0))
    if isinstance(last_error, (FrameError, UncorrectableError)):
        raise last_error
    raise FrameError(f"preamble found at {hits[0].offset} but no frame decoded")


def goertzel_energies(
    samples: np.ndarray,
    config: ModemConfig | None = None,
    freqs: np.ndarray | None = None,
) -> np.ndarray:
    """Hann-windowed Goertzel power at each tone centre."""
    config = config or DEFAULT_CONFIG
    signal = np.asarray(samples, dtype=np.float64).ravel()
    if signal.size == 0:
        raise ValueError("cannot measure an empty buffer")
    windowed = signal * np.hanning(signal.size)
    centres = config.to_dict()["tones"] if freqs is None else list(freqs)
    powers = np.empty(len(centres), dtype=np.float64)
    for index, freq in enumerate(centres):
        omega = 2.0 * np.pi * float(freq) / config.sample_rate
        coefficient = 2.0 * np.cos(omega)
        previous = previous2 = 0.0
        for value in windowed:
            current = value + coefficient * previous - previous2
            previous2, previous = previous, current
        power = previous2 * previous2 + previous * previous - coefficient * previous * previous2
        powers[index] = max(power, 0.0) / (signal.size * signal.size)
    return powers


def fft_energies(
    samples: np.ndarray,
    config: ModemConfig | None = None,
    nfft: int | None = None,
) -> np.ndarray:
    """Hann-windowed rFFT power at each tone centre, zero padded eight times."""
    config = config or DEFAULT_CONFIG
    signal = np.asarray(samples, dtype=np.float64).ravel()
    if signal.size == 0:
        raise ValueError("cannot measure an empty buffer")
    windowed = signal * np.hanning(signal.size)
    size = nfft or max(4096, 8 * signal.size)
    spectrum = np.abs(np.fft.rfft(windowed, n=size))
    resolution = config.sample_rate / size
    powers = np.empty(TONE_COUNT, dtype=np.float64)
    for index in range(TONE_COUNT):
        centre = config.tone_frequency(index)
        bin_index = int(round(centre / resolution))
        window = spectrum[max(0, bin_index - 1): bin_index + 2]
        peak = float(np.max(window)) if window.size else 0.0
        powers[index] = (peak * peak) / (signal.size * signal.size)
    return powers


def normalise_agc(
    samples: np.ndarray,
    floor_db: float = -60.0,
    target_rms: float = 0.2,
) -> np.ndarray:
    """Scale a window by its RMS, never above unity and never below the floor."""
    signal = np.asarray(samples, dtype=np.float64).ravel()
    if signal.size == 0:
        return np.zeros(0, dtype=np.float32)
    rms = float(np.sqrt(np.mean(np.square(signal))))
    floor = 10.0 ** (floor_db / 20.0)
    if not math.isfinite(rms) or rms <= floor:
        return np.clip(signal, -1.0, 1.0).astype(np.float32)
    peak = float(np.max(np.abs(signal)))
    gain = target_rms / rms
    if peak > 0.0:
        gain = min(gain, 0.999 / peak)
    return np.clip(signal * gain, -1.0, 1.0).astype(np.float32)


def spectrogram(
    samples: np.ndarray,
    config: ModemConfig | None = None,
    fft_size: int = 1024,
    hop: int = 256,
    max_frames: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Band-limited magnitude matrix, one row per short-time Hann FFT."""
    config = config or DEFAULT_CONFIG
    signal = np.asarray(samples, dtype=np.float32).ravel()
    if fft_size < 16 or hop < 1:
        raise ValueError("fft_size must be >= 16 and hop >= 1")
    padded = np.zeros(max(fft_size, signal.size), dtype=np.float32)
    padded[: signal.size] = signal
    frames = np.lib.stride_tricks.sliding_window_view(padded, fft_size)[::hop]
    frames = frames[:max_frames]
    window = np.hanning(fft_size).astype(np.float32)
    magnitudes = np.abs(np.fft.rfft(frames * window, axis=1))
    freqs = np.fft.rfftfreq(fft_size, 1.0 / config.sample_rate)
    band = (freqs >= config.band_low) & (freqs <= config.band_high)
    return freqs[band], magnitudes[:, band].astype(np.float32)


def tone_profile(
    samples: np.ndarray, config: ModemConfig | None = None
) -> list[tuple[float, float]]:
    """Return (frequency, share of band energy) sorted strongest first."""
    config = config or DEFAULT_CONFIG
    powers = goertzel_energies(samples, config)
    total = float(powers.sum())
    shares = powers / total if total > 0.0 else np.zeros_like(powers)
    pairs = [(config.tone_frequency(i), float(shares[i])) for i in range(TONE_COUNT)]
    return sorted(pairs, key=lambda item: -item[1])


def wav_bytes(samples: np.ndarray, sample_rate: int = 48000) -> bytes:
    """Serialise a float waveform as mono 16-bit PCM WAV."""
    signal = np.clip(np.asarray(samples, dtype=np.float64).ravel(), -1.0, 1.0)
    pcm = np.round(signal * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


def read_wav(data: bytes, sample_rate: int | None = None) -> np.ndarray:
    """Parse mono 16-bit PCM WAV bytes back to float samples."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise WavError("body is not a RIFF/WAVE file")
    try:
        with wave.open(io.BytesIO(data), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
    except (wave.Error, EOFError) as exc:
        raise WavError(f"unreadable WAV container: {exc}") from exc
    if channels != 1 or width != 2:
        raise WavError(f"need mono 16-bit PCM, got {channels} channels at {width * 8} bits")
    if sample_rate is not None and rate != sample_rate:
        raise WavError(f"sample rate {rate} Hz does not match the modem rate {sample_rate} Hz")
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


def encode_wav(
    payload: bytes,
    config: ModemConfig | None = None,
    parity: int = DEFAULT_PARITY,
    repeat: int = 1,
    public_key: bytes | None = None,
) -> bytes:
    """Macro: optional sealing, modulation and WAV serialisation."""
    config = config or DEFAULT_CONFIG
    body = payload
    if public_key is not None:
        from .crypto import seal

        body = seal(payload, public_key)
    waveform = modulate(body, config=config, parity=parity, repeat=repeat)
    return wav_bytes(waveform, config.sample_rate)


def decode_wav(
    data: bytes,
    config: ModemConfig | None = None,
    parity: int = DEFAULT_PARITY,
) -> DemodResult:
    """Macro: WAV parse and demodulation."""
    config = config or DEFAULT_CONFIG
    samples = read_wav(data, sample_rate=config.sample_rate)
    return demodulate(samples, config=config, parity=parity)
