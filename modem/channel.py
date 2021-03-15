"""Channel simulator used by the tests, the CLI selftest and /api/simulate.

Everything here is deterministic given a seed and a signal length, so a failing
round-trip can be replayed byte for byte.  Delays are in seconds and are
converted with the modem sample rate rather than assumed to be whole samples.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np


def _as_float(samples: np.ndarray) -> np.ndarray:
    return np.asarray(samples, dtype=np.float64).ravel()


def signal_power(samples: np.ndarray) -> float:
    """Mean square of a real waveform."""
    signal = _as_float(samples)
    return float(np.mean(np.square(signal))) if signal.size else 0.0


def add_awgn(
    samples: np.ndarray,
    snr_db: float,
    sample_rate: int = 48000,
    seed: int | None = None,
) -> np.ndarray:
    """Add white Gaussian noise at the requested in-band SNR."""
    signal = _as_float(samples)
    power = signal_power(signal)
    if power <= 0.0:
        rng = np.random.default_rng(seed)
        return rng.standard_normal(signal.size).astype(np.float32)
    noise_power = power / (10.0 ** (snr_db / 10.0))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(signal.size) * np.sqrt(noise_power)
    return (signal + noise).astype(np.float32)


def attenuate(samples: np.ndarray, gain: float) -> np.ndarray:
    """Multiply by a linear gain."""
    if gain < 0.0:
        raise ValueError("gain must be non-negative")
    return (_as_float(samples) * float(gain)).astype(np.float32)


def clip(samples: np.ndarray, limit: float = 1.0) -> np.ndarray:
    """Hard-limit a waveform, as a cheap microphone preamp would."""
    if limit <= 0.0:
        raise ValueError("limit must be positive")
    return np.clip(_as_float(samples), -limit, limit).astype(np.float32)


@dataclass(frozen=True)
class EchoTap:
    """One reflection: delay in seconds and linear amplitude."""

    delay_s: float
    gain: float


DEFAULT_TAPS: tuple[EchoTap, ...] = (EchoTap(0.012, 0.35), EchoTap(0.037, 0.22))


def apply_echo(
    samples: np.ndarray,
    taps: Sequence[EchoTap] | Iterable[tuple[float, float]] = DEFAULT_TAPS,
    sample_rate: int = 48000,
) -> np.ndarray:
    """Sum delayed copies of the signal: y[n] = x[n] + sum g_i x[n - d_i]."""
    signal = _as_float(samples)
    output = signal.copy()
    for tap in taps:
        delay, gain = (tap.delay_s, tap.gain) if isinstance(tap, EchoTap) else tap
        if delay < 0.0:
            raise ValueError("echo delay must be non-negative")
        offset = int(round(delay * sample_rate))
        if offset <= 0 or offset >= signal.size:
            continue
        output[offset:] += gain * signal[:-offset]
    return output.astype(np.float32)


@dataclass(frozen=True)
class ChannelSpec:
    """A reproducible chain of impairments."""

    snr_db: float | None = None
    taps: tuple[EchoTap, ...] = field(default_factory=lambda: DEFAULT_TAPS)
    gain: float = 1.0
    seed: int = 7
    sample_rate: int = 48000
    use_echo: bool = True

    def apply(self, samples: np.ndarray, limit: float = 1.0) -> np.ndarray:
        signal = attenuate(samples, self.gain)
        if self.use_echo and self.taps:
            signal = apply_echo(signal, self.taps, self.sample_rate)
        if self.snr_db is not None:
            signal = add_awgn(signal, self.snr_db, self.sample_rate, self.seed)
        return clip(signal, limit)
