"""End-to-end WAV round-trips through the simulated acoustic channel."""

from __future__ import annotations

import numpy as np
import pytest

from modem.channel import EchoTap, add_awgn, apply_echo, attenuate, clip
from modem.dsp import decode_wav, demodulate, encode_wav, read_wav
from modem.ecc import FrameError, UncorrectableError


@pytest.mark.parametrize("size", [16, 512, 4096])
def test_clean_roundtrip(size, config, make_payload):
    payload = make_payload(size, seed=size)
    wav = encode_wav(payload, config, parity=32)
    result = decode_wav(wav, config, parity=32)
    assert result.payload == payload
    assert result.sync_confidence >= config.sync_threshold
    assert result.symbol_count > 0


@pytest.mark.parametrize("snr_db, parity", [(12.0, 32), (6.0, 32), (3.0, 48)])
def test_awgn_recovery(snr_db, parity, config, make_payload):
    payload = make_payload(96, seed=int(snr_db))
    wav = encode_wav(payload, config, parity=parity)
    samples = read_wav(wav, config.sample_rate)
    noisy = add_awgn(samples, snr_db, config.sample_rate, seed=int(snr_db * 10))
    try:
        result = demodulate(noisy, config, parity=parity)
    except (UncorrectableError, FrameError):
        assert snr_db <= 3.0, "the link should hold at 6 dB and above"
        return
    assert result.payload == payload


def test_echo_taps_and_attenuation(config, make_payload):
    payload = make_payload(128, seed=23)
    samples = read_wav(encode_wav(payload, config, parity=32), config.sample_rate)
    taps = (EchoTap(0.012, 0.35), EchoTap(0.037, 0.22))
    impaired = apply_echo(attenuate(samples, 0.5), taps, config.sample_rate)
    noisy = add_awgn(clip(impaired, 1.0), 6.0, config.sample_rate, seed=3)
    result = demodulate(noisy, config, parity=32)
    assert result.payload == payload
    assert np.isfinite(result.sync_confidence)


def test_wrong_parity_never_returns_a_bad_payload(config, make_payload):
    payload = make_payload(64, seed=31)
    samples = read_wav(encode_wav(payload, config, parity=48), config.sample_rate)
    try:
        result = demodulate(samples, config, parity=16)
    except (UncorrectableError, FrameError):
        return
    assert result.payload == payload
