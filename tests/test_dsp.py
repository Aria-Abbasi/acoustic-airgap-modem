"""Tone plan, detectors, AGC, preamble sync and the WAV path."""

from __future__ import annotations

import numpy as np
import pytest

from modem.dsp import (
    TONE_COUNT,
    ConfigError,
    ModemConfig,
    encode_wav,
    fft_energies,
    find_sync,
    goertzel_energies,
    normalise_agc,
    read_wav,
    spectrogram,
    wav_bytes,
)


def test_tone_plan_stays_inside_the_band(config):
    tones = [config.tone_frequency(index) for index in range(TONE_COUNT)]
    assert len(tones) == 8
    assert all(config.band_low < tone < config.band_high for tone in tones)
    steps = np.diff(tones)
    assert np.allclose(steps, config.tone_spacing)
    assert config.symbol_samples == 300
    assert config.sample_rate == 48000
    assert config.bits_per_symbol == 3


def test_config_rejects_out_of_band_plans():
    with pytest.raises(ConfigError):
        ModemConfig(band_high=26_000.0)
    with pytest.raises(ConfigError):
        ModemConfig(band_low=18_000.0, band_high=18_600.0)
    with pytest.raises(ConfigError):
        ModemConfig(sync_threshold=0.0)


def test_goertzel_agrees_with_rfft(config):
    length = 4800
    time = np.arange(length) / config.sample_rate
    buffer = np.zeros(length, dtype=np.float64)
    for index in range(TONE_COUNT):
        buffer += (0.05 + 0.01 * index) * np.sin(
            2.0 * np.pi * config.tone_frequency(index) * time + 0.4 * index
        )
    goertzel = goertzel_energies(buffer, config)
    spectrum = fft_energies(buffer, config)
    assert np.all(goertzel > 0.0)
    relative_error = np.abs(spectrum - goertzel) / goertzel
    assert relative_error.max() < 0.05
    assert set(np.argsort(goertzel)[-3:]) == {5, 6, 7}


def test_agc_handles_silence_and_clipping():
    silence = np.zeros(512, dtype=np.float32)
    quiet = normalise_agc(silence)
    assert quiet.shape == silence.shape
    assert np.all(np.isfinite(quiet))
    clipped = np.full(512, 4.0, dtype=np.float32)
    limited = normalise_agc(clipped)
    assert np.all(np.isfinite(limited))
    assert np.max(np.abs(limited)) <= 1.0
    tone = 0.01 * np.sin(np.linspace(0.0, 12.0, 512))
    assert np.max(np.abs(normalise_agc(tone))) >= 0.19


def test_sync_finds_burst_at_every_start_offset(config, make_payload):
    payload = make_payload(32, seed=17)
    samples = read_wav(encode_wav(payload, config), config.sample_rate)
    for offset_symbols in (0, 1, 2):
        shift = offset_symbols * config.symbol_samples
        rng = np.random.default_rng(offset_symbols)
        lead = rng.standard_normal(shift + config.symbol_samples).astype(np.float32) * 0.01
        signal = np.concatenate([lead, samples])
        hits = find_sync(signal, config)
        assert hits, "no preamble candidates were scored"
        best = hits[0]
        assert best.confidence >= config.sync_threshold
        assert abs(best.offset - (shift + config.symbol_samples)) <= 6


def test_wav_and_spectrogram_shape(config):
    time = np.arange(24_000) / config.sample_rate
    samples = np.sin(2.0 * np.pi * 19_000.0 * time).astype(np.float32)
    restored = read_wav(wav_bytes(samples, config.sample_rate), config.sample_rate)
    assert restored.size == samples.size
    assert np.max(np.abs(restored - samples)) < 0.002
    freqs, magnitudes = spectrogram(samples, config)
    assert magnitudes.ndim == 2
    assert magnitudes.shape[1] == freqs.size
    assert freqs.min() >= config.band_low
    assert freqs.max() <= config.band_high
    peak = freqs[int(np.argmax(magnitudes.max(axis=0)))]
    assert abs(peak - 19_000.0) <= 50.0
