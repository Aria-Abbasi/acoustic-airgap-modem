"""Shared fixtures: deterministic payloads and the canary modem configuration."""

from __future__ import annotations

import numpy as np
import pytest

from modem.dsp import ModemConfig


@pytest.fixture(scope="session")
def config() -> ModemConfig:
    return ModemConfig()


@pytest.fixture(scope="session")
def make_payload():
    def build(size: int, seed: int = 0) -> bytes:
        rng = np.random.default_rng(seed)
        return bytes(rng.integers(0, 256, size, dtype=np.uint8))

    return build
