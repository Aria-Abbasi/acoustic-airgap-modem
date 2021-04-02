"""Reed-Solomon and AIRGAP01 framing: radii, chunking and validation."""

from __future__ import annotations

import numpy as np
import pytest

from modem.ecc import (
    ChecksumError,
    FrameError,
    UncorrectableError,
    build_frame,
    pack_frame,
    parse_header,
    rs_decode,
    rs_encode,
    unpack_frame,
)


def test_rs_roundtrip_across_geometries(make_payload):
    for parity in (8, 16, 32, 48):
        data = make_payload(255 - parity, seed=parity)
        encoded = rs_encode(data, parity)
        assert len(encoded) == 255
        decoded, corrected = rs_decode(encoded, parity)
        assert decoded[: len(data)] == data
        assert corrected == 0


def test_rs_corrects_exactly_radius(config, make_payload):
    parity = 32
    data = make_payload(255 - parity, seed=41)
    encoded = bytearray(rs_encode(data, parity)[:255])
    rng = np.random.default_rng(41)
    positions = rng.choice(255, parity // 2, replace=False)
    for position in positions:
        encoded[position] ^= int(rng.integers(1, 256))
    decoded, corrected = rs_decode(bytes(encoded), parity)
    assert decoded[: len(data)] == data
    assert corrected == parity // 2


def test_rs_rejects_beyond_radius(make_payload):
    parity = 32
    data = make_payload(255 - parity, seed=77)
    encoded = bytearray(rs_encode(data, parity)[:255])
    rng = np.random.default_rng(77)
    for position in rng.choice(255, parity // 2 + 1, replace=False):
        encoded[position] ^= int(rng.integers(1, 256))
    with pytest.raises(UncorrectableError):
        rs_decode(bytes(encoded), parity)


def test_rs_blocks_long_payloads(make_payload):
    data = make_payload(700, seed=9)
    encoded = rs_encode(data, 32)
    assert len(encoded) == 4 * 255
    decoded, corrected = rs_decode(encoded, 32, length=len(data))
    assert decoded == data
    assert corrected == 0


def test_frame_roundtrip_and_checksum(make_payload):
    payload = make_payload(300, seed=5)
    frame = build_frame(payload, flags=3)
    header = parse_header(frame)
    assert header.version == 1
    assert header.flags == 3
    assert header.payload_len == len(payload)
    encoded = pack_frame(payload, parity=32, flags=3)
    decoded = unpack_frame(encoded, parity=32)
    assert decoded.payload == payload
    assert decoded.flags == 3
    assert decoded.corrected_symbols == 0


def test_frame_rejects_bad_magic_version_length(make_payload):
    payload = make_payload(64, seed=6)
    frame = build_frame(payload)
    bad_magic = bytearray(frame)
    bad_magic[0] ^= 0xFF
    with pytest.raises(FrameError):
        parse_header(bytes(bad_magic))
    bad_version = bytearray(frame)
    bad_version[8] = 9
    with pytest.raises(FrameError):
        parse_header(bytes(bad_version))
    bad_length = bytearray(frame)
    bad_length[10:14] = (64 * 1024 + 1).to_bytes(4, "big")
    with pytest.raises(FrameError):
        parse_header(bytes(bad_length))
    corrupted = bytearray(build_frame(payload))
    corrupted[20] ^= 0x01
    with pytest.raises(ChecksumError):
        unpack_frame(rs_encode(bytes(corrupted), 32), parity=32)
    protected = bytearray(pack_frame(payload))
    for position in (10, 200):
        protected[position] ^= 0x5A
    assert unpack_frame(bytes(protected), parity=32).payload == payload
