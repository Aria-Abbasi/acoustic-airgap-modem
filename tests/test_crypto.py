"""Sealed payload envelopes: key agreement, authentication and tamper rejection."""

from __future__ import annotations

import pytest

from modem.crypto import (
    AuthenticationError,
    generate_keypair,
    open_sealed,
    seal,
)


def test_seal_and_open_roundtrip() -> None:
    private, public = generate_keypair()
    payload = b"field rotation key material"
    sealed = seal(payload, public)
    assert len(sealed) == 32 + 12 + len(payload) + 16
    assert sealed != payload
    assert open_sealed(sealed, private) == payload


def test_each_seal_uses_a_fresh_ephemeral_key() -> None:
    private, public = generate_keypair()
    first = seal(b"same plaintext", public)
    second = seal(b"same plaintext", public)
    assert first[:32] != second[:32]
    assert first != second
    assert open_sealed(first, private) == open_sealed(second, private) == b"same plaintext"


def test_tampered_ciphertext_is_rejected() -> None:
    private, public = generate_keypair()
    sealed = bytearray(seal(b"integrity matters", public))
    sealed[-1] ^= 0x01
    with pytest.raises(AuthenticationError):
        open_sealed(bytes(sealed), private)


def test_tampered_ephemeral_key_is_rejected() -> None:
    private, public = generate_keypair()
    sealed = bytearray(seal(b"header matters", public))
    sealed[0] ^= 0xFF
    with pytest.raises((AuthenticationError, ValueError)):
        open_sealed(bytes(sealed), private)


def test_wrong_recipient_cannot_open() -> None:
    _, public = generate_keypair()
    other_private, _ = generate_keypair()
    sealed = seal(b"for someone else", public)
    with pytest.raises(AuthenticationError):
        open_sealed(sealed, other_private)


def test_truncated_blob_is_rejected() -> None:
    private, public = generate_keypair()
    sealed = seal(b"short", public)
    for cut in (0, 5, 31, 44):
        with pytest.raises(ValueError):
            open_sealed(sealed[:cut], private)


def test_keypair_material_has_the_expected_shape() -> None:
    first_private, first_public = generate_keypair()
    second_private, second_public = generate_keypair()
    assert len(first_private) == len(first_public) == 32
    assert first_private != second_private
    assert first_public != second_public
