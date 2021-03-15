"""Sealed payloads: X25519, HKDF-SHA256 and ChaCha20-Poly1305.

The blob layout is fixed so a receiver can pull the ephemeral key off the wire
before it knows anything else: ephemeral public key (32) || nonce (12) ||
ciphertext with its Poly1305 tag.  The frame magic is the associated data, so a
sealed blob cannot be lifted into a different container version.
"""

from __future__ import annotations

import os

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .ecc import MAGIC

EPHEMERAL_SIZE = 32
NONCE_SIZE = 12
TAG_SIZE = 16
MIN_BLOB = EPHEMERAL_SIZE + NONCE_SIZE + TAG_SIZE
INFO = b"airgap01/sealed-payload/v1"


class CryptoError(ValueError):
    """Base class for key handling and envelope failures."""


class AuthenticationError(CryptoError):
    """The Poly1305 tag did not verify for this key and container."""


def generate_keypair() -> tuple[bytes, bytes]:
    """Return (private_bytes, public_bytes) for a fresh X25519 identity."""
    private = X25519PrivateKey.generate()
    private_bytes = private.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_bytes = private.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return private_bytes, public_bytes


def _private_key(material: bytes | X25519PrivateKey) -> X25519PrivateKey:
    if isinstance(material, X25519PrivateKey):
        return material
    if len(material) != 32:
        raise CryptoError(f"an X25519 private key is 32 bytes, got {len(material)}")
    return X25519PrivateKey.from_private_bytes(bytes(material))


def _public_key(material: bytes | X25519PublicKey) -> X25519PublicKey:
    if isinstance(material, X25519PublicKey):
        return material
    if len(material) != 32:
        raise CryptoError(f"an X25519 public key is 32 bytes, got {len(material)}")
    return X25519PublicKey.from_public_bytes(bytes(material))


def _derive(shared_secret: bytes, salt: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=INFO).derive(shared_secret)


def seal(
    payload: bytes,
    recipient_public_key: bytes | X25519PublicKey,
    associated_data: bytes = MAGIC,
) -> bytes:
    """Wrap a payload for one recipient and return the envelope blob."""
    recipient = _public_key(recipient_public_key)
    ephemeral = X25519PrivateKey.generate()
    ephemeral_public = ephemeral.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    recipient_raw = recipient.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    key = _derive(ephemeral.exchange(recipient), salt=ephemeral_public + recipient_raw)
    nonce = os.urandom(NONCE_SIZE)
    ciphertext = ChaCha20Poly1305(key).encrypt(nonce, payload, associated_data)
    return ephemeral_public + nonce + ciphertext


def open_sealed(
    blob: bytes,
    private_key: bytes | X25519PrivateKey,
    associated_data: bytes = MAGIC,
) -> bytes:
    """Unwrap an envelope blob, raising AuthenticationError on any mismatch."""
    if len(blob) < MIN_BLOB:
        raise CryptoError(f"sealed blob is {len(blob)} bytes, need at least {MIN_BLOB}")
    ephemeral_public = blob[:EPHEMERAL_SIZE]
    nonce = blob[EPHEMERAL_SIZE:EPHEMERAL_SIZE + NONCE_SIZE]
    ciphertext = blob[EPHEMERAL_SIZE + NONCE_SIZE:]
    identity = _private_key(private_key)
    identity_raw = identity.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    try:
        peer = X25519PublicKey.from_public_bytes(ephemeral_public)
        key = _derive(identity.exchange(peer), salt=ephemeral_public + identity_raw)
        return ChaCha20Poly1305(key).decrypt(nonce, ciphertext, associated_data)
    except (InvalidTag, ValueError) as exc:
        raise AuthenticationError("sealed blob did not authenticate for this key") from exc
