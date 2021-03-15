"""Reed-Solomon coding over GF(2^8) and the AIRGAP01 frame container.

The codec is systematic: k message bytes followed by n - k parity bytes, which
is what the on-air framing wants - the first fourteen bytes of every frame can
be inspected before the payload has been accepted.  Field arithmetic uses the
primitive polynomial 0x11D with generator alpha = 2.

Decoding is the textbook pipeline: syndromes at alpha^0 .. alpha^(nsym-1), the
Berlekamp-Massey recurrence for the error locator, a Chien search for the error
positions and Forney's formula for the magnitudes.  A corrected block is
re-checked against its syndromes and a locator of degree above (n-k)/2 is
rejected before any correction is attempted.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from functools import lru_cache

GF_PRIMITIVE = 0x11D
GF_ORDER = 255
GF_SIZE = 256

MAGIC = b"AIRGAP01"
VERSION = 1
HEADER_SIZE = len(MAGIC) + 1 + 1 + 4
TRAILER_SIZE = 4
MAX_PAYLOAD = 64 * 1024
MAX_FRAME = HEADER_SIZE + MAX_PAYLOAD + TRAILER_SIZE
DEFAULT_PARITY = 32
BLOCK_SIZE = 255


class EccError(Exception):
    """Base class for coding and framing failures."""


class FrameError(EccError):
    """The container is malformed, truncated or carries an unknown version."""


class ChecksumError(FrameError):
    """The CRC32 in the trailer does not match the frame body."""


class UncorrectableError(EccError):
    """More symbol errors than the parity budget can repair."""


def _build_tables() -> tuple[tuple[int, ...], tuple[int, ...]]:
    exponent = [0] * (GF_ORDER * 2)
    logarithm = [0] * GF_SIZE
    value = 1
    for index in range(GF_ORDER):
        exponent[index] = value
        logarithm[value] = index
        value <<= 1
        if value & GF_SIZE:
            value ^= GF_PRIMITIVE
    for index in range(GF_ORDER, GF_ORDER * 2):
        exponent[index] = exponent[index - GF_ORDER]
    return tuple(exponent), tuple(logarithm)


_EXP, _LOG = _build_tables()


def gf_mul(left: int, right: int) -> int:
    """Multiply two field elements."""
    if left == 0 or right == 0:
        return 0
    return _EXP[_LOG[left] + _LOG[right]]


def gf_div(left: int, right: int) -> int:
    """Divide two field elements, raising on division by zero."""
    if right == 0:
        raise ZeroDivisionError("GF(2^8) division by zero")
    if left == 0:
        return 0
    return _EXP[(_LOG[left] - _LOG[right]) % GF_ORDER]


def gf_pow(value: int, power: int) -> int:
    """Raise a field element to an integer power (negative powers allowed)."""
    if power == 0:
        return 1
    if value == 0:
        return 0
    return _EXP[(_LOG[value] * power) % GF_ORDER]


def gf_inverse(value: int) -> int:
    """Multiplicative inverse of a non-zero field element."""
    if value == 0:
        raise ZeroDivisionError("GF(2^8) has no inverse for zero")
    return _EXP[GF_ORDER - _LOG[value]]


def _poly_eval_high(poly: list[int], value: int) -> int:
    """Evaluate coefficients stored highest degree first."""
    result = poly[0]
    for index in range(1, len(poly)):
        result = gf_mul(result, value) ^ poly[index]
    return result


def _poly_eval_low(poly: list[int], value: int) -> int:
    """Evaluate coefficients stored lowest degree first (Horner, reversed)."""
    result = 0
    for coefficient in reversed(poly):
        result = gf_mul(result, value) ^ coefficient
    return result


def _poly_mul(low: list[int], high: list[int]) -> list[int]:
    result = [0] * (len(low) + len(high) - 1)
    for left_index, left in enumerate(low):
        if left == 0:
            continue
        for right_index, right in enumerate(high):
            if right:
                result[left_index + right_index] ^= gf_mul(left, right)
    return result


def _poly_add_low(left: list[int], right: list[int]) -> list[int]:
    size = max(len(left), len(right))
    result = [0] * size
    for index, value in enumerate(left):
        result[index] ^= value
    for index, value in enumerate(right):
        result[index] ^= value
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def _poly_scale_shift(poly: list[int], scalar: int, shift: int) -> list[int]:
    return [0] * shift + [gf_mul(value, scalar) for value in poly]


def _derivative_low(poly: list[int]) -> list[int]:
    if len(poly) < 2:
        return [0]
    result = [0] * (len(poly) - 1)
    for power in range(1, len(poly)):
        if power & 1:
            result[power - 1] = poly[power]
    return result


def _generator_polynomial(parity: int) -> list[int]:
    """Highest-degree-first coefficients of prod(x - alpha^i), i = 0..parity-1."""
    generator = [1]
    for index in range(parity):
        factor = [1, gf_pow(2, index)]
        product = [0] * (len(generator) + 1)
        for position, coefficient in enumerate(generator):
            product[position] ^= coefficient
            product[position + 1] ^= gf_mul(coefficient, factor[1])
        generator = product
    return generator


def _syndromes(block: list[int], parity: int) -> list[int]:
    return [_poly_eval_high(block, gf_pow(2, index)) for index in range(parity)]


def _berlekamp_massey(syndromes: list[int], parity: int) -> list[int]:
    """Return the lowest-degree-first error locator, constant term one."""
    locator = [1]
    previous = [1]
    degree = 0
    shift = 1
    last_delta = 1
    for step in range(parity):
        delta = syndromes[step]
        for index in range(1, min(degree, len(locator) - 1) + 1):
            delta ^= gf_mul(locator[index], syndromes[step - index])
        if delta == 0:
            shift += 1
            continue
        candidate = _poly_add_low(
            locator, _poly_scale_shift(previous, gf_div(delta, last_delta), shift)
        )
        if 2 * degree <= step:
            degree = step + 1 - degree
            previous = locator
            last_delta = delta
            shift = 1
        else:
            shift += 1
        locator = candidate
    locator = locator[: degree + 1]
    if len(locator) - 1 != degree:
        raise UncorrectableError("locator degree does not match the recurrence")
    if degree > parity // 2:
        raise UncorrectableError(
            f"locator degree {degree} exceeds the correction radius {parity // 2}"
        )
    return locator


def _chien_positions(locator: list[int], block_len: int) -> list[int]:
    """Map the roots of the locator back to indexes inside the block."""
    positions = []
    for root in range(GF_ORDER):
        if _poly_eval_low(locator, gf_pow(2, root)) == 0:
            position = (root + block_len - 1) % GF_ORDER
            if position < block_len:
                positions.append(position)
    if len(positions) != len(locator) - 1:
        raise UncorrectableError(
            f"Chien search found {len(positions)} roots, expected {len(locator) - 1}"
        )
    return positions


def _forney(block: list[int], syndromes: list[int], positions: list[int], parity: int) -> list[int]:
    """Correct every located position with the Forney magnitude formula."""
    locator = [1]
    for position in positions:
        location = gf_pow(2, len(block) - 1 - position)
        locator = _poly_mul(locator, [1, location])
    omega = _poly_mul(syndromes, locator)[:parity]
    derivative = _derivative_low(locator)
    corrected = list(block)
    for position in positions:
        location = gf_pow(2, len(block) - 1 - position)
        inverse = gf_inverse(location)
        denominator = _poly_eval_low(derivative, inverse)
        if denominator == 0:
            raise UncorrectableError("degenerate locator in the Forney step")
        numerator = gf_mul(location, _poly_eval_low(omega, inverse))
        corrected[position] ^= gf_div(numerator, denominator)
    return corrected


class ReedSolomon:
    """A systematic (n, k) Reed-Solomon code over GF(2^8)."""

    def __init__(self, n: int = BLOCK_SIZE, k: int = 223) -> None:
        if not (1 <= k < n <= BLOCK_SIZE):
            raise ValueError(f"invalid Reed-Solomon geometry: n={n}, k={k}")
        self.n = n
        self.k = k
        self.parity = n - k
        self.generator = _generator_polynomial(self.parity)

    def encode(self, message: bytes) -> bytes:
        """Return the systematic codeword for a k-byte message."""
        if len(message) != self.k:
            raise ValueError(f"message must be exactly {self.k} bytes, got {len(message)}")
        work = list(message) + [0] * self.parity
        for index in range(self.k):
            coefficient = work[index]
            if coefficient == 0:
                continue
            for offset in range(1, len(self.generator)):
                work[index + offset] ^= gf_mul(self.generator[offset], coefficient)
        return bytes(message) + bytes(work[self.k:])

    def decode(self, codeword: bytes) -> tuple[bytes, int]:
        """Correct a codeword and return (message, corrected_symbols)."""
        if len(codeword) != self.n:
            raise ValueError(f"codeword must be exactly {self.n} bytes, got {len(codeword)}")
        block = list(codeword)
        syndromes = _syndromes(block, self.parity)
        if max(syndromes) == 0:
            return bytes(block[: self.k]), 0
        locator = _berlekamp_massey(syndromes, self.parity)
        positions = _chien_positions(locator, len(block))
        if not positions:
            raise UncorrectableError("non-zero syndromes but no error positions")
        corrected = _forney(block, syndromes, positions, self.parity)
        if max(_syndromes(corrected, self.parity)) != 0:
            raise UncorrectableError("correction failed the syndrome post-check")
        return bytes(corrected[: self.k]), len(positions)


@lru_cache(maxsize=16)
def _codec(n: int, k: int) -> ReedSolomon:
    return ReedSolomon(n, k)


def block_geometry(parity: int) -> tuple[int, int]:
    """Return (n, k) for a 255-byte block with the requested parity."""
    if parity < 2 or parity > 128 or parity % 2:
        raise ValueError("parity must be an even integer between 2 and 128")
    return BLOCK_SIZE, BLOCK_SIZE - parity


def rs_encode(data: bytes, parity: int = DEFAULT_PARITY) -> bytes:
    """Encode data into 255-byte codeword blocks, zero padding the tail."""
    n, k = block_geometry(parity)
    codec = _codec(n, k)
    output = bytearray()
    for offset in range(0, len(data), k):
        chunk = data[offset: offset + k]
        chunk = chunk + bytes(k - len(chunk))
        output += codec.encode(chunk)
    return bytes(output)


def rs_decode(
    data: bytes,
    parity: int = DEFAULT_PARITY,
    length: int | None = None,
) -> tuple[bytes, int]:
    """Decode full blocks and return (message, corrected_symbols).

    The length argument trims the zero padding of the final block when the
    caller kept the original message size.
    """
    n, k = block_geometry(parity)
    if len(data) % n:
        raise ValueError(f"encoded length {len(data)} is not a multiple of {n}")
    codec = _codec(n, k)
    output = bytearray()
    corrected = 0
    for offset in range(0, len(data), n):
        message, fixes = codec.decode(data[offset: offset + n])
        output += message
        corrected += fixes
    if length is not None:
        if length > len(output):
            raise FrameError(f"decoded {len(output)} bytes but {length} were requested")
        return bytes(output[:length]), corrected
    return bytes(output), corrected


def decode_first_block(encoded: bytes, parity: int = DEFAULT_PARITY) -> tuple[bytes, int]:
    """Decode the leading block so the frame header can be inspected."""
    n, _ = block_geometry(parity)
    if len(encoded) < n:
        raise FrameError(f"need a full {n}-byte block, got {len(encoded)} bytes")
    return _codec(n, n - parity).decode(encoded[:n])


def build_frame(payload: bytes, flags: int = 0) -> bytes:
    """Build the plain frame: magic, version, flags, length, payload, CRC32."""
    if len(payload) > MAX_PAYLOAD:
        raise FrameError(f"payload of {len(payload)} bytes exceeds the {MAX_PAYLOAD} byte cap")
    if not 0 <= flags <= 0xFF:
        raise FrameError("flags must fit in one byte")
    header = MAGIC + bytes((VERSION, flags)) + struct.pack(">I", len(payload))
    body = header + payload
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack(">I", crc)


@dataclass(frozen=True)
class FrameHeader:
    """Parsed fixed-size frame header."""

    version: int
    flags: int
    payload_len: int

    @property
    def total_len(self) -> int:
        return HEADER_SIZE + self.payload_len + TRAILER_SIZE


def parse_header(raw: bytes) -> FrameHeader:
    """Validate the first fourteen bytes of a frame and return the header."""
    if len(raw) < HEADER_SIZE:
        raise FrameError(f"header needs {HEADER_SIZE} bytes, got {len(raw)}")
    if raw[: len(MAGIC)] != MAGIC:
        raise FrameError("bad frame magic")
    version = raw[len(MAGIC)]
    flags = raw[len(MAGIC) + 1]
    payload_len = struct.unpack(">I", raw[len(MAGIC) + 2: HEADER_SIZE])[0]
    if version != VERSION:
        raise FrameError(f"unsupported frame version {version}")
    if payload_len > MAX_PAYLOAD:
        raise FrameError(f"declared payload length {payload_len} exceeds {MAX_PAYLOAD}")
    return FrameHeader(version=version, flags=flags, payload_len=payload_len)


@dataclass(frozen=True)
class DecodedFrame:
    """A validated frame plus the repair statistics of the RS layer."""

    payload: bytes
    flags: int
    version: int
    corrected_symbols: int

    @property
    def crc32(self) -> int:
        return zlib.crc32(self.payload) & 0xFFFFFFFF


def pack_frame(payload: bytes, parity: int = DEFAULT_PARITY, flags: int = 0) -> bytes:
    """Build a frame and protect it with Reed-Solomon parity."""
    return rs_encode(build_frame(payload, flags=flags), parity)


def unpack_frame(encoded: bytes, parity: int = DEFAULT_PARITY) -> DecodedFrame:
    """Decode an RS-protected frame, validating magic, version, length and CRC."""
    n, _ = block_geometry(parity)
    k = n - parity
    if len(encoded) < n:
        raise FrameError(f"encoded frame needs at least one {n}-byte block")
    if len(encoded) % n:
        raise FrameError(f"encoded frame length {len(encoded)} is not a multiple of {n}")
    first, corrected = decode_first_block(encoded, parity)
    header = parse_header(first)
    total = header.total_len
    blocks = (total + k - 1) // k
    needed = blocks * n
    if len(encoded) < needed:
        raise FrameError(f"frame declares {total} bytes but only {len(encoded)} are present")
    codec = _codec(n, k)
    raw = bytearray(first)
    for block_index in range(1, blocks):
        message, fixes = codec.decode(encoded[block_index * n: (block_index + 1) * n])
        raw += message
        corrected += fixes
    frame = bytes(raw[:total])
    header = parse_header(frame)
    body, trailer = frame[:-TRAILER_SIZE], frame[-TRAILER_SIZE:]
    expected = struct.unpack(">I", trailer)[0]
    actual = zlib.crc32(body) & 0xFFFFFFFF
    if expected != actual:
        raise ChecksumError(f"crc32 mismatch: frame says {expected:08x}, computed {actual:08x}")
    payload = frame[HEADER_SIZE: HEADER_SIZE + header.payload_len]
    return DecodedFrame(
        payload=payload,
        flags=header.flags,
        version=header.version,
        corrected_symbols=corrected,
    )
