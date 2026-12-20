"""Ports of the libImmCore libCompression/basic primitives used by the IMM
paint-stroke streams:

* ``piQuantize`` (bitsN / ibitsN, scalar and vector)
* ``piPredictors`` (Size_1_Order_1, Size_2_Order_1, Size_3_Order_1,
  Size_3_Order_2 with ZigZag encodeSigned)
* ``piTransforms::piNormal`` polar / ipolar
* ``piBitInterlacer`` interlace{8,16} / deinterlace{8,16} (numpy-vectorized)
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

PI_F = 3.1415927  # the float constant used by piTransforms.cpp


# ===========================================================================
# piQuantize
# ===========================================================================

def _trunc(x: float) -> int:
    """C-style int cast (truncate toward zero)."""
    return int(x)


def quantize_scalar(v: float, scale: float) -> int:
    """``int(0.5 + scale*v)`` -- C truncation semantics."""
    return _trunc(0.5 + scale * float(v))


def bits8(v: float) -> int:
    return quantize_scalar(v, 255.0)


def bits10(v: float) -> int:
    return quantize_scalar(v, 1023.0)


def bits12(v: float) -> int:
    return quantize_scalar(v, 4095.0)


def bits15(v: float) -> int:
    return quantize_scalar(v, 32767.0)


def bits15_vec3(v: Sequence[float]) -> Tuple[int, int, int]:
    return (bits15(v[0]), bits15(v[1]), bits15(v[2]))


def bits12_vec3(v: Sequence[float]) -> Tuple[int, int, int]:
    return (bits12(v[0]), bits12(v[1]), bits12(v[2]))


def bits10_vec2(v: Sequence[float]) -> Tuple[int, int]:
    return (bits10(v[0]), bits10(v[1]))


def bits10_vec3(v: Sequence[float]) -> Tuple[int, int, int]:
    return (bits10(v[0]), bits10(v[1]), bits10(v[2]))


def ibits8(v: int) -> float:
    return float(v) / 255.0


def ibits10(v: int) -> float:
    return float(v) / 1023.0


def ibits12(v: int) -> float:
    return float(v) / 4095.0


def ibits15(v: int) -> float:
    return float(v) / 32767.0


def ibits15_vec3(v: Sequence[int]) -> Tuple[float, float, float]:
    return (ibits15(v[0]), ibits15(v[1]), ibits15(v[2]))


def ibits12_vec3(v: Sequence[int]) -> Tuple[float, float, float]:
    return (ibits12(v[0]), ibits12(v[1]), ibits12(v[2]))


def ibits10_vec2(v: Sequence[int]) -> Tuple[float, float]:
    return (ibits10(v[0]), ibits10(v[1]))


def ibits10_vec3(v: Sequence[int]) -> Tuple[float, float, float]:
    return (ibits10(v[0]), ibits10(v[1]), ibits10(v[2]))


# ===========================================================================
# ZigZag (piPredictors.cpp static helpers)
# ===========================================================================

def encode_signed(n: int) -> int:
    """0->0, 1->1, -1->2, 2->3, -2->4, ..."""
    n = int(n)
    return (n << 1) - 1 if n > 0 else ((-n) << 1)


def decode_signed(n: int) -> int:
    """0->0, 1->1, 2->-1, 3->2, 4->-2, ..."""
    val = (int(n) + 1) >> 1
    return val if (n & 1) == 1 else -val


# ===========================================================================
# piPredictors
# ===========================================================================

class Size1Order1:
    """Scalar Order_1 predictor.  ``encode`` returns the raw value on its very
    first call (mNum<=1), the ZigZag error afterwards; ``decode`` mirrors it."""

    __slots__ = ("m_num", "prev")

    def __init__(self) -> None:
        self.m_num = 0
        self.prev = 0

    def reset(self, qval: int) -> None:
        self.m_num = 1
        self.prev = int(qval)

    def encode(self, qval: int) -> int:
        qval = int(qval)
        self.m_num += 1
        err = qval - self.prev
        self.prev = qval
        if self.m_num <= 1:
            return qval
        return encode_signed(err)

    def decode(self, s: int) -> int:
        self.m_num += 1
        if self.m_num > 1:
            err = decode_signed(s)
            qval = self.prev + err
            self.prev = qval
            return qval
        self.prev = s
        return s


class _VecOrder1Base:
    __slots__ = ("m_num", "prev")

    def __init__(self, dim: int) -> None:
        self.m_num = 0
        self.prev = (0,) * dim

    def _encode(self, qval: Sequence[int], enc) -> Tuple[int, ...]:
        qval = tuple(int(v) for v in qval)
        self.m_num += 1
        err = tuple(qval[i] - self.prev[i] for i in range(len(qval)))
        self.prev = qval
        if self.m_num <= 1:
            return qval
        return tuple(enc(err))

    def _decode(self, s: Sequence[int], dec) -> Tuple[int, ...]:
        s = tuple(int(v) for v in s)
        self.m_num += 1
        if self.m_num > 1:
            err = dec(s)
            qval = tuple(self.prev[i] + err[i] for i in range(len(s)))
            self.prev = qval
            return qval
        self.prev = s
        return s


class Size2Order1(_VecOrder1Base):
    def __init__(self) -> None:
        super().__init__(2)

    def reset(self, qval: Sequence[int]) -> None:
        self.m_num = 1
        self.prev = (int(qval[0]), int(qval[1]))

    def encode(self, qval: Sequence[int]) -> Tuple[int, int]:
        return self._encode(qval, lambda e: (encode_signed(e[0]), encode_signed(e[1])))

    def decode(self, s: Sequence[int]) -> Tuple[int, int]:
        return self._decode(s, lambda e: (decode_signed(e[0]), decode_signed(e[1])))


class Size3Order1(_VecOrder1Base):
    def __init__(self) -> None:
        super().__init__(3)

    def reset(self, qval: Sequence[int]) -> None:
        self.m_num = 1
        self.prev = (int(qval[0]), int(qval[1]), int(qval[2]))

    def encode(self, qval: Sequence[int]) -> Tuple[int, int, int]:
        return self._encode(qval, lambda e: (encode_signed(e[0]), encode_signed(e[1]),
                                             encode_signed(e[2])))

    def decode(self, s: Sequence[int]) -> Tuple[int, int, int]:
        return self._decode(s, lambda e: (decode_signed(e[0]), decode_signed(e[1]),
                                          decode_signed(e[2])))


class Size3Order2:
    """3-channel Order_2 (linear) predictor."""

    __slots__ = ("m_num", "prev", "prev2")

    def __init__(self) -> None:
        self.m_num = 0
        self.prev = (0, 0, 0)
        self.prev2 = (0, 0, 0)

    def reset(self, qval: Sequence[int]) -> None:
        self.m_num = 1
        self.prev2 = (0, 0, 0)
        self.prev = (int(qval[0]), int(qval[1]), int(qval[2]))

    def encode(self, qval: Sequence[int]) -> Tuple[int, int, int]:
        qval = (int(qval[0]), int(qval[1]), int(qval[2]))
        self.m_num += 1
        if self.m_num == 1:
            self.prev2 = self.prev
            self.prev = qval
            return qval
        if self.m_num == 2:
            pval = self.prev
        else:
            pval = tuple(2 * self.prev[i] - self.prev2[i] for i in range(3))
        err = tuple(qval[i] - pval[i] for i in range(3))
        self.prev2 = self.prev
        self.prev = qval
        return (encode_signed(err[0]), encode_signed(err[1]), encode_signed(err[2]))

    def decode(self, s: Sequence[int]) -> Tuple[int, int, int]:
        s = (int(s[0]), int(s[1]), int(s[2]))
        self.m_num += 1
        if self.m_num > 2:
            err = (decode_signed(s[0]), decode_signed(s[1]), decode_signed(s[2]))
            pval = tuple(2 * self.prev[i] - self.prev2[i] for i in range(3))
            qval = tuple(pval[i] + err[i] for i in range(3))
            self.prev2 = self.prev
            self.prev = qval
            return qval
        if self.m_num > 1:
            err = (decode_signed(s[0]), decode_signed(s[1]), decode_signed(s[2]))
            pval = self.prev
            qval = tuple(pval[i] + err[i] for i in range(3))
            self.prev2 = self.prev
            self.prev = qval
            return qval
        self.prev2 = self.prev
        self.prev = s
        return s


# ===========================================================================
# piTransforms::piNormal polar / ipolar
# ===========================================================================

def polar(v: Sequence[float]) -> Tuple[float, float]:
    """``piNormal::polar``: (0.5 + 0.5*atan2(x,z)/pi, acos(y)/pi)."""
    y = min(1.0, max(-1.0, float(v[1])))
    return (0.5 + 0.5 * math.atan2(float(v[0]), float(v[2])) / PI_F,
            math.acos(y) / PI_F)


def ipolar(v: Sequence[float]) -> Tuple[float, float, float]:
    """``piNormal::ipolar``: a1 = pi*(-1+2x), a2 = pi*y;
    (sin(a2)*sin(a1), cos(a2), sin(a2)*cos(a1))."""
    a1 = PI_F * (-1.0 + 2.0 * float(v[0]))
    a2 = PI_F * float(v[1])
    return (math.sin(a2) * math.sin(a1), math.cos(a2), math.sin(a2) * math.cos(a1))


# ===========================================================================
# piBitInterlacer (numpy vectorized)
# ===========================================================================

def interlace(data: np.ndarray, num_points: int, num_channels: int,
              num_bits: int) -> bytes:
    """``piBitInterlacer::interlace8/16`` (identical algorithm).

    ``data`` is an array of ``num_points*num_channels`` unsigned values
    (dtype uint8 or uint16; values must fit in ``num_bits``).
    Bit order: for b in 0..numBits-1, for j in 0..numChannels-1, for i in
    0..numPoints-1, emit LSB-first; trailing zero bytes are stripped.
    """
    if num_points == 0:
        return b""
    d = np.asarray(data, dtype=np.uint64).reshape(num_points, num_channels)
    total_bits = num_points * num_channels * num_bits
    # k iterates: (b, j, i) with i fastest, then j, then b:
    # k = ((b*numChannels)+j)*numPoints + i
    k = np.arange(total_bits, dtype=np.int64)
    k_i = k % num_points
    k_j = (k // num_points) % num_channels
    k_b = k // (num_points * num_channels)
    bits = (d[k_i, k_j] >> k_b.astype(np.uint64)) & 1
    packed = np.packbits(bits, bitorder="little")
    # strip trailing zero bytes
    nonzero = np.flatnonzero(packed)
    if nonzero.shape[0] == 0:
        return b""
    return packed[: int(nonzero[-1]) + 1].tobytes()


def deinterlace(src: bytes, num_points: int, num_channels: int,
                num_bits: int, dtype: np.dtype = np.uint16) -> np.ndarray:
    """``piBitInterlacer::deinterlace8/16``.

    Reads the bit stream until ``num_points*num_channels*num_bits`` bits are
    consumed (or the source runs out) and returns ``num_points*num_channels``
    values.  Matches the C++ loop semantics exactly, including early return
    after the full grid is filled.
    """
    out = np.zeros(num_points * num_channels, dtype=np.uint64)
    if num_points == 0 or len(src) == 0:
        return out.astype(dtype)
    arr = np.frombuffer(src, dtype=np.uint8)
    total_bits = num_points * num_channels * num_bits
    # iterate over bytes, LSB first; cap the number of bits consumed
    bits = np.unpackbits(arr, bitorder="little", count=min(total_bits, len(arr) * 8))
    n = bits.shape[0]
    k = np.arange(n, dtype=np.int64)
    k_i = k % num_points
    k_j = (k // num_points) % num_channels
    k_b = k // (num_points * num_channels)
    # C++ returns once bit >= numBits is reached (after a full grid); bits past
    # the last full plane are ignored by clipping k_b >= num_bits.
    valid = k_b < num_bits
    if not np.all(valid):
        first_bad = int(np.argmax(~valid))
        k_i, k_j, k_b, bits = k_i[:first_bad], k_j[:first_bad], k_b[:first_bad], bits[:first_bad]
    idx = k_i * num_channels + k_j
    np.add.at(out, idx, bits.astype(np.uint64) << k_b.astype(np.uint64))
    return out.astype(dtype)


def interlace8(data: Sequence[int], num_points: int, num_channels: int,
               num_bits: int) -> bytes:
    return interlace(np.asarray(data, dtype=np.uint8), num_points, num_channels, num_bits)


def interlace16(data: Sequence[int], num_points: int, num_channels: int,
                num_bits: int) -> bytes:
    return interlace(np.asarray(data, dtype=np.uint16), num_points, num_channels, num_bits)


def deinterlace8(src: bytes, num_points: int, num_channels: int, num_bits: int) -> np.ndarray:
    return deinterlace(src, num_points, num_channels, num_bits, np.uint8)


def deinterlace16(src: bytes, num_points: int, num_channels: int, num_bits: int,
                  dtype: str = "H") -> np.ndarray:
    return deinterlace(src, num_points, num_channels, num_bits, dtype)


# ===========================================================================
# pure-python reference interlacer (used by tests / small vectors)
# ===========================================================================

def interlace_reference(data: Sequence[int], num_points: int, num_channels: int,
                        num_bits: int) -> bytes:
    """Straight port of the C++ loops (no numpy)."""
    if num_points == 0:
        return b""
    out = bytearray()
    state = 0
    nbits = 0
    for b in range(num_bits):
        for j in range(num_channels):
            for i in range(num_points):
                state |= ((data[num_channels * i + j] >> b) & 1) << nbits
                nbits += 1
                if nbits == 8:
                    out.append(state)
                    state = 0
                    nbits = 0
    if nbits != 0:
        out.append(state)
    # strip trailing zeros
    last = len(out) - 1
    while last >= 0 and out[last] == 0:
        last -= 1
    return bytes(out[: last + 1])


def deinterlace_reference(src: bytes, num_points: int, num_channels: int,
                          num_bits: int, dtype: str = "H") -> np.ndarray:
    """Straight port of the C++ deinterlace loops."""
    out = np.zeros(num_points * num_channels, dtype=dtype)
    bit = 0
    channel = 0
    point = 0
    for byte in src:
        for j in range(8):
            b = (byte >> j) & 1
            out[num_channels * point + channel] |= b << bit
            point += 1
            if point >= num_points:
                point = 0
                channel += 1
                if channel >= num_channels:
                    channel = 0
                    bit += 1
                    if bit >= num_bits:
                        return out
    return out
