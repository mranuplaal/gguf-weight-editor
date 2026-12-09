"""GGML tensor type registry and (de)quantization helpers.

This module is the only place that knows the binary layout of each tensor
type.  ``gguf.py`` uses :data:`TYPE_INFO` to compute how many bytes a tensor
occupies (so untouched tensors of *any* known type round-trip byte-for-byte),
while :func:`dequantize` / :func:`quantize` implement float conversion for
the types listed in :data:`DEQUANTIZE_SUPPORTED` / :data:`QUANTIZE_SUPPORTED`.

Type ids and block sizes follow current ggml (``ggml.h`` /
``gguf-py/gguf/constants.py``): note the gaps at ids 4 and 5 (removed types)
and that NVFP4 is id 40 (64 elements per 36-byte block).

Everything here is pure standard library.  The implementations are clear
rather than fast; see "Limitations" in the README.
"""

from __future__ import annotations

import math
import struct
from array import array
from typing import NamedTuple, Sequence


class UnsupportedTensorTypeError(ValueError):
    """A tensor type cannot be dequantized/quantized by this version.

    The tensor's raw bytes are never touched implicitly: operations that
    would need float values raise this instead of guessing.
    """


class TypeInfo(NamedTuple):
    type_id: int
    name: str
    block_size: int  # elements per block
    type_size: int  # bytes per block


_TYPE_ROWS = [
    # (id, name, block_size, type_size) -- mirrored from ggml's type traits.
    (0, "F32", 1, 4),
    (1, "F16", 1, 2),
    (2, "Q4_0", 32, 18),
    (3, "Q4_1", 32, 20),
    (6, "Q5_0", 32, 22),
    (7, "Q5_1", 32, 24),
    (8, "Q8_0", 32, 34),
    (9, "Q8_1", 32, 36),
    (10, "Q2_K", 256, 84),
    (11, "Q3_K", 256, 110),
    (12, "Q4_K", 256, 144),
    (13, "Q5_K", 256, 176),
    (14, "Q6_K", 256, 210),
    (15, "Q8_K", 256, 292),
    (16, "IQ2_XXS", 256, 66),
    (17, "IQ2_XS", 256, 74),
    (18, "IQ3_XXS", 256, 98),
    (19, "IQ1_S", 256, 50),
    (20, "IQ4_NL", 32, 18),
    (21, "IQ3_S", 256, 110),
    (22, "IQ2_S", 256, 82),
    (23, "IQ4_XS", 256, 136),
    (24, "I8", 1, 1),
    (25, "I16", 1, 2),
    (26, "I32", 1, 4),
    (27, "I64", 1, 8),
    (28, "F64", 1, 8),
    (29, "IQ1_M", 256, 56),
    (30, "BF16", 1, 2),
    (34, "TQ1_0", 256, 54),
    (35, "TQ2_0", 256, 66),
    (39, "MXFP4", 32, 17),
    (40, "NVFP4", 64, 36),
    (41, "Q1_0", 128, 18),
    (42, "Q2_0", 64, 18),
    (43, "F8_E4M3", 1, 1),
]

TYPE_INFO: dict[int, TypeInfo] = {
    row[0]: TypeInfo(*row) for row in _TYPE_ROWS
}
TYPE_BY_NAME: dict[str, int] = {info.name.upper(): info.type_id for info in TYPE_INFO.values()}

# Types with a float view (dequantize) and with a float encoder (quantize).
# K-quants / I-quants / TQ / Q1_0 / Q2_0 / F8_E4M3 are size-known (so files
# containing them load and round-trip) but raise on float operations until
# their codecs land; see README roadmap.
DEQUANTIZE_SUPPORTED = frozenset(
    {"F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64",
     "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "MXFP4", "NVFP4"}
)
QUANTIZE_SUPPORTED = frozenset(
    {"F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64",
     "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "MXFP4", "NVFP4"}
)
# Q8_1 dequantizes fine, but its block also stores a sum used by kernels;
# requantizing it here would silently corrupt that field, so writes go
# through an explicit type conversion (e.g. to Q8_0) instead.


def type_name(type_id: int) -> str:
    info = TYPE_INFO.get(type_id)
    return info.name if info else f"TYPE_{type_id}"


def resolve_type_id(name_or_id: int | str) -> int:
    """Map 'q8_0' / 'NVFP4' / 8 -> 8. Raises ValueError for unknown names."""
    if isinstance(name_or_id, int):
        return name_or_id
    key = str(name_or_id).strip().upper()
    if key in TYPE_BY_NAME:
        return TYPE_BY_NAME[key]
    raise ValueError(
        f"unknown tensor type {name_or_id!r}; known types: "
        + ", ".join(sorted(TYPE_BY_NAME))
    )


def numel_of(dims: Sequence[int]) -> int:
    n = 1
    for d in dims:
        n *= int(d)
    return n


def nbytes_for(numel: int, type_id: int) -> int:
    """Bytes occupied by ``numel`` elements of ``type_id``."""
    info = TYPE_INFO.get(type_id)
    if info is None:
        raise UnsupportedTensorTypeError(
            f"unknown tensor type id {type_id}: cannot compute its byte size"
        )
    if numel % info.block_size != 0:
        raise ValueError(
            f"element count {numel} is not a multiple of the {info.name} "
            f"block size {info.block_size}"
        )
    return (numel // info.block_size) * info.type_size


def _round_half_away(x: float) -> int:
    return math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)


def _clamp(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else hi if v > hi else v


# --------------------------------------------------------------------------
# scalar float helpers (F16 via struct 'e', BF16 via bit tricks)
# --------------------------------------------------------------------------

def _bf16_to_float(bits16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits16 & 0xFFFF) << 16))[0]


def _float_to_bf16(x: float) -> int:
    """Float -> BF16 bits, round-to-nearest-even (same trick as ggml)."""
    if math.isnan(x):
        return 0x7FC0
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) & 0xFFFFFFFF) >> 16


# --------------------------------------------------------------------------
# FP4 helpers: shared E2M1 codebook used by MXFP4 and NVFP4
# --------------------------------------------------------------------------

# Code (nibble) -> value.  Magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6, then negated.
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _nearest_e2m1_code(x: float) -> int:
    best_code, best_err = 0, abs(x)
    for code in range(1, 16):
        if code == 8:  # negative zero: never emit
            continue
        err = abs(x - _E2M1_VALUES[code])
        if err < best_err:
            best_code, best_err = code, err
    return best_code


def _ue4m3_raw(byte: int) -> float:
    """Unsigned E4M3 (bias 7) value of a byte, ggml semantics.

    Only the low 7 bits are used; 0x00 and the 0x7F (NaN) pattern decode
    to 0, exactly as in ggml's ``ggml_ue4m3_to_fp32``.
    """
    b = byte & 0x7F
    if b == 0 or b == 0x7F:
        return 0.0
    exp = (b >> 3) & 0xF
    man = b & 0x7
    if exp == 0:
        return man * 2.0 ** -9
    return (1.0 + man / 8.0) * 2.0 ** (exp - 7)


def _float_to_ue4m3_byte(x: float) -> int:
    """Nearest valid UE4M3 byte (0x00..0x7E) for a non-negative float."""
    if x <= 0.0 or math.isnan(x):
        return 0
    if x >= 448.0:  # largest finite E4M3 value (0x7F would be NaN)
        return 0x7E
    # x = frac * 2**e with frac in [0.5, 1), so x = (2*frac) * 2**(e-1)
    # with the mantissa in [1, 2); UE4M3 biases the exponent by 7.
    frac, e = math.frexp(x)
    exp_field = (e - 1) + 7
    if exp_field < 1:  # subnormal: unit is 2**-9
        return max(1, min(7, _round_half_away(x * 512.0)))
    man = _round_half_away((2.0 * frac - 1.0) * 8.0)
    if man == 8:  # rounding carried into the exponent
        man = 0
        exp_field += 1
    byte = (exp_field << 3) | man
    return min(byte, 0x7E)


def _e8m0_half(byte: int) -> float:
    """ggml's halved E8M0 scale (paired with doubled FP4 code values)."""
    if byte < 2:
        bits = (0x00200000 << byte) & 0xFFFFFFFF
    else:
        bits = ((byte - 1) << 23) & 0xFFFFFFFF
    return struct.unpack("<f", struct.pack("<I", bits))[0]


# --------------------------------------------------------------------------
# dequantize: raw tensor bytes -> array('f')
# --------------------------------------------------------------------------

def dequantize(data: bytes, type_id: int, numel: int) -> array:
    """Decode ``numel`` elements of ``type_id`` from ``data`` to float32s."""
    info = TYPE_INFO.get(type_id)
    if info is None:
        raise UnsupportedTensorTypeError(f"unknown tensor type id {type_id}")
    expected = nbytes_for(numel, type_id)
    if len(data) != expected:
        raise ValueError(
            f"{info.name} tensor: expected {expected} bytes for {numel} "
            f"elements, got {len(data)}"
        )
    name = info.name
    if name not in DEQUANTIZE_SUPPORTED:
        raise UnsupportedTensorTypeError(
            f"{name} dequantization is not implemented yet "
            f"(tensor keeps its raw bytes; use a tool with a {name} codec to "
            f"inspect/edit its values)"
        )

    if name == "F32":
        out = array("f")
        out.frombytes(bytes(data))
        if struct.pack("<I", 1) != struct.pack("=I", 1):  # big-endian host
            out.byteswap()
        return out
    if name == "F64":
        return array("f", struct.unpack(f"<{numel}d", bytes(data))) if numel else array("f")
    if name == "F16":
        return array("f", struct.unpack(f"<{numel}e", bytes(data))) if numel else array("f")
    if name == "BF16":
        bits = struct.unpack(f"<{numel}H", bytes(data)) if numel else ()
        return array("f", (_bf16_to_float(b) for b in bits))
    if name in ("I8", "I16", "I32", "I64"):
        fmt = {"I8": "b", "I16": "h", "I32": "i", "I64": "q"}[name]
        vals = struct.unpack(f"<{numel}{fmt}", bytes(data)) if numel else ()
        return array("f", (float(v) for v in vals))

    out = array("f", bytes(4 * numel))  # zero-filled, filled below
    block = info.block_size
    n_blocks = numel // block
    for blk in range(n_blocks):
        o = blk * info.type_size
        base = blk * block
        if name == "Q4_0":
            d = struct.unpack_from("<e", data, o)[0]
            for j in range(16):
                b = data[o + 2 + j]
                out[base + 2 * j] = d * ((b & 0x0F) - 8)
                out[base + 2 * j + 1] = d * ((b >> 4) - 8)
        elif name == "Q4_1":
            d, m = struct.unpack_from("<ee", data, o)
            for j in range(16):
                b = data[o + 4 + j]
                out[base + 2 * j] = d * (b & 0x0F) + m
                out[base + 2 * j + 1] = d * (b >> 4) + m
        elif name == "Q5_0":
            d = struct.unpack_from("<e", data, o)[0]
            qh = struct.unpack_from("<I", data, o + 2)[0]
            for i in range(32):
                b = data[o + 6 + i // 2]
                q = ((b >> (4 * (i & 1))) & 0x0F) + (((qh >> i) & 1) << 4)
                out[base + i] = d * (q - 16)
        elif name == "Q5_1":
            d, m = struct.unpack_from("<ee", data, o)
            qh = struct.unpack_from("<I", data, o + 4)[0]
            for i in range(32):
                b = data[o + 8 + i // 2]
                q = ((b >> (4 * (i & 1))) & 0x0F) + (((qh >> i) & 1) << 4)
                out[base + i] = d * q + m
        elif name == "Q8_0":
            d = struct.unpack_from("<e", data, o)[0]
            qs = struct.unpack_from("<32b", data, o + 2)
            for i in range(32):
                out[base + i] = d * qs[i]
        elif name == "Q8_1":
            # Header is half2 {d, sum}; values use d only (sum feeds kernels).
            d = struct.unpack_from("<e", data, o)[0]
            qs = struct.unpack_from("<32b", data, o + 4)
            for i in range(32):
                out[base + i] = d * qs[i]
        elif name == "MXFP4":
            # 1 E8M0 scale byte + 16 code bytes; split-half within 32 values:
            # byte j holds value j (low) and value j+16 (high).
            scale = _e8m0_half(data[o]) * 2.0  # undo ggml's halved scale
            for j in range(16):
                b = data[o + 1 + j]
                out[base + j] = scale * _E2M1_VALUES[b & 0x0F]
                out[base + j + 16] = scale * _E2M1_VALUES[b >> 4]
        elif name == "NVFP4":
            # 4 UE4M3 scale bytes (one per 16 values) + 32 code bytes.
            # Split-half within each sub-block: byte 8*s+j holds value
            # s*16+j (low nibble) and s*16+j+8 (high nibble).
            for s in range(4):
                scale = _ue4m3_raw(data[o + s])
                sub = base + 16 * s
                for j in range(8):
                    b = data[o + 4 + 8 * s + j]
                    out[sub + j] = scale * _E2M1_VALUES[b & 0x0F]
                    out[sub + j + 8] = scale * _E2M1_VALUES[b >> 4]
    return out


# --------------------------------------------------------------------------
# quantize: float values -> raw tensor bytes
# --------------------------------------------------------------------------

def quantize(values: Sequence[float], type_id: int) -> bytes:
    """Encode float ``values`` as ``type_id`` tensor bytes (lossy for quants)."""
    info = TYPE_INFO.get(type_id)
    if info is None:
        raise UnsupportedTensorTypeError(f"unknown tensor type id {type_id}")
    name = info.name
    if name not in QUANTIZE_SUPPORTED:
        hint = ""
        if name == "Q8_1":
            hint = "; convert with --convert <pattern>=q8_0 instead"
        raise UnsupportedTensorTypeError(
            f"{name} quantization is not implemented yet{hint}"
        )
    vals = list(values)
    numel = len(vals)
    if numel % info.block_size != 0:
        raise ValueError(
            f"element count {numel} is not a multiple of the {name} "
            f"block size {info.block_size}"
        )

    if name == "F32":
        return struct.pack(f"<{numel}f", *vals) if numel else b""
    if name == "F64":
        return struct.pack(f"<{numel}d", *vals) if numel else b""
    if name == "F16":
        return struct.pack(f"<{numel}e", *vals) if numel else b""
    if name == "BF16":
        return b"".join(struct.pack("<H", _float_to_bf16(v)) for v in vals)
    if name in ("I8", "I16", "I32", "I64"):
        fmt, lo, hi = {
            "I8": ("b", -128, 127),
            "I16": ("h", -32768, 32767),
            "I32": ("i", -(2 ** 31), 2 ** 31 - 1),
            "I64": ("q", -(2 ** 63), 2 ** 63 - 1),
        }[name]
        ints = [_clamp(_round_half_away(v), lo, hi) for v in vals]
        return struct.pack(f"<{numel}{fmt}", *ints) if numel else b""

    out = bytearray()
    block = info.block_size
    for start in range(0, numel, block):
        chunk = vals[start:start + block]
        if name == "Q4_0":
            # Symmetric: value = d * (q - 8), q in 0..15.
            pos = max([0.0] + chunk)
            neg = min([0.0] + chunk)
            d = max(pos / 7.0, abs(neg) / 8.0)
            nibbles = []
            for v in chunk:
                q = 0 if d == 0 else _clamp(_round_half_away(v / d), -8, 7) + 8
                nibbles.append(q)
            out += struct.pack("<e", d)
            for j in range(16):
                out.append(nibbles[2 * j] | (nibbles[2 * j + 1] << 4))
        elif name == "Q4_1":
            mn, mx = min(chunk), max(chunk)
            d = (mx - mn) / 15.0 if mx > mn else 0.0
            m = mn
            out += struct.pack("<ee", d, m)
            for j in range(16):
                q0 = 0 if d == 0 else _clamp(_round_half_away((chunk[2 * j] - m) / d), 0, 15)
                q1 = 0 if d == 0 else _clamp(_round_half_away((chunk[2 * j + 1] - m) / d), 0, 15)
                out.append(q0 | (q1 << 4))
        elif name == "Q5_0":
            # Symmetric: value = d * (q - 16), q in 0..31.
            pos = max([0.0] + chunk)
            neg = min([0.0] + chunk)
            d = max(pos / 15.0, abs(neg) / 16.0)
            qh = 0
            nibbles = []
            for i, v in enumerate(chunk):
                q = 0 if d == 0 else _clamp(_round_half_away(v / d), -16, 15) + 16
                nibbles.append(q & 0x0F)
                if q & 0x10:
                    qh |= 1 << i
            out += struct.pack("<eI", d, qh)
            for j in range(16):
                out.append(nibbles[2 * j] | (nibbles[2 * j + 1] << 4))
        elif name == "Q5_1":
            mn, mx = min(chunk), max(chunk)
            d = (mx - mn) / 31.0 if mx > mn else 0.0
            m = mn
            qh = 0
            nibbles = []
            for i, v in enumerate(chunk):
                q = 0 if d == 0 else _clamp(_round_half_away((v - m) / d), 0, 31)
                nibbles.append(q & 0x0F)
                if q & 0x10:
                    qh |= 1 << i
            out += struct.pack("<eeI", d, m, qh)
            for j in range(16):
                out.append(nibbles[2 * j] | (nibbles[2 * j + 1] << 4))
        elif name == "Q8_0":
            amax = max((abs(v) for v in chunk), default=0.0)
            d = amax / 127.0 if amax > 0 else 0.0
            qs = [0 if d == 0 else _clamp(_round_half_away(v / d), -127, 127)
                  for v in chunk]
            out += struct.pack("<e", d)
            out += struct.pack("<32b", *qs)
        elif name == "MXFP4":
            amax = max((abs(v) for v in chunk), default=0.0)
            if amax == 0.0:
                out.append(0)
                out += bytes(16)
            else:
                desired = amax / 6.0  # largest E2M1 magnitude is 6
                exp = math.floor(math.log2(desired))
                e_byte = min(254, max(0, exp + 127))  # 255 would be NaN
                scale = 2.0 ** (e_byte - 127)
                codes = [_nearest_e2m1_code(v / scale) for v in chunk]
                out.append(e_byte)
                for j in range(16):
                    out.append(codes[j] | (codes[j + 16] << 4))
        elif name == "NVFP4":
            # Four sub-blocks of 16, each with its own UE4M3 scale byte.
            # Decoded value = ue4m3(scale) * E2M1(code), so the raw
            # (un-halved) UE4M3 value should be ~amax/6.
            scales = bytearray()
            for s in range(4):
                sub = chunk[16 * s:16 * s + 16]
                amax = max((abs(v) for v in sub), default=0.0)
                if amax == 0.0:
                    scales.append(0)
                    continue
                scales.append(_float_to_ue4m3_byte(amax / 6.0))
            out += scales
            codes = []
            for s in range(4):
                scale = _ue4m3_raw(scales[s])
                sub = chunk[16 * s:16 * s + 16]
                if scale == 0.0:
                    codes.extend([0] * 16)
                else:
                    codes.extend(_nearest_e2m1_code(v / scale) for v in sub)
            for s in range(4):
                for j in range(8):
                    out.append(codes[16 * s + j] | (codes[16 * s + j + 8] << 4))
    return bytes(out)
