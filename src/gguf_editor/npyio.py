"""Minimal .npy (NumPy format v1/v2) reader/writer -- no NumPy needed.

Tensor values cross the GGUF/NumPy boundary as a flat '<f4' array whose
shape is the reversed GGUF dims (GGUF stores dims innermost-first, NumPy
row-major outermost-first; the flat element order is the same either way).
"""

from __future__ import annotations

import ast
import struct
from array import array
from pathlib import Path
from typing import Sequence, Tuple, Union

# descr -> (struct fmt char, item size)
_DESCR = {
    "f4": ("f", 4), "f8": ("d", 8), "f2": ("e", 2),
    "i1": ("b", 1), "i2": ("h", 2), "i4": ("i", 4), "i8": ("q", 8),
    "u1": ("B", 1), "u2": ("H", 2), "u4": ("I", 4), "u8": ("Q", 8),
    "b1": ("B", 1),
}


def write_npy(path: Union[str, Path], values: Sequence[float], gguf_dims: Sequence[int]) -> None:
    """Write flat float ``values`` as '<f4' with shape = reversed(dims)."""
    shape = tuple(int(d) for d in reversed(list(gguf_dims))) if gguf_dims else ()
    if shape:
        n = 1
        for d in shape:
            n *= d
        if n != len(values):
            raise ValueError(f"shape {shape} needs {n} values, got {len(values)}")
    header = "{'descr': '<f4', 'fortran_order': False, 'shape': %r, }" % (shape,)
    # magic(6) + ver(2) + hlen(2) + header must be a multiple of 64
    pad = (64 - ((10 + len(header) + 1) % 64)) % 64
    header = header + " " * pad + "\n"
    payload = struct.pack(f"<{len(values)}f", *values) if len(values) else b""
    Path(path).write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode("latin1") + payload)


def read_npy(path: Union[str, Path]) -> Tuple[array, tuple]:
    """Read a little-endian .npy file. Returns (float64 values, shape)."""
    data = Path(path).read_bytes()
    if len(data) < 10 or data[:6] != b"\x93NUMPY":
        raise ValueError(f"{path}: not a .npy file")
    major = data[6]
    if major == 1:
        (hlen,) = struct.unpack_from("<H", data, 8)
        header_start = 10
    elif major in (2, 3):
        (hlen,) = struct.unpack_from("<I", data, 8)
        header_start = 12
    else:
        raise ValueError(f"{path}: unsupported .npy format version {major}")
    try:
        header = ast.literal_eval(data[header_start:header_start + hlen].decode("latin1").strip())
    except Exception as e:
        raise ValueError(f"{path}: cannot parse .npy header: {e}") from e
    if header.get("fortran_order"):
        raise ValueError(f"{path}: Fortran-order .npy files are not supported")
    descr = str(header.get("descr", ""))
    shape = tuple(int(d) for d in header.get("shape", ()))
    if descr[:1] not in ("<", "|"):
        raise ValueError(f"{path}: only little-endian .npy data is supported (descr={descr!r})")
    kind = descr[1:]
    if kind not in _DESCR:
        raise ValueError(f"{path}: unsupported .npy dtype {descr!r}")
    fmt, size = _DESCR[kind]
    n = 1
    for d in shape:
        n *= d
    if shape == ():
        n = 1
    body = data[header_start + hlen:]
    if len(body) < n * size:
        raise ValueError(f"{path}: truncated .npy payload")
    vals = struct.unpack(f"<{n}{fmt}", body[:n * size]) if n else ()
    return array("d", (float(v) for v in vals)), shape
