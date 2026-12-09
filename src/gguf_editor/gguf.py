"""Reader/writer for the GGUF container format (versions 1-3 read, 3 written).

A GGUF file is: magic + version + counts, key/value metadata, tensor
directory (name, dims, type, offset), padding to ``general.alignment``,
then raw tensor blocks.  This module preserves metadata order/types and
the raw bytes of untouched tensors exactly; edited tensors get fresh
offsets on write.

The whole file is held in memory (see README limitations).  That keeps
the code simple and makes atomic saves easy.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Union

from . import quant


class GGUFError(ValueError):
    """Malformed GGUF data or an invalid edit request."""


class MetadataType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


# scalar type id -> struct format character (all little-endian on disk)
_SCALAR_FORMATS = {
    0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
    6: "f", 7: "B", 10: "Q", 11: "q", 12: "d",
}
_TYPE_ALIASES = {
    "UINT8": 0, "U8": 0, "INT8": 1, "I8": 1,
    "UINT16": 2, "U16": 2, "INT16": 3, "I16": 3,
    "UINT32": 4, "U32": 4, "INT32": 5, "I32": 5,
    "FLOAT32": 6, "F32": 6, "FLOAT": 6, "F": 6,
    "BOOL": 7, "BOOLEAN": 7,
    "STRING": 8, "STR": 8,
    "UINT64": 10, "U64": 10, "INT64": 11, "I64": 11,
    "FLOAT64": 12, "F64": 12, "DOUBLE": 12,
}


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


@dataclass
class GGUFValue:
    """One metadata value, keeping its exact GGUF type."""

    type_id: int
    value: Any = None
    elem_type: Optional[int] = None  # only for ARRAY

    @property
    def type_name(self) -> str:
        try:
            return MetadataType(self.type_id).name
        except ValueError:
            return f"UNKNOWN_{self.type_id}"

    def to_python(self) -> Any:
        if self.type_id == MetadataType.ARRAY:
            return list(self.value)
        return self.value


def _coerce_scalar(value: Any, type_id: int) -> Any:
    """Convert a Python value to the stored form for a scalar GGUF type."""
    if type_id == MetadataType.STRING:
        if not isinstance(value, str):
            raise GGUFError(f"expected a string value, got {value!r}")
        return value
    if type_id == MetadataType.BOOL:
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        raise GGUFError(f"expected a boolean value, got {value!r}")
    if type_id in (MetadataType.FLOAT32, MetadataType.FLOAT64):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise GGUFError(f"expected a numeric value, got {value!r}")
        return float(value)
    # integer types
    if isinstance(value, bool):
        raise GGUFError(f"expected an integer value, got {value!r}")
    if isinstance(value, float):
        if not value.is_integer():
            raise GGUFError(f"expected an integer value, got {value!r}")
        value = int(value)
    if not isinstance(value, int):
        raise GGUFError(f"expected an integer value, got {value!r}")
    return int(value)


def _infer_scalar(value: Any) -> int:
    if isinstance(value, bool):
        return int(MetadataType.BOOL)
    if isinstance(value, str):
        return int(MetadataType.STRING)
    if isinstance(value, int):
        return int(MetadataType.UINT64 if value >= 0 else MetadataType.INT64)
    if isinstance(value, float):
        return int(MetadataType.FLOAT64)
    raise GGUFError(f"cannot infer a GGUF type for {value!r}; pass type_name=")


def metadata_value(
    value: Any,
    type_name: Optional[str] = None,
    preserve_from: Optional[GGUFValue] = None,
) -> GGUFValue:
    """Build a :class:`GGUFValue` from a Python value.

    ``type_name`` accepts e.g. ``"u32"``, ``"string"``, ``"f32[]"``,
    ``"uint64[]"``.  Without it, an existing value's type is preserved when
    possible (so editing ``general.alignment`` keeps it a u32), otherwise
    the type is inferred (int -> u64/i64, float -> f64, list -> array).
    """
    is_array = False
    elem_type: Optional[int] = None
    type_id: Optional[int] = None
    if type_name is not None:
        t = str(type_name).strip().upper()
        if t.endswith("[]"):
            is_array = True
            t = t[:-2]
            if t == "ARRAY":
                raise GGUFError("array type needs an element type, e.g. 'u32[]'")
        elif t == "ARRAY":
            is_array = True
            t = ""
        if not is_array:
            if t not in _TYPE_ALIASES:
                raise GGUFError(
                    f"unknown metadata type {type_name!r}; use one of "
                    + ", ".join(sorted(_TYPE_ALIASES)) + " (optionally + '[]')"
                )
            type_id = _TYPE_ALIASES[t]
        else:
            if t not in _TYPE_ALIASES:
                raise GGUFError(
                    f"unknown array element type {type_name!r}; use e.g. 'u32[]'"
                )
            elem_type = _TYPE_ALIASES[t]
            type_id = int(MetadataType.ARRAY)
    elif preserve_from is not None:
        type_id = preserve_from.type_id
        is_array = type_id == int(MetadataType.ARRAY)
        if is_array:
            elem_type = preserve_from.elem_type
    else:
        if isinstance(value, (list, tuple)):
            type_id = int(MetadataType.ARRAY)
            is_array = True
            if len(value) == 0:
                raise GGUFError(
                    "cannot infer the element type of an empty list; "
                    "pass type_name like 'u32[]'"
                )
            elem_type = _infer_scalar(value[0])
        else:
            type_id = _infer_scalar(value)

    if is_array:
        if not isinstance(value, (list, tuple)):
            raise GGUFError(f"expected a list for an array value, got {value!r}")
        if elem_type is None or elem_type == int(MetadataType.ARRAY):
            raise GGUFError("GGUF arrays cannot be nested")
        items = [_coerce_scalar(v, elem_type) for v in value]
        # Mixed int/float lists under an inferred elem type: re-check all
        # against the first element's type is already done by _coerce.
        return GGUFValue(int(MetadataType.ARRAY), items, elem_type)
    return GGUFValue(type_id, _coerce_scalar(value, type_id))


@dataclass
class TensorInfo:
    """A tensor directory entry plus its raw (still-encoded) bytes."""

    name: str
    dims: tuple = ()  # GGML order: dims[0] is the innermost/fastest axis
    type_id: int = 0
    data: bytes = b""
    offset: int = 0  # relative to the tensor-data section; recomputed on write

    @property
    def numel(self) -> int:
        return quant.numel_of(self.dims)

    @property
    def type_name(self) -> str:
        return quant.type_name(self.type_id)

    @property
    def nbytes(self) -> int:
        return quant.nbytes_for(self.numel, self.type_id)

    def shape_display(self) -> str:
        """Human (row-major) shape, e.g. dims (4, 3) -> '3x4' as in numpy."""
        if not self.dims:
            return "scalar"
        return "x".join(str(d) for d in reversed(self.dims))


class _Reader:
    def __init__(self, data: bytes, version: int):
        self.data = data
        self.pos = 0
        self.version = version

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise GGUFError(
                f"unexpected end of file at offset {self.pos} "
                f"(wanted {n} bytes, file is {len(self.data)} bytes)"
            )
        chunk = self.data[self.pos:self.pos + n]
        self.pos += n
        return chunk

    def unpack(self, fmt: str) -> Any:
        size = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, self.take(size))

    def u32(self) -> int:
        return self.unpack("I")[0]

    def u64(self) -> int:
        return self.unpack("Q")[0]

    def count(self) -> int:
        """A length field: u64 in v2/v3, u32 in v1."""
        return self.u64() if self.version >= 2 else self.u32()

    def string(self) -> str:
        n = self.count()
        raw = self.take(n)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise GGUFError(f"invalid UTF-8 string at offset {self.pos - n}: {e}") from e

    def value(self, type_id: int) -> GGUFValue:
        if type_id == int(MetadataType.STRING):
            return GGUFValue(type_id, self.string())
        if type_id == int(MetadataType.ARRAY):
            elem_type = self.u32()
            if elem_type == int(MetadataType.ARRAY):
                raise GGUFError("nested GGUF arrays are not allowed")
            n = self.count()
            items = [self.value(elem_type).value for _ in range(n)]
            return GGUFValue(type_id, items, elem_type)
        fmt = _SCALAR_FORMATS.get(type_id)
        if fmt is None:
            raise GGUFError(f"unknown metadata value type id {type_id}")
        (v,) = self.unpack(fmt)
        if type_id == int(MetadataType.BOOL):
            v = bool(v)
        return GGUFValue(type_id, v)


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_value(val: GGUFValue) -> bytes:
    tid = int(val.type_id)
    if tid == int(MetadataType.STRING):
        return _pack_string(str(val.value))
    if tid == int(MetadataType.ARRAY):
        if val.elem_type is None:
            raise GGUFError("array metadata value is missing its element type")
        items = list(val.value)
        out = bytearray(struct.pack("<I", int(val.elem_type)))
        out += struct.pack("<Q", len(items))
        for item in items:
            out += _pack_value(GGUFValue(int(val.elem_type), item))
        return bytes(out)
    fmt = _SCALAR_FORMATS.get(tid)
    if fmt is None:
        raise GGUFError(f"unknown metadata value type id {tid}")
    v = val.value
    if tid == int(MetadataType.BOOL):
        v = 1 if v else 0
    try:
        return struct.pack("<" + fmt, v)
    except (struct.error, OverflowError) as e:
        raise GGUFError(
            f"value {v!r} does not fit metadata type "
            f"{MetadataType(tid).name}: {e}"
        ) from e


@dataclass
class GGUFFile:
    version: int = 3  # version written on save
    loaded_version: int = 3
    metadata: dict = field(default_factory=dict)  # str -> GGUFValue (ordered)
    tensors: list = field(default_factory=list)  # list[TensorInfo]

    # -- construction -----------------------------------------------------
    @classmethod
    def create(
        cls,
        metadata: Optional[Mapping[str, Any]] = None,
        tensors: Optional[Iterable[TensorInfo]] = None,
    ) -> "GGUFFile":
        md: dict = {}
        for key, val in (metadata or {}).items():
            md[key] = val if isinstance(val, GGUFValue) else metadata_value(val)
        return cls(metadata=md, tensors=list(tensors or []))

    @classmethod
    def from_bytes(cls, data: bytes) -> "GGUFFile":
        if len(data) < 4 or data[:4] != b"GGUF":
            raise GGUFError("not a GGUF file (missing 'GGUF' magic)")
        r = _Reader(data, version=3)
        r.pos = 4
        version = r.u32()
        if version not in (1, 2, 3):
            raise GGUFError(f"unsupported GGUF version {version} (expected 1, 2 or 3)")
        r.version = version
        tensor_count = r.count()
        kv_count = r.count()

        metadata: dict = {}
        for _ in range(kv_count):
            key = r.string()
            tid = r.u32()
            metadata[key] = r.value(tid)

        pending = []
        for _ in range(tensor_count):
            name = r.string()
            n_dims = r.u32()
            dims = tuple(r.u64() if version >= 2 else r.u32() for _ in range(n_dims))
            type_id = r.u32()
            offset = r.u64() if version >= 2 else r.u32()
            pending.append((name, dims, type_id, offset))

        f = cls(version=3, loaded_version=version, metadata=metadata)
        alignment = f.alignment
        data_start = _align_up(r.pos, alignment)
        tensors = []
        for name, dims, type_id, offset in pending:
            numel = quant.numel_of(dims)
            try:
                nbytes = quant.nbytes_for(numel, type_id)
            except Exception as e:
                raise GGUFError(f"tensor {name!r}: {e}") from e
            start = data_start + offset
            end = start + nbytes
            if end > len(data):
                raise GGUFError(
                    f"tensor {name!r} extends past end of file "
                    f"(needs bytes {start}..{end}, file is {len(data)} bytes)"
                )
            tensors.append(TensorInfo(name, dims, type_id, bytes(data[start:end]), offset))
        f.tensors = tensors
        return f

    @classmethod
    def from_path(cls, path: Union[str, Path]) -> "GGUFFile":
        return cls.from_bytes(Path(path).read_bytes())

    # -- accessors --------------------------------------------------------
    @property
    def alignment(self) -> int:
        val = self.metadata.get("general.alignment")
        if val is None:
            return 32
        a = val.value
        if not isinstance(a, int) or isinstance(a, bool) or a <= 0 or (a & (a - 1)) != 0:
            raise GGUFError(
                f"general.alignment must be a positive power of two, got {a!r}"
            )
        return int(a)

    def get_tensor(self, name: str) -> TensorInfo:
        for t in self.tensors:
            if t.name == name:
                return t
        raise KeyError(f"no tensor named {name!r}")

    def tensor_names(self) -> list:
        return [t.name for t in self.tensors]

    def metadata_dict(self) -> dict:
        return {k: v.to_python() for k, v in self.metadata.items()}

    # -- writing ----------------------------------------------------------
    def to_bytes(self) -> bytes:
        names = [t.name for t in self.tensors]
        if len(set(names)) != len(names):
            dupes = sorted({n for n in names if names.count(n) > 1})
            raise GGUFError(f"duplicate tensor names: {dupes}")
        alignment = self.alignment

        # Assign offsets first (each tensor aligned within the data section).
        offsets = []
        cursor = 0
        for t in self.tensors:
            expected = t.nbytes  # raises if shape/type are inconsistent
            if len(t.data) != expected:
                raise GGUFError(
                    f"tensor {t.name!r}: data is {len(t.data)} bytes but "
                    f"{t.type_name} with dims {t.dims} needs {expected}"
                )
            cursor = _align_up(cursor, alignment)
            offsets.append(cursor)
            cursor += expected

        def build_header() -> bytes:
            out = bytearray()
            out += b"GGUF"
            out += struct.pack("<I", 3)  # always write v3
            out += struct.pack("<Q", len(self.tensors))
            out += struct.pack("<Q", len(self.metadata))
            for key, val in self.metadata.items():
                out += _pack_string(key)
                out += struct.pack("<I", int(val.type_id))
                out += _pack_value(val)
            for t, off in zip(self.tensors, offsets):
                out += _pack_string(t.name)
                out += struct.pack("<I", len(t.dims))
                for d in t.dims:
                    out += struct.pack("<Q", int(d))
                out += struct.pack("<IQ", int(t.type_id), int(off))
            return bytes(out)

        header = build_header()
        # Offsets are fixed-width, so the real header has this exact length;
        # pad it to the alignment boundary to find the data section start.
        header += bytes(_align_up(len(header), alignment) - len(header))

        out = bytearray(header)
        for t, off in zip(self.tensors, offsets):
            pad = (off - (len(out) - len(header)))
            if pad:
                out += bytes(pad)
            out += t.data
        for t, off in zip(self.tensors, offsets):
            t.offset = off
        return bytes(out)

    def write_to(self, path: Union[str, Path]) -> None:
        Path(path).write_bytes(self.to_bytes())

    def summary(self) -> dict:
        return {
            "version": self.version,
            "loaded_version": self.loaded_version,
            "alignment": self.alignment,
            "metadata": self.metadata_dict(),
            "tensor_count": len(self.tensors),
            "tensors": [
                {
                    "name": t.name,
                    "dims": list(t.dims),
                    "shape": t.shape_display(),
                    "type": t.type_name,
                    "type_id": t.type_id,
                    "numel": t.numel,
                    "nbytes": t.nbytes,
                    "offset": t.offset,
                }
                for t in self.tensors
            ],
        }
