"""High-level weight/metadata editing operations on a GGUFFile.

Every float operation takes the same path: dequantize the tensor to
float32 values, transform them, requantize to the tensor's current type
(or a new one with ``convert``).  Requantization is lossy for quantized
types -- that is inherent to editing quantized weights, and is called out
in the README.  Tensors whose type has no codec here raise
:class:`quant.UnsupportedTensorTypeError` and are left untouched.
"""

from __future__ import annotations

import fnmatch
import math
import os
import tempfile
from array import array
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

from . import quant
from .gguf import GGUFFile, GGUFValue, TensorInfo, metadata_value
from .quant import UnsupportedTensorTypeError


class GGUFEditor:
    def __init__(self, file: GGUFFile, source_path: Optional[Union[str, Path]] = None):
        self.file = file
        self._source_path = Path(source_path) if source_path is not None else None

    # -- file handling ----------------------------------------------------
    @classmethod
    def open(cls, path: Union[str, Path]) -> "GGUFEditor":
        return cls(GGUFFile.from_path(path), source_path=path)

    @classmethod
    def create(cls, metadata=None, tensors=None) -> "GGUFEditor":
        return cls(GGUFFile.create(metadata, tensors))

    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        """Write atomically (temp file in the same directory, then replace).

        With no argument, overwrites the file this editor was opened from.
        """
        target = Path(path) if path is not None else self._source_path
        if target is None:
            raise ValueError("no output path given and editor has no source file")
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp", prefix=target.name + ".")
        os.close(fd)
        try:
            self.file.write_to(tmp_name)
            os.replace(tmp_name, target)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        self._source_path = target
        return target

    # -- lookup ------------------------------------------------------------
    def tensor_names(self) -> list:
        return self.file.tensor_names()

    def get_tensor(self, name: str) -> TensorInfo:
        return self.file.get_tensor(name)

    def match(self, pattern: str) -> list:
        """Tensors matching a glob pattern ('*ffn_gate*', 'blk.0.*.weight')."""
        found = [t for t in self.file.tensors if fnmatch.fnmatchcase(t.name, pattern)]
        if not found:
            raise KeyError(f"no tensor matches pattern {pattern!r}")
        return found

    # -- float values -------------------------------------------------------
    def get_values(self, name: str) -> array:
        t = self.get_tensor(name)
        return quant.dequantize(t.data, t.type_id, t.numel)

    def set_values(self, name: str, values: Sequence[float],
                   type_name: Optional[Union[str, int]] = None) -> TensorInfo:
        t = self.get_tensor(name)
        new_type = t.type_id if type_name is None else quant.resolve_type_id(type_name)
        try:
            raw = quant.quantize(values, new_type)
        except UnsupportedTensorTypeError as e:
            raise UnsupportedTensorTypeError(
                f"{t.name} ({quant.type_name(new_type)}): {e}. "
                f"Hint: convert it first, e.g. convert {t.name} to f16."
            ) from e
        t.data = raw
        t.type_id = new_type
        return t

    def stats(self, name: str) -> dict:
        vals = self.get_values(name)
        if len(vals) == 0:
            raise ValueError(f"tensor {name!r} is empty")
        mean = math.fsum(vals) / len(vals)
        var = math.fsum((v - mean) ** 2 for v in vals) / len(vals)
        return {
            "min": min(vals), "max": max(vals), "mean": mean,
            "std": math.sqrt(var), "numel": len(vals),
        }

    def _apply(self, pattern: str, func, new_type=None) -> int:
        tensors = self.match(pattern)
        for t in tensors:
            values = quant.dequantize(t.data, t.type_id, t.numel)
            changed = array("f", (func(v) for v in values))
            self.set_values(t.name, changed, type_name=new_type)
        return len(tensors)

    def scale(self, pattern: str, factor: float) -> int:
        return self._apply(pattern, lambda v: v * factor)

    def add_scalar(self, pattern: str, value: float) -> int:
        return self._apply(pattern, lambda v: v + value)

    def fill(self, pattern: str, value: float) -> int:
        return self._apply(pattern, lambda v: value)

    def zero(self, pattern: str) -> int:
        return self.fill(pattern, 0.0)

    def clamp(self, pattern: str, minimum: float, maximum: float) -> int:
        if minimum > maximum:
            raise ValueError(f"clamp minimum {minimum} > maximum {maximum}")
        return self._apply(pattern, lambda v: min(maximum, max(minimum, v)))

    def set_indices(self, name: str, indices: Iterable[int],
                    values: Union[float, Sequence[float]]) -> TensorInfo:
        """Set flat indices of one tensor (scalar ``values`` broadcasts)."""
        t = self.get_tensor(name)
        vals = self.get_values(name)
        idx = [int(i) for i in indices]
        if isinstance(values, (int, float)):
            new_vals = [float(values)] * len(idx)
        else:
            new_vals = [float(v) for v in values]
            if len(new_vals) != len(idx):
                raise ValueError(
                    f"{len(idx)} indices but {len(new_vals)} values"
                )
        for i, v in zip(idx, new_vals):
            if i < 0 or i >= len(vals):
                raise IndexError(
                    f"index {i} out of range for tensor {name} with {len(vals)} elements"
                )
            vals[i] = v
        return self.set_values(name, vals)

    def convert_type(self, pattern: str, type_name: Union[str, int]) -> int:
        """Dequantize + requantize matching tensors to a new type."""
        new_type = quant.resolve_type_id(type_name)
        return self._apply(pattern, lambda v: v, new_type=new_type)

    def copy_tensor(self, source: Union[str, Path, "GGUFEditor"],
                    source_name: str, dest_name: Optional[str] = None) -> TensorInfo:
        """Copy a tensor from another file.

        If the destination tensor exists, its values are replaced (decoded
        from the source, encoded as the destination type).  If it does not
        exist, the source tensor is appended with its type/dims/bytes.
        """
        src_editor = source if isinstance(source, GGUFEditor) else GGUFEditor.open(source)
        src = src_editor.get_tensor(source_name)
        dest_name = dest_name or source_name
        if dest_name not in src_editor.tensor_names() and dest_name not in self.tensor_names():
            clone = TensorInfo(dest_name, tuple(src.dims), src.type_id, bytes(src.data))
            self.file.tensors.append(clone)
            return clone
        values = src_editor.get_values(source_name)
        return self.set_values(dest_name, values)

    # -- structure / metadata ------------------------------------------------
    def rename_tensor(self, old: str, new: str) -> TensorInfo:
        if not new:
            raise ValueError("new tensor name must not be empty")
        if new != old and new in self.tensor_names():
            raise ValueError(f"a tensor named {new!r} already exists")
        t = self.get_tensor(old)
        t.name = new
        return t

    def set_metadata(self, key: str, value: Any,
                     type_name: Optional[str] = None) -> GGUFValue:
        existing = self.file.metadata.get(key)
        val = value if isinstance(value, GGUFValue) else metadata_value(
            value, type_name=type_name, preserve_from=existing
        )
        self.file.metadata[key] = val
        return val

    def delete_metadata(self, key: str, missing_ok: bool = False) -> None:
        if key not in self.file.metadata and not missing_ok:
            raise KeyError(f"no metadata key {key!r}")
        self.file.metadata.pop(key, None)

    # -- inspection -----------------------------------------------------------
    def inspect_dict(self, pattern: Optional[str] = None) -> dict:
        info = self.file.summary()
        if pattern is not None:
            info["tensors"] = [
                t for t in info["tensors"] if fnmatch.fnmatchcase(t["name"], pattern)
            ]
        return info

    # -- declarative ops (JSON spec files) --------------------------------------
    def apply_ops(self, ops: Sequence[dict]) -> int:
        """Apply a list of op dicts (see examples/ops.example.json)."""
        total = 0
        for i, op in enumerate(ops):
            if not isinstance(op, dict) or "op" not in op:
                raise ValueError(f"op #{i}: expected an object with an 'op' field, got {op!r}")
            kind = str(op["op"]).lower().replace("-", "_")
            try:
                total += self._apply_one(kind, op)
            except Exception as e:
                raise type(e)(f"op #{i} ({kind}) failed: {e}") from e
        return total

    def _apply_one(self, kind: str, op: dict) -> int:
        pattern = op.get("tensor") or op.get("pattern") or op.get("name")
        if kind == "scale":
            return self.scale(pattern, float(op["factor"]))
        if kind in ("add", "add_scalar"):
            return self.add_scalar(pattern, float(op["value"]))
        if kind == "fill":
            return self.fill(pattern, float(op["value"]))
        if kind == "zero":
            return self.zero(pattern)
        if kind == "clamp":
            return self.clamp(pattern, float(op["min"]), float(op["max"]))
        if kind in ("set", "set_indices", "set_values"):
            self.set_indices(pattern, op["indices"], op["values"])
            return 1
        if kind in ("convert", "convert_type"):
            return self.convert_type(pattern, op.get("type") or op.get("to"))
        if kind == "set_metadata":
            self.set_metadata(op["key"], op["value"], op.get("type"))
            return 1
        if kind in ("delete_metadata", "remove_metadata"):
            self.delete_metadata(op["key"], missing_ok=bool(op.get("missing_ok", False)))
            return 1
        if kind in ("rename", "rename_tensor"):
            self.rename_tensor(op.get("from") or op.get("old") or pattern, op["to"] or op["new"])
            return 1
        if kind == "copy_tensor":
            self.copy_tensor(op["from_file"], op.get("source") or pattern,
                             op.get("dest") or op.get("to"))
            return 1
        raise ValueError(f"unknown op {kind!r}")
