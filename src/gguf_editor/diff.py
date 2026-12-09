"""Structural + numeric diff between two GGUF files.

Compares metadata (added/removed/changed, with types) and tensors
(added/removed, type/shape changes, and -- where both sides can be
dequantized -- per-element change counts and float statistics).
Tensors with no codec here are compared as raw bytes.
"""

from __future__ import annotations

import fnmatch
import math
from array import array
from pathlib import Path
from typing import Optional, Union

from .gguf import GGUFFile
from .quant import UnsupportedTensorTypeError, dequantize


def _stats(vals: array) -> Optional[dict]:
    if len(vals) == 0:
        return None
    mean = math.fsum(vals) / len(vals)
    var = math.fsum((v - mean) ** 2 for v in vals) / len(vals)
    return {
        "min": float(min(vals)), "max": float(max(vals)),
        "mean": float(mean), "std": float(math.sqrt(var)),
    }


def _matches(name: str, pattern: Optional[str]) -> bool:
    return pattern is None or fnmatch.fnmatchcase(name, pattern)


def compare(old: GGUFFile, new: GGUFFile, pattern: Optional[str] = None) -> dict:
    result: dict = {
        "metadata": {"added": {}, "removed": {}, "changed": {}},
        "tensors": {"added": [], "removed": [], "changed": [], "unchanged": []},
    }

    old_md, new_md = old.metadata, new.metadata
    for key in sorted(new_md.keys() - old_md.keys()):
        result["metadata"]["added"][key] = {
            "value": new_md[key].to_python(), "type": new_md[key].type_name}
    for key in sorted(old_md.keys() - new_md.keys()):
        result["metadata"]["removed"][key] = {
            "value": old_md[key].to_python(), "type": old_md[key].type_name}
    for key in sorted(old_md.keys() & new_md.keys()):
        o, n = old_md[key], new_md[key]
        if o.type_id != n.type_id or o.to_python() != n.to_python():
            result["metadata"]["changed"][key] = {
                "old": o.to_python(), "new": n.to_python(),
                "old_type": o.type_name, "new_type": n.type_name,
            }

    old_t = {t.name: t for t in old.tensors}
    new_t = {t.name: t for t in new.tensors}
    for name in sorted(new_t.keys() - old_t.keys()):
        if _matches(name, pattern):
            result["tensors"]["added"].append(name)
    for name in sorted(old_t.keys() - new_t.keys()):
        if _matches(name, pattern):
            result["tensors"]["removed"].append(name)

    for name in sorted(old_t.keys() & new_t.keys()):
        if not _matches(name, pattern):
            continue
        o, n = old_t[name], new_t[name]
        if o.type_id == n.type_id and o.dims == n.dims and bytes(o.data) == bytes(n.data):
            result["tensors"]["unchanged"].append(name)
            continue
        entry: dict = {
            "name": name,
            "old_type": o.type_name, "new_type": n.type_name,
            "old_shape": o.shape_display(), "new_shape": n.shape_display(),
            "old_dims": list(o.dims), "new_dims": list(n.dims),
        }
        if o.dims != n.dims:
            entry["note"] = "shape changed; values not compared"
            result["tensors"]["changed"].append(entry)
            continue
        try:
            old_vals = dequantize(o.data, o.type_id, o.numel)
            new_vals = dequantize(n.data, n.type_id, n.numel)
        except UnsupportedTensorTypeError as e:
            entry["values_compared"] = False
            entry["note"] = f"raw bytes differ but values cannot be compared: {e}"
            entry["old_nbytes"] = o.nbytes
            entry["new_nbytes"] = n.nbytes
            if len(o.data) == len(n.data):
                entry["differing_bytes"] = sum(
                    1 for a, b in zip(o.data, n.data) if a != b)
            result["tensors"]["changed"].append(entry)
            continue
        changed_idx = [i for i in range(len(old_vals)) if old_vals[i] != new_vals[i]]
        entry.update({
            "values_compared": True,
            "numel": len(old_vals),
            "changed_elements": len(changed_idx),
            "old_stats": _stats(old_vals),
            "new_stats": _stats(new_vals),
            "max_abs_delta": float(max((abs(new_vals[i] - old_vals[i])
                                         for i in changed_idx), default=0.0)),
            "mean_abs_delta": float(
                math.fsum(abs(new_vals[i] - old_vals[i]) for i in changed_idx)
                / len(changed_idx)) if changed_idx else 0.0,
            "sample_changes": [
                {"index": i, "old": float(old_vals[i]), "new": float(new_vals[i])}
                for i in changed_idx[:8]
            ],
        })
        result["tensors"]["changed"].append(entry)
    return result


def compare_paths(old_path: Union[str, Path], new_path: Union[str, Path],
                  pattern: Optional[str] = None) -> dict:
    return compare(GGUFFile.from_path(old_path), GGUFFile.from_path(new_path),
                   pattern=pattern)
