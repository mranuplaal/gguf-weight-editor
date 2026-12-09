"""Command line interface: ``gguf-edit``.

Subcommands: inspect, metadata, edit, export-tensor, import-tensor.
Run ``gguf-edit --help`` or ``gguf-edit edit --help`` for details.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import diff as gguf_diff
from . import npyio
from .editor import GGUFEditor
from .gguf import metadata_value
from .quant import UnsupportedTensorTypeError


def _parse_floats(text: str) -> list:
    return [float(x) for x in str(text).split(",") if x.strip() != ""]


def _parse_typed_set(spec: str) -> tuple:
    """Parse 'key:type:value' (type may be 'u32[]'), 'key:type[]:[1,2]',
    or the shorthand 'key=value' (string). Returns (key, GGUFValue)."""
    eq = spec.find("=")
    colon = spec.find(":")
    if eq != -1 and (colon == -1 or eq < colon):
        key, raw = spec[:eq], spec[eq + 1:]
        return key, metadata_value(raw, type_name="string")
    parts = spec.split(":", 2)
    if len(parts) < 3:
        raise ValueError(
            f"--set expects key:type:value (e.g. general.name:string:MyModel), got {spec!r}"
        )
    key, type_token, raw = parts
    type_token = type_token.strip()
    if type_token.endswith("[]"):
        elem_token = type_token[:-2]
        raw_stripped = raw.strip()
        if raw_stripped.startswith("["):
            items = json.loads(raw_stripped)
        elif raw_stripped == "":
            items = []
        else:
            items = raw_stripped.split(",")
        # Let metadata_value coerce scalar strings to the element type.
        coerced = [_coerce_cli_scalar(item, elem_token) for item in items]
        value = metadata_value(coerced, type_name=type_token)
        return key, value
    value = metadata_value(_coerce_cli_scalar(raw, type_token), type_name=type_token)
    return key, value


def _coerce_cli_scalar(raw, type_token: str):
    t = type_token.strip().upper()
    if t in ("STRING", "STR"):
        return str(raw)
    if t in ("BOOL", "BOOLEAN"):
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in ("1", "true", "yes", "on")
    if t in ("FLOAT32", "F32", "FLOAT", "F", "FLOAT64", "F64", "DOUBLE"):
        return float(raw)
    # integer types
    if isinstance(raw, int):
        return raw
    return int(str(raw).strip(), 0)


def _split_pattern_value(spec: str) -> tuple:
    if "=" not in spec:
        raise ValueError(f"expected PATTERN=VALUE, got {spec!r}")
    pattern, raw = spec.rsplit("=", 1)
    return pattern, raw


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gguf-edit",
        description="Inspect and edit weights/metadata in GGUF files.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("inspect", help="show metadata and the tensor directory")
    pi.add_argument("file")
    pi.add_argument("--json", action="store_true", help="machine-readable output")
    pi.add_argument("--tensor", metavar="PATTERN", help="only show tensors matching this glob")

    pd = sub.add_parser("diff", help="show metadata/tensor differences between two files")
    pd.add_argument("old_file")
    pd.add_argument("new_file")
    pd.add_argument("--json", action="store_true", help="machine-readable output")
    pd.add_argument("--tensor", metavar="PATTERN", help="only compare tensors matching this glob")
    pd.add_argument("--values", action="store_true", help="show sample changed element values")

    pm = sub.add_parser("metadata", help="show or edit metadata values")
    pm.add_argument("file")
    pm.add_argument("-o", "--output", help="write the edited file here (required with --set/--delete)")
    pm.add_argument("--set", action="append", default=[], metavar="KEY:TYPE:VALUE",
                    help="repeatable, e.g. --set general.name:string:MyModel --set custom.ratio:f32:0.5")
    pm.add_argument("--delete", action="append", default=[], metavar="KEY", help="repeatable")
    pm.add_argument("--json", action="store_true", help="print metadata as JSON")

    pe = sub.add_parser("edit", help="apply weight edits and write a new file")
    pe.add_argument("file")
    pe.add_argument("-o", "--output", required=True, help="output .gguf file")
    pe.add_argument("--ops", metavar="OPS.json", help="apply a JSON ops file first (see examples/)")
    pe.add_argument("--scale", action="append", default=[], metavar="PATTERN=FACTOR")
    pe.add_argument("--add", action="append", default=[], metavar="PATTERN=VALUE")
    pe.add_argument("--fill", action="append", default=[], metavar="PATTERN=VALUE")
    pe.add_argument("--zero", action="append", default=[], metavar="PATTERN")
    pe.add_argument("--clamp", action="append", default=[], metavar="PATTERN=MIN:MAX")
    pe.add_argument("--set", action="append", default=[], metavar="TENSOR:IDX,IDX=VAL,VAL",
                    help="set flat element indices of one tensor, e.g. --set blk.0.weight:0,3=9.5")
    pe.add_argument("--convert", action="append", default=[], metavar="PATTERN=TYPE",
                    help="requantize to TYPE, e.g. --convert '*.weight=nvfp4'")
    pe.add_argument("--copy-from", metavar="OTHER.gguf", help="file to copy tensors from (with --copy)")
    pe.add_argument("--copy", action="append", default=[], metavar="SRC=DST")
    pe.add_argument("--rename", action="append", default=[], metavar="OLD=NEW")

    px = sub.add_parser("export-tensor", help="export one tensor's values as .npy")
    px.add_argument("file")
    px.add_argument("--tensor", required=True)
    px.add_argument("-o", "--output", required=True)

    pit = sub.add_parser("import-tensor", help="replace one tensor's values from a .npy file")
    pit.add_argument("file")
    pit.add_argument("--tensor", required=True)
    pit.add_argument("--from", dest="from_file", required=True, metavar="DATA.npy")
    pit.add_argument("-o", "--output", required=True)
    pit.add_argument("--type", metavar="TYPE", help="store as TYPE instead of the tensor's current type")

    return p


def _cmd_inspect(args) -> int:
    editor = GGUFEditor.open(args.file)
    if args.json:
        print(json.dumps(editor.inspect_dict(pattern=args.tensor), indent=2))
        return 0
    info = editor.inspect_dict(pattern=args.tensor)
    print(f"GGUF file: {args.file}")
    print(f"  version: loaded v{info['loaded_version']}, writes v{info['version']}; alignment: {info['alignment']}")
    print(f"  metadata ({len(info['metadata'])} keys):")
    for k, v in info['metadata'].items():
        print(f"    {k} = {v!r}")
    print(f"  tensors ({len(info['tensors'])} shown of {editor.file.summary()['tensor_count']}):")
    for t in info["tensors"]:
        print(f"    {t['name']:<48} {t['shape']:<18} {t['type']:<8} {t['nbytes']:>12} bytes")
    return 0


def _short_repr(value, limit=80):
    text = repr(value)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _fmt_stats(stats):
    if not stats:
        return "n/a"
    return f"min={stats['min']:.6g} max={stats['max']:.6g} mean={stats['mean']:.6g} std={stats['std']:.6g}"


def _cmd_diff(args) -> int:
    result = gguf_diff.compare_paths(args.old_file, args.new_file, pattern=args.tensor)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    md = result["metadata"]
    print(f"Diff: {args.old_file} -> {args.new_file}")
    if md["added"] or md["removed"] or md["changed"]:
        print("Metadata:")
        for key, info in md["added"].items():
            print(f"  + {key} ({info['type']}) = {_short_repr(info['value'])}")
        for key, info in md["removed"].items():
            print(f"  - {key} ({info['type']}) = {_short_repr(info['value'])}")
        for key, info in md["changed"].items():
            print(f"  ~ {key} ({info['old_type']} -> {info['new_type']}): "
                  f"{_short_repr(info['old'])} -> {_short_repr(info['new'])}")
    else:
        print("Metadata: unchanged")

    tensors = result["tensors"]
    print("Tensors:")
    for name in tensors["added"]:
        print(f"  + {name} (added)")
    for name in tensors["removed"]:
        print(f"  - {name} (removed)")
    for entry in tensors["changed"]:
        type_part = (f"{entry['old_type']} -> {entry['new_type']}"
                     if entry["old_type"] != entry["new_type"] else entry["old_type"])
        shape_part = (f"{entry['old_shape']} -> {entry['new_shape']}"
                      if entry["old_shape"] != entry["new_shape"] else entry["old_shape"])
        print(f"  ~ {entry['name']} ({type_part}, {shape_part}):", end="")
        if entry.get("values_compared"):
            print(f" {entry['changed_elements']}/{entry['numel']} elements changed, "
                  f"max|delta|={entry['max_abs_delta']:.6g}, mean|delta|={entry['mean_abs_delta']:.6g}")
            print(f"      old: {_fmt_stats(entry['old_stats'])}")
            print(f"      new: {_fmt_stats(entry['new_stats'])}")
            if args.values:
                for change in entry["sample_changes"]:
                    print(f"      #{change['index']}: {change['old']:.6g} -> {change['new']:.6g}")
        else:
            print(f" {entry.get('note', 'changed')}")
    if tensors["unchanged"]:
        print(f"  unchanged ({len(tensors['unchanged'])}): " + ", ".join(tensors["unchanged"]))
    if not (tensors["added"] or tensors["removed"] or tensors["changed"]):
        print("  no tensor changes")
    return 0


def _cmd_metadata(args) -> int:
    editor = GGUFEditor.open(args.file)
    if args.json and not args.set and not args.delete:
        print(json.dumps(editor.file.metadata_dict(), indent=2))
        return 0
    if not args.set and not args.delete:
        for k, v in editor.file.metadata.items():
            print(f"{k} ({v.type_name}) = {v.to_python()!r}")
        return 0
    if not args.output:
        raise ValueError("--set/--delete need -o/--output (the input file is never modified implicitly)")
    for spec in args.set:
        key, value = _parse_typed_set(spec)
        editor.file.metadata[key] = value
    for key in args.delete:
        editor.delete_metadata(key)
    out = editor.save(args.output)
    print(f"wrote {out}")
    return 0


def _cmd_edit(args) -> int:
    editor = GGUFEditor.open(args.file)
    touched = 0

    if args.ops:
        data = json.loads(Path(args.ops).read_text(encoding="utf-8"))
        ops = data.get("ops") if isinstance(data, dict) else data
        if not isinstance(ops, list):
            raise ValueError("--ops file must be a JSON list, or an object with an 'ops' list")
        touched += editor.apply_ops(ops)

    if args.copy:
        if not args.copy_from:
            raise ValueError("--copy needs --copy-from OTHER.gguf")
        for spec in args.copy:
            src, dst = _split_pattern_value(spec)
            editor.copy_tensor(args.copy_from, src, dst)
            touched += 1

    for spec in args.scale:
        pattern, raw = _split_pattern_value(spec)
        touched += editor.scale(pattern, float(raw))
    for spec in args.add:
        pattern, raw = _split_pattern_value(spec)
        touched += editor.add_scalar(pattern, float(raw))
    for spec in args.fill:
        pattern, raw = _split_pattern_value(spec)
        touched += editor.fill(pattern, float(raw))
    for pattern in args.zero:
        touched += editor.zero(pattern)
    for spec in args.clamp:
        pattern, raw = _split_pattern_value(spec)
        bounds = raw.split(":")
        if len(bounds) != 2:
            raise ValueError(f"--clamp expects PATTERN=MIN:MAX, got {spec!r}")
        touched += editor.clamp(pattern, float(bounds[0]), float(bounds[1]))
    for spec in args.set:
        if "=" not in spec or ":" not in spec:
            raise ValueError(f"--set expects TENSOR:IDX,IDX=VAL,VAL, got {spec!r}")
        left, raw_vals = spec.rsplit("=", 1)
        name, raw_idx = left.rsplit(":", 1)
        indices = [int(x) for x in raw_idx.split(",") if x.strip() != ""]
        values = _parse_floats(raw_vals)
        editor.set_indices(name, indices, values if len(values) == len(indices) else values[0])
        touched += 1
    for spec in args.convert:
        pattern, raw = _split_pattern_value(spec)
        touched += editor.convert_type(pattern, raw.strip())
    for spec in args.rename:
        old, new = _split_pattern_value(spec)
        editor.rename_tensor(old, new)
        touched += 1

    if touched == 0:
        raise ValueError("no edits requested; pass e.g. --scale, --zero or --ops")
    out = editor.save(args.output)
    print(f"wrote {out} ({touched} tensor operation(s))")
    return 0


def _cmd_export(args) -> int:
    editor = GGUFEditor.open(args.file)
    tensor = editor.get_tensor(args.tensor)
    values = editor.get_values(args.tensor)
    npyio.write_npy(args.output, values, tensor.dims)
    print(f"wrote {args.output} ({len(values)} values from {args.tensor})")
    return 0


def _cmd_import(args) -> int:
    editor = GGUFEditor.open(args.file)
    tensor = editor.get_tensor(args.tensor)
    values, shape = npyio.read_npy(args.from_file)
    expected_shape = tuple(reversed(tensor.dims))
    if tuple(shape) != expected_shape:
        raise ValueError(
            f".npy shape {shape} does not match tensor {args.tensor} shape "
            f"{expected_shape} (reversed GGUF dims)"
        )
    editor.set_values(args.tensor, values, type_name=args.type)
    out = editor.save(args.output)
    print(f"wrote {out} (imported {len(values)} values into {args.tensor})")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "inspect": _cmd_inspect,
        "diff": _cmd_diff,
        "metadata": _cmd_metadata,
        "edit": _cmd_edit,
        "export-tensor": _cmd_export,
        "import-tensor": _cmd_import,
    }
    try:
        return handlers[args.command](args)
    except UnsupportedTensorTypeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # CLI boundary: report, don't traceback-dump
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
