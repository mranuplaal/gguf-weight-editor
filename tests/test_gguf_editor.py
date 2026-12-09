"""Tests for gguf-weight-editor.

The tiny GGUF fixture is built byte-by-byte with struct (not through the
library's own writer), so parser/writer bugs can't cancel each other out.
Run with:  PYTHONPATH=src python -m unittest discover -s tests -v
"""

import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from gguf_editor import GGUFEditor, GGUFFile, TensorInfo, diff_gguf, quantize
from gguf_editor.cli import main as cli_main
from gguf_editor.gguf import GGUFError
from gguf_editor.quant import UnsupportedTensorTypeError, dequantize


def _s(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def build_tiny_gguf() -> bytes:
    """weight(F32 2x2)=[1,2,3,4], qweight(Q8_0,32)=0.5*[-16..15],
    nvweight(NVFP4,64): scale byte 0x38 (raw 1.0), codes lo=1 hi=2."""
    f32_data = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    q8_data = struct.pack("<e", 0.5) + struct.pack("<32b", *range(-16, 16))
    # NVFP4 block: d[4] then qs[32]; byte 0x21 -> lo code1 (0.5), hi code2 (1.0)
    nv_data = bytes([0x38] * 4 + [0x21] * 32)

    tensors = [
        ("weight", (2, 2), 0, f32_data, 0),
        ("qweight", (32,), 8, q8_data, 32),
        ("nvweight", (64,), 40, nv_data, 96),
    ]

    def header(offsets):
        out = bytearray(b"GGUF")
        out += struct.pack("<IQQ", 3, len(tensors), 5)
        # general.alignment = u32 32
        out += _s("general.alignment") + struct.pack("<II", 4, 32)
        out += _s("general.name") + struct.pack("<I", 8) + _s("tiny-test")
        out += _s("general.architecture") + struct.pack("<I", 8) + _s("tiny")
        out += _s("custom.enabled") + struct.pack("<IB", 7, 1)
        # custom.scores = array f32 [0.5, 1.5]
        out += _s("custom.scores") + struct.pack("<IIQ", 9, 6, 2) + struct.pack("<2f", 0.5, 1.5)
        for (name, dims, tid, _data, _off), off in zip(tensors, offsets):
            out += _s(name)
            out += struct.pack("<I", len(dims))
            for d in dims:
                out += struct.pack("<Q", d)
            out += struct.pack("<IQ", tid, off)
        return bytes(out)

    hdr = header([t[4] for t in tensors])
    hdr += bytes((32 - len(hdr) % 32) % 32)
    body = bytearray()
    body += f32_data + bytes(16) + q8_data  # offset 0, pad to 32, offset 32
    body += bytes(96 - len(body)) + nv_data  # pad to offset 96
    return hdr + bytes(body)


class ParserTests(unittest.TestCase):
    def setUp(self):
        self.raw = build_tiny_gguf()
        self.f = GGUFFile.from_bytes(self.raw)

    def test_metadata_types_preserved(self):
        md = self.f.metadata
        self.assertEqual(md["general.alignment"].type_name, "UINT32")
        self.assertEqual(md["general.alignment"].value, 32)
        self.assertEqual(md["general.name"].value, "tiny-test")
        self.assertEqual(md["custom.enabled"].value, True)
        self.assertEqual(md["custom.scores"].type_name, "ARRAY")
        self.assertEqual(md["custom.scores"].elem_type, 6)
        self.assertEqual(md["custom.scores"].value, [0.5, 1.5])

    def test_tensors_and_offsets(self):
        self.assertEqual([t.name for t in self.f.tensors],
                         ["weight", "qweight", "nvweight"])
        self.assertEqual([t.offset for t in self.f.tensors], [0, 32, 96])
        self.assertEqual(self.f.get_tensor("weight").dims, (2, 2))
        self.assertEqual(self.f.get_tensor("qweight").type_name, "Q8_0")
        self.assertEqual(self.f.get_tensor("nvweight").type_name, "NVFP4")
        self.assertEqual(self.f.get_tensor("nvweight").nbytes, 36)

    def test_roundtrip_is_byte_identical(self):
        self.assertEqual(self.f.to_bytes(), self.raw)

    def test_bad_magic_rejected(self):
        with self.assertRaises(GGUFError):
            GGUFFile.from_bytes(b"NOPE" + self.raw[4:])

    def test_truncated_rejected(self):
        with self.assertRaises(GGUFError):
            GGUFFile.from_bytes(self.raw[:-10])


class EditorTests(unittest.TestCase):
    def setUp(self):
        self.editor = GGUFEditor(GGUFFile.from_bytes(build_tiny_gguf()))

    def values(self, name):
        return list(self.editor.get_values(name))

    def test_scale_f32(self):
        self.editor.scale("weight", 2.0)
        self.assertEqual(self.values("weight"), [2.0, 4.0, 6.0, 8.0])

    def test_scale_q8_0_doubles_approximately(self):
        before = self.values("qweight")
        self.editor.scale("qweight", 2.0)
        after = self.values("qweight")
        for b, a in zip(before, after):
            self.assertAlmostEqual(a, 2 * b, delta=0.15)

    def test_zero_and_fill_by_pattern(self):
        self.editor.zero("weight")
        self.assertEqual(self.values("weight"), [0.0] * 4)
        self.editor.fill("*weight", 1.5)  # matches all three tensors
        self.assertEqual(self.values("weight"), [1.5] * 4)
        self.assertEqual(self.values("nvweight")[0], 1.5)

    def test_set_indices(self):
        self.editor.set_indices("weight", [0, 3], [10.0, 40.0])
        self.assertEqual(self.values("weight"), [10.0, 2.0, 3.0, 40.0])
        with self.assertRaises(IndexError):
            self.editor.set_indices("weight", [4], [1.0])

    def test_convert_f32_to_q8_0_and_back(self):
        # Quantized types need the block size (32 for Q8_0) to divide the
        # element count, so use a dedicated 32-element F32 tensor here.
        vals = [i * 0.5 for i in range(32)]
        ed = GGUFEditor(GGUFFile.create(
            {}, [TensorInfo("w", (32,), 0, quantize(vals, 0))]))
        ed.convert_type("w", "q8_0")
        self.assertEqual(ed.get_tensor("w").type_name, "Q8_0")
        for got, want in zip(ed.get_values("w"), vals):
            self.assertAlmostEqual(got, want, delta=0.1)  # lossy requantize
        q8_vals = list(ed.get_values("w"))
        ed.convert_type("w", "f16")
        self.assertEqual(ed.get_tensor("w").type_name, "F16")
        for got, want in zip(ed.get_values("w"), q8_vals):
            self.assertAlmostEqual(got, want, delta=0.01)

    def test_metadata_edit_preserves_type(self):
        self.editor.set_metadata("general.alignment", 64)
        self.assertEqual(self.f_md("general.alignment").type_name, "UINT32")
        self.editor.set_metadata("general.name", "renamed")
        self.assertEqual(self.f_md("general.name").value, "renamed")
        self.editor.delete_metadata("custom.enabled")
        self.assertNotIn("custom.enabled", self.editor.file.metadata)

    def f_md(self, key):
        return self.editor.file.metadata[key]

    def test_rename_tensor(self):
        self.editor.rename_tensor("weight", "embd.weight")
        self.assertIn("embd.weight", self.editor.tensor_names())
        with self.assertRaises(ValueError):
            self.editor.rename_tensor("qweight", "embd.weight")

    def test_no_match_raises(self):
        with self.assertRaises(KeyError):
            self.editor.scale("does.not.exist", 2.0)

    def test_apply_ops(self):
        n = self.editor.apply_ops([
            {"op": "scale", "tensor": "weight", "factor": 3},
            {"op": "set_metadata", "key": "general.name", "value": "ops-test"},
            {"op": "zero", "tensor": "qweight"},
        ])
        self.assertEqual(n, 3)
        self.assertEqual(self.values("weight"), [3.0, 6.0, 9.0, 12.0])
        self.assertEqual(self.f_md("general.name").value, "ops-test")
        self.assertEqual(self.values("qweight")[5], 0.0)

    def test_unsupported_type_is_left_alone(self):
        # A Q4_K tensor (144 bytes / 256 elems): known size, no codec yet.
        t = TensorInfo("kweight", (256,), 12, bytes(144))
        ed = GGUFEditor(GGUFFile.create({}, [t]))
        with self.assertRaises(UnsupportedTensorTypeError):
            ed.scale("kweight", 2.0)
        self.assertEqual(t.data, bytes(144))  # untouched

    def test_save_roundtrip_through_disk(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "out.gguf"
            self.editor.scale("weight", 10.0)
            self.editor.save(path)
            reopened = GGUFEditor.open(path)
            self.assertEqual(list(reopened.get_values("weight")), [10.0, 20.0, 30.0, 40.0])


class QuantTests(unittest.TestCase):
    def test_nvfp4_dequantize_handcrafted(self):
        data = bytes([0x38] * 4 + [0x21] * 32)
        vals = dequantize(data, 40, 64)
        # lo nibble code 1 -> 0.5, hi code 2 -> 1.0, scale raw(0x38)=1.0
        self.assertEqual(list(vals[:8]), [0.5] * 8)
        self.assertEqual(list(vals[8:16]), [1.0] * 8)
        self.assertEqual(list(vals[16:24]), [0.5] * 8)

    def test_nvfp4_quantize_roundtrip(self):
        vals = [0.0, 0.5, -1.0, 1.5, -2.0, 3.0, -4.0, 6.0] * 8  # 64 values
        raw = quantize(vals, 40)
        self.assertEqual(len(raw), 36)
        back = dequantize(raw, 40, 64)
        for got, want in zip(back, vals):
            self.assertAlmostEqual(got, want, delta=0.1)

    def test_nvfp4_scale_via_editor(self):
        ed = GGUFEditor(GGUFFile.from_bytes(build_tiny_gguf()))
        ed.scale("nvweight", 2.0)
        vals = list(ed.get_values("nvweight"))
        # Requantized as NVFP4, so values are approximate (UE4M3 scale grid).
        for v in vals[:8]:
            self.assertAlmostEqual(v, 1.0, delta=0.1)
        for v in vals[8:16]:
            self.assertAlmostEqual(v, 2.0, delta=0.15)

    def test_mxfp4_roundtrip(self):
        vals = [0.0, 1.0, -2.0, 3.0] * 8  # 32 values
        raw = quantize(vals, 39)
        self.assertEqual(len(raw), 17)
        back = dequantize(raw, 39, 32)
        for got, want in zip(back, vals):
            self.assertAlmostEqual(got, want, delta=0.2)

    def test_bf16_roundtrip(self):
        vals = [1.0, -2.5, 0.0, 100.0]
        back = dequantize(quantize(vals, 30), 30, 4)
        for got, want in zip(back, vals):
            self.assertAlmostEqual(got, want, delta=0.5)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.src = Path(self.td.name) / "tiny.gguf"
        self.src.write_bytes(build_tiny_gguf())

    def tearDown(self):
        self.td.cleanup()

    def run_cli(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(argv)
        return code, buf.getvalue()

    def test_inspect_json(self):
        code, out = self.run_cli(["inspect", str(self.src), "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["metadata"]["general.name"], "tiny-test")
        self.assertEqual([t["name"] for t in data["tensors"]],
                         ["weight", "qweight", "nvweight"])

    def test_edit_scale(self):
        out_path = Path(self.td.name) / "scaled.gguf"
        code, out = self.run_cli(
            ["edit", str(self.src), "-o", str(out_path), "--scale", "weight=2.5"])
        self.assertEqual(code, 0, out)
        ed = GGUFEditor.open(out_path)
        self.assertEqual(list(ed.get_values("weight")), [2.5, 5.0, 7.5, 10.0])

    def test_metadata_set_typed(self):
        out_path = Path(self.td.name) / "meta.gguf"
        code, out = self.run_cli([
            "metadata", str(self.src), "-o", str(out_path),
            "--set", "general.name:string:hello:world",
            "--set", "custom.ratio:f32:0.25",
            "--set", "custom.ids:u32[]:[1,2,3]",
        ])
        self.assertEqual(code, 0, out)
        f = GGUFFile.from_path(out_path)
        self.assertEqual(f.metadata["general.name"].value, "hello:world")
        self.assertEqual(f.metadata["custom.ratio"].type_name, "FLOAT32")
        self.assertEqual(f.metadata["custom.scores"].value, [0.5, 1.5])
        self.assertEqual(f.metadata["custom.ids"].value, [1, 2, 3])

    def test_export_import_npy(self):
        npy_path = Path(self.td.name) / "weight.npy"
        code, out = self.run_cli([
            "export-tensor", str(self.src), "--tensor", "weight", "-o", str(npy_path)])
        self.assertEqual(code, 0, out)
        out_path = Path(self.td.name) / "imported.gguf"
        code, out = self.run_cli([
            "import-tensor", str(self.src), "--tensor", "weight",
            "--from", str(npy_path), "-o", str(out_path)])
        self.assertEqual(code, 0, out)
        ed = GGUFEditor.open(out_path)
        self.assertEqual(list(ed.get_values("weight")), [1.0, 2.0, 3.0, 4.0])


class DiffTests(unittest.TestCase):
    def test_diff_detects_metadata_and_weight_changes(self):
        old = GGUFFile.from_bytes(build_tiny_gguf())
        ed = GGUFEditor(GGUFFile.from_bytes(build_tiny_gguf()))
        ed.scale("weight", 2.0)
        ed.convert_type("nvweight", "f16")
        ed.set_metadata("general.name", "diff-test")
        ed.set_metadata("custom.new_key", "hello")
        ed.delete_metadata("custom.enabled")
        new = ed.file

        d = diff_gguf(old, new)
        self.assertEqual(d["metadata"]["changed"]["general.name"]["new"], "diff-test")
        self.assertEqual(d["metadata"]["added"]["custom.new_key"]["value"], "hello")
        self.assertIn("custom.enabled", d["metadata"]["removed"])

        changed = {c["name"]: c for c in d["tensors"]["changed"]}
        self.assertEqual(set(changed), {"weight", "nvweight"})
        self.assertEqual(changed["weight"]["changed_elements"], 4)
        self.assertEqual(changed["weight"]["sample_changes"][0],
                         {"index": 0, "old": 1.0, "new": 2.0})
        self.assertEqual(changed["nvweight"]["new_type"], "F16")
        self.assertIn("qweight", d["tensors"]["unchanged"])

    def test_diff_identical_files_is_empty(self):
        f = GGUFFile.from_bytes(build_tiny_gguf())
        d = diff_gguf(f, GGUFFile.from_bytes(build_tiny_gguf()))
        self.assertEqual(d["metadata"], {"added": {}, "removed": {}, "changed": {}})
        self.assertEqual(d["tensors"]["changed"], [])
        self.assertEqual(len(d["tensors"]["unchanged"]), 3)


if __name__ == "__main__":
    unittest.main()
