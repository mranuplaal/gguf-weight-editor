# gguf-weight-editor

Inspect and **edit the weights and metadata inside GGUF model files** —
scale a tensor, zero out a layer, poke individual weights, requantize,
rename things, fix metadata — without converting through PyTorch/safetensors.

Pure Python standard library, zero dependencies. Python 3.10+.

```bash
pip install -e .
gguf-edit inspect your-model.gguf
```

## Quick start

```bash
# See what's inside a model
gguf-edit inspect model.gguf
gguf-edit inspect model.gguf --json

# Scale every gate projection by 1.05, zero one layer, write a new file
gguf-edit edit model.gguf -o model-edited.gguf \
    --scale "*.ffn_gate.weight=1.05" \
    --zero "blk.0.attn_output.weight"

# See exactly what an edit changed (metadata, types, per-tensor stats,
# how many elements moved and by how much; --values shows samples)
gguf-edit diff model.gguf model-edited.gguf --values
gguf-edit diff model.gguf model-edited.gguf --json --tensor "*.ffn_gate.weight"

# Change some metadata (typed values; input file is never touched)
gguf-edit metadata model.gguf -o model-edited.gguf \
    --set general.name:string:my-model-v2 \
    --set custom.temperature:f32:0.7 \
    --delete custom.old_key

# See/set exact weights
gguf-edit export-tensor model.gguf --tensor blk.0.attn_q.weight -o q.npy
gguf-edit import-tensor model.gguf --tensor blk.0.attn_q.weight --from q.npy -o out.gguf
```

No real model handy? `python examples/make_demo.py` builds a tiny synthetic
GGUF (including an NVFP4 tensor) and edits it, so you can try everything above.

### Tensor patterns

Weight operations accept glob patterns matched against tensor names:
`blk.0.*.weight`, `*ffn_gate*`, `output.weight`. All matching tensors are edited.

### Edit commands

| Flag | Effect |
|---|---|
| `--scale PATTERN=FACTOR` | multiply weights |
| `--add PATTERN=VALUE` | add a constant |
| `--fill PATTERN=VALUE` / `--zero PATTERN` | set all weights |
| `--clamp PATTERN=MIN:MAX` | clamp range |
| `--set TENSOR:IDX,IDX=VAL,VAL` | set flat element indices of one tensor |
| `--convert PATTERN=TYPE` | requantize/convert type (e.g. `=q8_0`, `=nvfp4`, `=f16`, `=bf16`) |
| `--copy-from FILE --copy SRC=DST` | transplant a tensor from another GGUF |
| `--rename OLD=NEW` | rename a tensor |

Operations run in the order listed above and the input file is only replaced
atomically if you save over it yourself — `--output` to a new path is recommended
while experimenting. **Back up your original model first**, and validate edited
files with your runner (llama.cpp etc.) before trusting them.

### Batch edits with an ops file

For repeatable edits, write a JSON ops file (see `examples/ops.example.json`)
and run `gguf-edit edit model.gguf -o out.gguf --ops ops.json`. Ops:
`scale`, `add`, `fill`, `zero`, `clamp`, `set`, `convert`, `copy_tensor`,
`rename_tensor`, `set_metadata`, `delete_metadata`.

### Python API

```python
from gguf_editor import GGUFEditor

ed = GGUFEditor.open("model.gguf")
print(list(ed.get_values("blk.0.attn_q.weight")[:4]))

ed.scale("*.ffn_gate.weight", 1.05)     # pattern-based
ed.zero("blk.0.attn_output.weight")
ed.set_indices("blk.0.attn_q.weight", [0, 1], [9.5, -9.5])
ed.convert_type("*.weight", "q8_0")     # requantize
ed.set_metadata("general.name", "my-model")   # keeps existing GGUF type
ed.save("model-edited.gguf")            # atomic write

# Or build a GGUF from scratch:
from gguf_editor import TensorInfo, quantize
ed = GGUFEditor.create({"general.architecture": "tiny"},
                       [TensorInfo("weight", (2, 2), 0, quantize([1,2,3,4], "f32"))])
```

## Supported tensor types

Every float operation dequantizes → transforms → requantizes. Types are
grouped by what this version can do with them:

| Capability | Types |
|---|---|
| Load, inspect, and **round-trip byte-for-byte** (untouched tensors are copied raw) | F32, F16, BF16, F64, I8/I16/I32/I64, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0, F8_E4M3 |
| **Read values** (dequantize) | the above **minus** the K-quant, I-quant, TQ, Q1_0/Q2_0 and F8_E4M3 types — i.e. F32/F16/BF16/F64, integers, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1, **MXFP4, NVFP4** |
| **Write values** (quantize, incl. `--convert`) | read types **except Q8_1** (its block stores a kernel sum; convert Q8_1 → `q8_0` explicitly). Includes **NVFP4** and MXFP4 |

So on a Q4_K_M/Q5_K_M model today you can inspect everything and edit
metadata (and any F16/F32 tensors such as norms), but float-editing the
K-quantized weights themselves will tell you the codec isn't implemented
yet — the tensor is left untouched rather than silently corrupted.
K-quant and I-quant codecs are the top roadmap items (below).

### NVFP4 notes

NVFP4 (GGML type 40) is supported for both reading and writing:
64 values per 36-byte block — four UE4M3 scale bytes (one per 16 values)
followed by 32 bytes of E2M1 codes, packed split-half within each
16-value sub-block (byte *j* holds values *j* and *j+8*). Same for
MXFP4 (type 39; 32 values, one E8M0 scale).

One caveat, inherited from the format rather than this tool: some NVFP4
checkpoints (ModelOpt/Flint style) store an extra per-tensor F32 companion
named `<tensor>.scale` that runners multiply in at load time. This editor
follows plain ggml semantics — it edits the NVFP4 blocks themselves and
leaves companions alone, which is exactly right for `--scale`/`--fill`/etc.
But if you **convert** such a tensor to F16/BF16, the converted values will
not include the companion factor; multiply by it yourself afterwards
(or keep the tensor NVFP4).

## How it works

```
src/gguf_editor/
  gguf.py    GGUF v1-v3 reader/writer: metadata (type-preserving), tensor
             directory, alignment-aware offsets; always writes v3
  quant.py   tensor-type registry (all GGML block sizes) + dequantize /
             quantize codecs for the supported types
  editor.py  GGUFEditor: pattern float ops, metadata edits, JSON ops
  diff.py    file-vs-file comparison (metadata, types, value statistics)
  npyio.py   dependency-free .npy read/write for tensor export/import
  cli.py     the gguf-edit command line interface
tests/       byte-level fixture builder + unittest suite (no pytest needed)
examples/    make_demo.py (synthetic model), ops.example.json
```

## Limitations (current)

- **CPU-only, pure-Python codecs.** Correct and dependency-free, but slow on
  multi-GB models (dequantize/requantize loops in Python). Untouched tensors
  are still copied raw, and metadata-only edits are fast.
- **Whole file in memory.** The model is loaded fully; you need RAM roughly
  the size of the model (plus the edited tensors). A mmap/lazy backend is planned.
- **K-quant / I-quant codecs not yet implemented** (values can't be edited;
  files still load and round-trip). See supported-types table.
- **Requantization is lossy.** Editing a Q4_0 tensor and writing it back as
  Q4_0 re-derives block scales; expect small numeric drift. Converting
  between quantized types compounds quantization error. Editing F32/F16
  tensors, or scaling, introduces the least drift.
- GGUF v1/v2 inputs are upgraded to v3 on write.

## Roadmap

1. K-quant codecs (Q2_K…Q6_K, Q8_K), then I-quants (IQ\*) — unlocks float
   editing on most quantized checkpoints.
2. Optional NumPy backend for the codecs (same API, much faster), keeping
   the stdlib fallback.
3. Memory-mapped/lazy tensor access so huge models don't need full RAM.
4. Tensor surgery: delete/add tensors, merge/average two models (model soup),
   slice rows/columns consistently across a layer set.
5. A small interactive REPL for exploring tensors before editing.

## Development

```bash
pip install -e .            # or just use PYTHONPATH=src
PYTHONPATH=src python -m unittest discover -s tests -v
python examples/make_demo.py
```

Tests build a tiny GGUF byte-by-byte with `struct` (independent of the
library's writer) and cover parsing, round-tripping, metadata typing,
float ops, NVFP4/MXFP4 codecs, and the CLI. They run under plain
`unittest` (pytest also works).

## Credits / license

Built against the public GGUF/ggml format documentation and the
`gguf-py` reference constants (type ids, block sizes). Not affiliated with
llama.cpp/ggml. MIT licensed — see `LICENSE`.
