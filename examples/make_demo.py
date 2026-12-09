"""Create a tiny synthetic GGUF model, then edit it with the library.

Run from the project root (no install needed):

    python examples/make_demo.py

Produces examples/demo.gguf and examples/demo-edited.gguf, and prints the
weight tensor before/after.  Try `gguf-edit inspect examples/demo.gguf`
on the results afterwards.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gguf_editor import GGUFEditor, TensorInfo, quantize

HERE = Path(__file__).resolve().parent


def main() -> None:
    # A 2x2 F32 weight and a 64-value NVFP4 weight, built from scratch.
    weight = [1.0, 2.0, 3.0, 4.0]
    nvfp4_values = [0.5, -1.0, 2.0, -0.5] * 16
    editor = GGUFEditor.create(
        metadata={
            "general.architecture": "tiny-demo",
            "general.name": "demo-model",
        },
        tensors=[
            TensorInfo("weight", (2, 2), 0, quantize(weight, 0)),
            TensorInfo("nvweight", (64,), 40, quantize(nvfp4_values, 40)),
        ],
    )
    src = HERE / "demo.gguf"
    editor.save(src)
    print(f"wrote {src}")
    print(f"  weight before: {list(editor.get_values('weight'))}")
    print(f"  nvweight[0:4] before: {list(editor.get_values('nvweight')[:4])}")

    # Edit: scale both tensors, prove it by reading the values back.
    editor.scale("weight", 2.0)
    editor.scale("nvweight", 0.5)
    editor.set_metadata("general.name", "demo-model-edited")
    out = HERE / "demo-edited.gguf"
    editor.save(out)
    print(f"wrote {out}")
    print(f"  weight after:  {list(editor.get_values('weight'))}")
    print(f"  nvweight[0:4] after: {list(editor.get_values('nvweight')[:4])}")


if __name__ == "__main__":
    main()
