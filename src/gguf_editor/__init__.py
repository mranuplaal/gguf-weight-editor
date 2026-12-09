"""gguf-weight-editor: inspect and edit weights/metadata in GGUF files."""

from .diff import compare as diff_gguf
from .diff import compare_paths as diff_gguf_paths
from .editor import GGUFEditor
from .gguf import GGUFError, GGUFFile, GGUFValue, MetadataType, TensorInfo, metadata_value
from .quant import (
    DEQUANTIZE_SUPPORTED,
    QUANTIZE_SUPPORTED,
    TYPE_INFO,
    UnsupportedTensorTypeError,
    dequantize,
    quantize,
    resolve_type_id,
)

__version__ = "0.1.0"

__all__ = [
    "diff_gguf",
    "diff_gguf_paths",
    "GGUFEditor",
    "GGUFError",
    "GGUFFile",
    "GGUFValue",
    "MetadataType",
    "TensorInfo",
    "metadata_value",
    "TYPE_INFO",
    "DEQUANTIZE_SUPPORTED",
    "QUANTIZE_SUPPORTED",
    "UnsupportedTensorTypeError",
    "dequantize",
    "quantize",
    "resolve_type_id",
    "__version__",
]
