"""
Bit-Plane Paged Attention core package.

Eviction-free, PagedAttention-compatible reversible 2+2 bit-plane KV-cache quantization
(2-bit Base + on-demand Dual-Stream / Anchor-Gated 2-bit Residual) and fused Triton GPU
decoding kernels for GQA and Hybrid Attention LLMs.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .packed_cache import (
    PackedBitPlaneKVCache,
    PagedBitPlaneKVPool,
    PagedKVBatch,
    PagedSequenceState,
    pack_2bit_quadrants,
    unpack_2bit_quadrants,
)
from .quant_bitplane import (
    QuantizedBitPlanePages,
    compute_layer_outlier_stats,
    compute_logical_read_bits_per_kv_elem,
    paged_bitplane_attention_decode,
    quantize_nested_4bit_bitplane,
    quantize_uniform_2bit,
)

_LAZY_EXPORTS: dict[str, str] = {
    "BitPlaneCacheLayer": ".hf_cache",
    "BitPlaneDynamicCache": ".hf_cache",
    "triton_bitplane_decode": ".triton_kernels",
    "triton_bitplane_dualstream_decode": ".triton_kernels",
    "triton_bitplane_gated_decode": ".triton_kernels",
    "triton_fp16_paged_decode": ".triton_kernels",
    "triton_int4_paged_decode": ".triton_kernels",
    "triton_paged_bitplane_dualstream_decode": ".triton_kernels",
    "triton_paged_int4_decode": ".triton_kernels",
}

__all__ = [
    "BitPlaneCacheLayer",
    "BitPlaneDynamicCache",
    "PackedBitPlaneKVCache",
    "PagedBitPlaneKVPool",
    "PagedKVBatch",
    "PagedSequenceState",
    "QuantizedBitPlanePages",
    "compute_layer_outlier_stats",
    "compute_logical_read_bits_per_kv_elem",
    "pack_2bit_quadrants",
    "paged_bitplane_attention_decode",
    "quantize_nested_4bit_bitplane",
    "quantize_uniform_2bit",
    "triton_bitplane_decode",
    "triton_bitplane_dualstream_decode",
    "triton_bitplane_gated_decode",
    "triton_fp16_paged_decode",
    "triton_int4_paged_decode",
    "triton_paged_bitplane_dualstream_decode",
    "triton_paged_int4_decode",
    "unpack_2bit_quadrants",
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
