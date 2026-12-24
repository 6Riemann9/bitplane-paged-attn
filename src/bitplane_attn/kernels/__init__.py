"""Modular Triton GPU kernel subpackage for Bit-Plane Paged Attention."""

from __future__ import annotations

from ._common import _SM_COUNT_CACHE
from ._common import (
    _choose_num_splits,
    _get_sm_count,
    _choose_dual_splits,
    _splitk_reduce_kernel,
    _compute_variable_tail_torch,
    _resolve_score_mode_id,
)
from .paged_dualstream import (
    _paged_anisotropic_score_kernel,
    _paged_dualstream_agg_and_tail_kernel,
    _paged_indexed_int4_splitkv_kernel,
    _paged_indexed_base2_splitkv_kernel,
    _paged_int4_splitkv_kernel,
    triton_paged_int4_decode,
    triton_paged_bitplane_dualstream_decode,
)
from .stage1_stage2 import (
    _bitplane_stage1_kernel,
    _gqa_route_and_tail_kernel,
    _bitplane_stage2_kernel,
    _int4_splitkv_kernel,
    _fp16_splitkv_kernel,
    triton_bitplane_decode,
    triton_int4_paged_decode,
    triton_fp16_paged_decode,
)
from .gated import (
    _anchor_and_tail_kernel,
    _bitplane_singlepass_gated_kernel,
    triton_bitplane_gated_decode,
)
from .dualstream import (
    _ellipsoid_score_kernel,
    _dualstream_agg_and_tail_kernel,
    _indexed_int4_splitkv_kernel,
    _indexed_base2_splitkv_kernel,
    triton_bitplane_dualstream_decode,
)

__all__ = [
    "_SM_COUNT_CACHE",
    "_choose_num_splits",
    "_get_sm_count",
    "_choose_dual_splits",
    "_splitk_reduce_kernel",
    "_compute_variable_tail_torch",
    "_resolve_score_mode_id",
    "_paged_anisotropic_score_kernel",
    "_paged_dualstream_agg_and_tail_kernel",
    "_paged_indexed_int4_splitkv_kernel",
    "_paged_indexed_base2_splitkv_kernel",
    "_paged_int4_splitkv_kernel",
    "triton_paged_int4_decode",
    "triton_paged_bitplane_dualstream_decode",
    "_bitplane_stage1_kernel",
    "_gqa_route_and_tail_kernel",
    "_bitplane_stage2_kernel",
    "_int4_splitkv_kernel",
    "_fp16_splitkv_kernel",
    "triton_bitplane_decode",
    "triton_int4_paged_decode",
    "triton_fp16_paged_decode",
    "_anchor_and_tail_kernel",
    "_bitplane_singlepass_gated_kernel",
    "triton_bitplane_gated_decode",
    "_ellipsoid_score_kernel",
    "_dualstream_agg_and_tail_kernel",
    "_indexed_int4_splitkv_kernel",
    "_indexed_base2_splitkv_kernel",
    "triton_bitplane_dualstream_decode",
]
