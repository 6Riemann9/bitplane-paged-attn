"""Shared split-KV heuristics, Split-K reduction kernel, and routing/tail helpers."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from ..packed_cache import PagedKVBatch

_SM_COUNT_CACHE: dict[int, int] = {}


def _choose_num_splits(batch_size: int, num_kv_heads: int, num_pages: int) -> int:
    """
    自适应选择 Split-KV 并行分片数。
    针对 RTX 5070 Ti (70 SMs) 提高并行分片数以充分隐藏 HBM 访问延迟。
    """
    if num_pages <= 1:
        return max(1, num_pages)
    target_ctas = 512
    total_groups = max(1, batch_size * num_kv_heads)
    ideal_splits = math.ceil(target_ctas / total_groups)
    # 至少保留 ~8 页/分片 以避免过于零碎，上限 64
    max_by_pages = max(1, num_pages // 8)
    # 对中等页数 (< 64 页) 允许更细切分
    if num_pages < 64:
        max_by_pages = max(1, num_pages // 2)
    return max(1, min(64, max_by_pages, ideal_splits))

def _get_sm_count(device: torch.device) -> int:
    """读取并缓存当前 CUDA 设备的流式多处理器 (SM) 数量，热路径零开销。"""
    dev_idx = 0 if device.index is None else int(device.index)
    cached = _SM_COUNT_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    cnt = int(torch.cuda.get_device_properties(device).multi_processor_count)
    _SM_COUNT_CACHE[dev_idx] = cnt
    return cnt

def _choose_dual_splits(
    batch_size: int,
    num_kv_heads: int,
    num_sel_pages: int,
    head_dim: int = 128,
    sm_count: int = 70,
) -> int:
    """
    为 Zero-Branch 双流核自适应分配 Wave-Aligned Split-KV 分片数。
    采用向下整除 SM 并行波容量（280 CTAs @ d=128 / 140 CTAs @ d=256），杜绝尾波溢出。
    """
    if num_sel_pages <= 0:
        return 0
    if num_sel_pages == 1:
        return 1
    ctas_per_sm = 2 if head_dim >= 256 else 4
    wave_cap = max(1, sm_count * ctas_per_sm)
    total_groups = max(1, batch_size * num_kv_heads)
    target_waves = 2 if num_sel_pages >= 128 else 1
    wave_aligned = max(1, (target_waves * wave_cap) // total_groups)
    max_by_pages = max(1, num_sel_pages // 8)
    if num_sel_pages < 32:
        max_by_pages = max(1, num_sel_pages // 2)
    return max(1, min(48, wave_aligned, max_by_pages))

@triton.jit
def _splitk_reduce_kernel(
    part_m_ptr,
    part_l_ptr,
    part_o_ptr,
    tail_m_ptr,
    tail_l_ptr,
    tail_o_ptr,
    out_ptr,
    stride_pm_b,
    stride_pm_h,
    stride_pm_k,
    stride_po_b,
    stride_po_h,
    stride_po_k,
    stride_po_d,
    stride_tm_b,
    stride_tm_h,
    stride_to_b,
    stride_to_h,
    stride_to_d,
    stride_ob,
    stride_oh,
    stride_od,
    num_splits,
    H_q: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    """Split-KV 归约核：稳定合并全部页分片与可选尾部全精统计。"""
    bh = tl.program_id(0)
    b = bh // H_q
    h = bh % H_q

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_DIM

    pm_head = part_m_ptr + b * stride_pm_b + h * stride_pm_h
    pl_head = part_l_ptr + b * stride_pm_b + h * stride_pm_h
    po_head = part_o_ptr + b * stride_po_b + h * stride_po_h

    m_global = tl.full((), -1e20, tl.float32)
    for k in range(0, num_splits):
        l_k = tl.load(pl_head + k * stride_pm_k)
        m_k = tl.load(pm_head + k * stride_pm_k)
        m_global = tl.where(l_k > 0.0, tl.maximum(m_global, m_k), m_global)

    if HAS_TAIL:
        l_t = tl.load(tail_l_ptr + b * stride_tm_b + h * stride_tm_h)
        m_t = tl.load(tail_m_ptr + b * stride_tm_b + h * stride_tm_h)
        m_global = tl.where(l_t > 0.0, tl.maximum(m_global, m_t), m_global)

    l_sum = tl.zeros((), tl.float32)
    o_acc = tl.zeros((BLOCK_D,), tl.float32)
    for k in range(0, num_splits):
        l_k = tl.load(pl_head + k * stride_pm_k)
        m_k = tl.load(pm_head + k * stride_pm_k)
        w_k = tl.where(l_k > 0.0, l_k * tl.exp(m_k - m_global), 0.0)
        o_k = tl.load(po_head + k * stride_po_k + offs_d * stride_po_d, mask=mask_d, other=0.0).to(tl.float32)
        l_sum += w_k
        o_acc += w_k * o_k

    if HAS_TAIL:
        l_t = tl.load(tail_l_ptr + b * stride_tm_b + h * stride_tm_h)
        m_t = tl.load(tail_m_ptr + b * stride_tm_b + h * stride_tm_h)
        w_t = tl.where(l_t > 0.0, l_t * tl.exp(m_t - m_global), 0.0)
        o_t = tl.load(tail_o_ptr + b * stride_to_b + h * stride_to_h + offs_d * stride_to_d, mask=mask_d, other=0.0).to(tl.float32)
        l_sum += w_t
        o_acc += w_t * o_t

    out_vec = o_acc / tl.maximum(l_sum, 1e-30)
    tl.store(out_ptr + b * stride_ob + h * stride_oh + offs_d * stride_od, out_vec, mask=mask_d)

def _compute_variable_tail_torch(
    query: torch.Tensor,
    batch: PagedKVBatch,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """当尾部长度超出核内块上限 (>64) 或批内全无历史页时，支持变长 `tail_lens` 的精确尾部统计。"""
    bsz, h_q, _, head_dim = query.shape
    h_kv = batch.num_kv_heads
    grp = h_q // h_kv
    max_t = batch.max_tail_len
    device = query.device

    if max_t == 0:
        return (
            torch.full((bsz, h_q), -1e20, dtype=torch.float32, device=device),
            torch.zeros((bsz, h_q), dtype=torch.float32, device=device),
            torch.zeros((bsz, h_q, head_dim), dtype=torch.float32, device=device),
        )

    q_g = query.squeeze(2).view(bsz, h_kv, grp, head_dim).float()
    kt = batch.k_tail.float()
    vt = batch.v_tail.float()
    scores_t = torch.matmul(q_g, kt.transpose(-2, -1)) * scaling  # (B, H_kv, G, max_t)
    t_pos = torch.arange(max_t, device=device, dtype=torch.int32)
    mask_t = (t_pos[None, :] < batch.tail_lens[:, None])[:, None, None, :]  # (B, 1, 1, max_t)
    has_t = (batch.tail_lens > 0)[:, None, None]

    scores_masked = torch.where(mask_t, scores_t, torch.full_like(scores_t, -1e20))
    tm_g = scores_masked.max(dim=-1).values
    exp_t = torch.where(mask_t, torch.exp(scores_masked - tm_g.unsqueeze(-1)), 0.0)
    tl_g = torch.where(has_t, exp_t.sum(dim=-1), torch.zeros_like(tm_g))
    probs_t = exp_t / torch.clamp(tl_g.unsqueeze(-1), min=1e-30)
    to_g = torch.matmul(probs_t, vt)
    to_g = torch.where(has_t.unsqueeze(-1), to_g, torch.zeros_like(to_g))

    tm_g = torch.where(has_t, tm_g, torch.full_like(tm_g, -1e20))
    return tm_g.reshape(bsz, h_q), tl_g.reshape(bsz, h_q), to_g.reshape(bsz, h_q, head_dim)

def _resolve_score_mode_id(score_mode: str, beta: float) -> int:
    """将文本页排序策略映射为 Triton 编译常量 ID。"""
    s = score_mode.lower()
    if s == "center" or (s in ("anisotropic", "ellipsoid") and float(beta) <= 0.0):
        return 0
    if s in ("anisotropic", "ellipsoid"):
        return 1
    if s == "box_l1":
        return 2
    raise ValueError(f"不支持的 score_mode={score_mode}，可选 'anisotropic' | 'center' | 'box_l1'")
