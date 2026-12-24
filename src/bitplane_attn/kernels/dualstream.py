"""Contiguous-page Dual-Stream (Hot INT4 + Warm Base2) Split-KV Triton kernels."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ..packed_cache import PackedBitPlaneKVCache, PagedKVBatch
from ..quant_bitplane import compute_logical_read_bits_per_kv_elem

from ._common import _choose_dual_splits, _choose_num_splits, _get_sm_count, _splitk_reduce_kernel
from .paged_dualstream import triton_paged_bitplane_dualstream_decode
from .stage1_stage2 import triton_int4_paged_decode


@triton.jit
def _ellipsoid_score_kernel(
    q_ptr,
    k_min_ptr,
    k_scale_ptr,
    head_scores_ptr,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_km_b,
    stride_km_h,
    stride_km_p,
    stride_km_d,
    stride_hs_b,
    stride_hs_h,
    stride_hs_p,
    scaling,
    beta,
    num_pages,
    H_kv: tl.constexpr,
    G: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_P: tl.constexpr,
    USE_ELLIPSOID: tl.constexpr,
):
    """
    零额外元数据各向异性页排序启发式打分核（Grid = (B * H_kv, cdiv(P, BLOCK_P))）：
      复用已有页尺度的 (k_min, k_scale) 构造页中心 k_mid = k_min + 7.5*k_scale 与半宽 7.5*k_scale，
      使用 FP16 Tensor Core 计算每头页排序分（非严格数学上界），可选叠加各向异性 L2 项。
    """
    b_kv = tl.program_id(0)
    p_blk = tl.program_id(1)
    b = b_kv // H_kv
    kv_h = b_kv % H_kv

    offs_g = tl.arange(0, BLOCK_G)
    mask_g = offs_g < G
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_DIM
    offs_p = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
    mask_p = offs_p < num_pages

    q_tile = tl.load(
        q_ptr + b * stride_qb + (kv_h * G + offs_g[:, None]) * stride_qh + offs_d[None, :] * stride_qd,
        mask=mask_g[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32) * scaling

    p_meta_off = b * stride_km_b + kv_h * stride_km_h + offs_p[:, None] * stride_km_p + offs_d[None, :] * stride_km_d
    km = tl.load(k_min_ptr + p_meta_off, mask=mask_p[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
    ks = tl.load(k_scale_ptr + p_meta_off, mask=mask_p[:, None] & mask_d[None, :], other=0.0).to(tl.float32)

    kmid_fp16 = (km + 7.5 * ks).to(tl.float16)
    mu = tl.dot(q_tile.to(tl.float16), tl.trans(kmid_fp16))

    if USE_ELLIPSOID:
        # 行极大归一化使平方输入严格落入 [0, 1]，杜绝离群通道平方进 FP16 Tensor Core 上下溢
        q_max = tl.maximum(tl.max(tl.abs(q_tile), axis=1), 1e-6)
        q_n = q_tile / q_max[:, None]
        q_n2_fp16 = (q_n * q_n).to(tl.float16)

        r_max = tl.maximum(tl.max(tl.abs(ks), axis=1), 1e-6)
        ks_n = ks / r_max[:, None]
        ks_n2_fp16 = (ks_n * ks_n).to(tl.float16)

        var_n = tl.dot(q_n2_fp16, tl.trans(ks_n2_fp16))
        u = mu + beta * (7.5 * q_max[:, None] * r_max[None, :]) * tl.sqrt(tl.maximum(var_n, 0.0))
    else:
        u = mu

    tl.store(
        head_scores_ptr + b * stride_hs_b + (kv_h * G + offs_g[:, None]) * stride_hs_h + offs_p[None, :] * stride_hs_p,
        u,
        mask=mask_g[:, None] & mask_p[None, :],
    )

@triton.jit
def _dualstream_agg_and_tail_kernel(
    q_ptr,
    k_tail_ptr,
    v_tail_ptr,
    head_scores_ptr,
    tail_m_ptr,
    tail_l_ptr,
    tail_o_ptr,
    grp_scores_ptr,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kt_b,
    stride_kt_h,
    stride_kt_s,
    stride_kt_d,
    stride_hs_b,
    stride_hs_h,
    stride_hs_p,
    stride_tm_b,
    stride_tm_h,
    stride_to_b,
    stride_to_h,
    stride_to_d,
    stride_gs_b,
    stride_gs_h,
    stride_gs_p,
    scaling,
    num_pages,
    tail_len,
    H_kv: tl.constexpr,
    G: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    COMPUTE_TAIL: tl.constexpr,
    PIN_PAGE0: tl.constexpr,
):
    """
    融合尾部全精计算与 GQA 组相对极值聚合单核（Grid = (B * H_kv,)）：
      1. 若 HAS_TAIL and COMPUTE_TAIL：使用 Tensor Core 计算尾部全精统计 (tail_m, tail_l, tail_o)；
      2. 对 head_scores (B, H_q, P) 减去逐头最大值并沿 GQA 组取 max，可选固定 Page 0 进 Hot 队列。
    """
    b_kv = tl.program_id(0)
    b = b_kv // H_kv
    kv_h = b_kv % H_kv

    offs_g = tl.arange(0, BLOCK_G)
    mask_g = offs_g < G
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_DIM

    if HAS_TAIL and COMPUTE_TAIL:
        offs_t = tl.arange(0, BLOCK_T)
        mask_t = offs_t < tail_len
        q_tile = tl.load(
            q_ptr + b * stride_qb + (kv_h * G + offs_g[:, None]) * stride_qh + offs_d[None, :] * stride_qd,
            mask=mask_g[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32) * scaling
        kt_tile = tl.load(
            k_tail_ptr + b * stride_kt_b + kv_h * stride_kt_h + offs_t[:, None] * stride_kt_s + offs_d[None, :] * stride_kt_d,
            mask=mask_t[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        s_t = tl.dot(q_tile.to(tl.float16), tl.trans(kt_tile.to(tl.float16)))
        s_t = tl.where(mask_t[None, :], s_t, -1e20)

        m_t = tl.max(s_t, axis=1)
        exp_t = tl.where(mask_t[None, :], tl.exp(s_t - m_t[:, None]), 0.0)
        l_t = tl.sum(exp_t, axis=1)
        w_t = exp_t / tl.maximum(l_t[:, None], 1e-30)
        vt_tile = tl.load(
            v_tail_ptr + b * stride_kt_b + kv_h * stride_kt_h + offs_t[:, None] * stride_kt_s + offs_d[None, :] * stride_kt_d,
            mask=mask_t[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        o_t = tl.dot(w_t.to(tl.float16), vt_tile.to(tl.float16))

        tl.store(tail_m_ptr + b * stride_tm_b + (kv_h * G + offs_g) * stride_tm_h, m_t, mask=mask_g)
        tl.store(tail_l_ptr + b * stride_tm_b + (kv_h * G + offs_g) * stride_tm_h, l_t, mask=mask_g)
        tl.store(
            tail_o_ptr + b * stride_to_b + (kv_h * G + offs_g[:, None]) * stride_to_h + offs_d[None, :] * stride_to_d,
            o_t,
            mask=mask_g[:, None] & mask_d[None, :],
        )

    hs_base = head_scores_ptr + b * stride_hs_b + (kv_h * G + offs_g[:, None]) * stride_hs_h
    gs_base = grp_scores_ptr + b * stride_gs_b + kv_h * stride_gs_h

    # Pass 1：逐头求全页最大得分 h_max
    h_max = tl.full((BLOCK_G,), -1e20, tl.float32)
    offs_p = tl.arange(0, BLOCK_P)
    for start_p in range(0, num_pages, BLOCK_P):
        p_idx = start_p + offs_p
        mask_p = p_idx < num_pages
        hs = tl.load(hs_base + p_idx[None, :] * stride_hs_p, mask=mask_g[:, None] & mask_p[None, :], other=-1e20)
        h_max = tl.maximum(h_max, tl.max(hs, axis=1))

    # Pass 2：减去每头最大值后按 GQA 组取 max，保证组内各头同量纲竞争且共享页索引
    for start_p in range(0, num_pages, BLOCK_P):
        p_idx = start_p + offs_p
        mask_p = p_idx < num_pages
        hs = tl.load(hs_base + p_idx[None, :] * stride_hs_p, mask=mask_g[:, None] & mask_p[None, :], other=-1e20)
        u_rel = tl.where(mask_g[:, None] & mask_p[None, :], hs - h_max[:, None], -1e20)
        grp_p = tl.max(u_rel, axis=0) + 1e-5 * tl.sum(tl.exp(u_rel), axis=0)
        if PIN_PAGE0:
            grp_p = tl.where(p_idx == 0, 1e9, grp_p)
        tl.store(gs_base + p_idx * stride_gs_p, grp_p, mask=mask_p)

@triton.jit
def _indexed_int4_splitkv_kernel(
    q_ptr,
    page_idx_ptr,
    k_base_ptr,
    k_res_ptr,
    k_min_ptr,
    k_scale_ptr,
    v_base_ptr,
    v_res_ptr,
    v_min_ptr,
    v_scale_ptr,
    part_m_ptr,
    part_l_ptr,
    part_o_ptr,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_pi_b,
    stride_pi_h,
    stride_pi_k,
    stride_kb_b,
    stride_kb_h,
    stride_kb_p,
    stride_kb_s,
    stride_kb_d4,
    stride_km_b,
    stride_km_h,
    stride_km_p,
    stride_km_d,
    stride_vm_b,
    stride_vm_h,
    stride_vm_p,
    stride_vm_s,
    stride_pm_b,
    stride_pm_h,
    stride_pm_k,
    stride_po_b,
    stride_po_h,
    stride_po_k,
    stride_po_d,
    scaling,
    num_sel_pages,
    num_splits,
    split_offset,
    H_kv: tl.constexpr,
    G: tl.constexpr,
    D4: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_D4: tl.constexpr,
):
    """Zero-Branch Hot 流核：无循环内分支，仅按 page_idx 紧凑读取并精确计算 4-bit 热点页。"""
    b_kv = tl.program_id(0)
    split_id = tl.program_id(1)
    b = b_kv // H_kv
    kv_h = b_kv % H_kv

    pages_per_split = tl.cdiv(num_sel_pages, num_splits)
    i_start = split_id * pages_per_split
    i_end = tl.minimum(num_sel_pages, i_start + pages_per_split)
    out_slot = split_offset + split_id

    offs_g = tl.arange(0, BLOCK_G)
    mask_g = offs_g < G
    offs_d4 = tl.arange(0, BLOCK_D4)
    mask_d4 = offs_d4 < D4
    offs_s = tl.arange(0, PAGE_SIZE)

    pm_out = part_m_ptr + b * stride_pm_b + (kv_h * G + offs_g) * stride_pm_h + out_slot * stride_pm_k
    pl_out = part_l_ptr + b * stride_pm_b + (kv_h * G + offs_g) * stride_pm_h + out_slot * stride_pm_k
    po_out = part_o_ptr + b * stride_po_b + (kv_h * G + offs_g[:, None]) * stride_po_h + out_slot * stride_po_k

    if i_start >= i_end:
        tl.store(pm_out, tl.full((BLOCK_G,), -1e20, tl.float32), mask=mask_g)
        tl.store(pl_out, tl.zeros((BLOCK_G,), tl.float32), mask=mask_g)
        z_o = tl.zeros((BLOCK_G, BLOCK_D4), tl.float32)
        tl.store(po_out + (0 * D4 + offs_d4[None, :]) * stride_po_d, z_o, mask=mask_g[:, None] & mask_d4[None, :])
        tl.store(po_out + (1 * D4 + offs_d4[None, :]) * stride_po_d, z_o, mask=mask_g[:, None] & mask_d4[None, :])
        tl.store(po_out + (2 * D4 + offs_d4[None, :]) * stride_po_d, z_o, mask=mask_g[:, None] & mask_d4[None, :])
        tl.store(po_out + (3 * D4 + offs_d4[None, :]) * stride_po_d, z_o, mask=mask_g[:, None] & mask_d4[None, :])
        return

    q_row_ptr = q_ptr + b * stride_qb + (kv_h * G + offs_g[:, None]) * stride_qh
    q0 = tl.load(q_row_ptr + (0 * D4 + offs_d4[None, :]) * stride_qd, mask=mask_g[:, None] & mask_d4[None, :], other=0.0).to(tl.float32) * scaling
    q1 = tl.load(q_row_ptr + (1 * D4 + offs_d4[None, :]) * stride_qd, mask=mask_g[:, None] & mask_d4[None, :], other=0.0).to(tl.float32) * scaling
    q2 = tl.load(q_row_ptr + (2 * D4 + offs_d4[None, :]) * stride_qd, mask=mask_g[:, None] & mask_d4[None, :], other=0.0).to(tl.float32) * scaling
    q3 = tl.load(q_row_ptr + (3 * D4 + offs_d4[None, :]) * stride_qd, mask=mask_g[:, None] & mask_d4[None, :], other=0.0).to(tl.float32) * scaling

    m_i = tl.full((BLOCK_G,), -1e20, tl.float32)
    l_i = tl.zeros((BLOCK_G,), tl.float32)
    acc0 = tl.zeros((BLOCK_G, BLOCK_D4), tl.float32)
    acc1 = tl.zeros((BLOCK_G, BLOCK_D4), tl.float32)
    acc2 = tl.zeros((BLOCK_G, BLOCK_D4), tl.float32)
    acc3 = tl.zeros((BLOCK_G, BLOCK_D4), tl.float32)

    pi_base = page_idx_ptr + b * stride_pi_b + kv_h * stride_pi_h
    kbase_base = k_base_ptr + b * stride_kb_b + kv_h * stride_kb_h
    kres_base = k_res_ptr + b * stride_kb_b + kv_h * stride_kb_h
    kmin_base = k_min_ptr + b * stride_km_b + kv_h * stride_km_h
    kscale_base = k_scale_ptr + b * stride_km_b + kv_h * stride_km_h
    vbase_base = v_base_ptr + b * stride_kb_b + kv_h * stride_kb_h
    vres_base = v_res_ptr + b * stride_kb_b + kv_h * stride_kb_h
    vmin_base = v_min_ptr + b * stride_vm_b + kv_h * stride_vm_h
    vscale_base = v_scale_ptr + b * stride_vm_b + kv_h * stride_vm_h

    for i in range(i_start, i_end):
        # 强制 int64 页索引乘法，防止大上下文长度 (>32K) 下指针字节偏移溢出 int32
        p = tl.load(pi_base + i * stride_pi_k).to(tl.int64)
        km_off = p * stride_km_p
        km0 = tl.load(kmin_base + km_off + (0 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        km1 = tl.load(kmin_base + km_off + (1 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        km2 = tl.load(kmin_base + km_off + (2 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        km3 = tl.load(kmin_base + km_off + (3 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)

        ks0 = tl.load(kscale_base + km_off + (0 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        ks1 = tl.load(kscale_base + km_off + (1 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        ks2 = tl.load(kscale_base + km_off + (2 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        ks3 = tl.load(kscale_base + km_off + (3 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)

        bias_k = (
            tl.sum(q0 * km0[None, :], axis=1)
            + tl.sum(q1 * km1[None, :], axis=1)
            + tl.sum(q2 * km2[None, :], axis=1)
            + tl.sum(q3 * km3[None, :], axis=1)
        )

        p_byte_off = p * stride_kb_p + offs_s[:, None] * stride_kb_s + offs_d4[None, :] * stride_kb_d4
        kb = tl.load(kbase_base + p_byte_off, mask=mask_d4[None, :], other=0)
        kr = tl.load(kres_base + p_byte_off, mask=mask_d4[None, :], other=0)

        s_p = tl.broadcast_to(bias_k[:, None], (BLOCK_G, PAGE_SIZE))
        s_p = tl.dot((q0 * ks0[None, :]).to(tl.float16), tl.trans(4.0 * (kb & 3).to(tl.float16) + (kr & 3).to(tl.float16)), acc=s_p)
        s_p = tl.dot((q1 * ks1[None, :]).to(tl.float16), tl.trans(4.0 * ((kb >> 2) & 3).to(tl.float16) + ((kr >> 2) & 3).to(tl.float16)), acc=s_p)
        s_p = tl.dot((q2 * ks2[None, :]).to(tl.float16), tl.trans(4.0 * ((kb >> 4) & 3).to(tl.float16) + ((kr >> 4) & 3).to(tl.float16)), acc=s_p)
        s_p = tl.dot((q3 * ks3[None, :]).to(tl.float16), tl.trans(4.0 * ((kb >> 6) & 3).to(tl.float16) + ((kr >> 6) & 3).to(tl.float16)), acc=s_p)

        m_ij = tl.max(s_p, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(l_i == 0.0, 0.0, tl.exp(m_i - m_new))
        p_val = tl.exp(s_p - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p_val, axis=1)
        m_i = m_new

        acc0 = acc0 * alpha[:, None]
        acc1 = acc1 * alpha[:, None]
        acc2 = acc2 * alpha[:, None]
        acc3 = acc3 * alpha[:, None]

        vm = tl.load(vmin_base + p * stride_vm_p + offs_s * stride_vm_s).to(tl.float32)
        vs = tl.load(vscale_base + p * stride_vm_p + offs_s * stride_vm_s).to(tl.float32)
        vb = tl.load(vbase_base + p_byte_off, mask=mask_d4[None, :], other=0)
        vr = tl.load(vres_base + p_byte_off, mask=mask_d4[None, :], other=0)

        scalar_bias = tl.sum(p_val * vm[None, :], axis=1)[:, None]
        p_sc = p_val * vs[None, :]
        row_scale = tl.maximum(tl.max(tl.abs(p_sc), axis=1), 1e-12)
        p_sc_n = (p_sc / row_scale[:, None]).to(tl.float16)

        acc0 += scalar_bias + row_scale[:, None] * tl.dot(p_sc_n, 4.0 * (vb & 3).to(tl.float16) + (vr & 3).to(tl.float16))
        acc1 += scalar_bias + row_scale[:, None] * tl.dot(p_sc_n, 4.0 * ((vb >> 2) & 3).to(tl.float16) + ((vr >> 2) & 3).to(tl.float16))
        acc2 += scalar_bias + row_scale[:, None] * tl.dot(p_sc_n, 4.0 * ((vb >> 4) & 3).to(tl.float16) + ((vr >> 4) & 3).to(tl.float16))
        acc3 += scalar_bias + row_scale[:, None] * tl.dot(p_sc_n, 4.0 * ((vb >> 6) & 3).to(tl.float16) + ((vr >> 6) & 3).to(tl.float16))

    inv_l = 1.0 / tl.maximum(l_i, 1e-30)
    tl.store(pm_out, m_i, mask=mask_g)
    tl.store(pl_out, l_i, mask=mask_g)
    tl.store(po_out + (0 * D4 + offs_d4[None, :]) * stride_po_d, acc0 * inv_l[:, None], mask=mask_g[:, None] & mask_d4[None, :])
    tl.store(po_out + (1 * D4 + offs_d4[None, :]) * stride_po_d, acc1 * inv_l[:, None], mask=mask_g[:, None] & mask_d4[None, :])
    tl.store(po_out + (2 * D4 + offs_d4[None, :]) * stride_po_d, acc2 * inv_l[:, None], mask=mask_g[:, None] & mask_d4[None, :])
    tl.store(po_out + (3 * D4 + offs_d4[None, :]) * stride_po_d, acc3 * inv_l[:, None], mask=mask_g[:, None] & mask_d4[None, :])

@triton.jit
def _indexed_base2_splitkv_kernel(
    q_ptr,
    page_idx_ptr,
    k_base_ptr,
    k_min_ptr,
    k_scale_ptr,
    v_base_ptr,
    v_min_ptr,
    v_scale_ptr,
    part_m_ptr,
    part_l_ptr,
    part_o_ptr,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_pi_b,
    stride_pi_h,
    stride_pi_k,
    stride_kb_b,
    stride_kb_h,
    stride_kb_p,
    stride_kb_s,
    stride_kb_d4,
    stride_km_b,
    stride_km_h,
    stride_km_p,
    stride_km_d,
    stride_vm_b,
    stride_vm_h,
    stride_vm_p,
    stride_vm_s,
    stride_pm_b,
    stride_pm_h,
    stride_pm_k,
    stride_po_b,
    stride_po_h,
    stride_po_k,
    stride_po_d,
    scaling,
    num_sel_pages,
    num_splits,
    split_offset,
    H_kv: tl.constexpr,
    G: tl.constexpr,
    D4: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_D4: tl.constexpr,
):
    """Zero-Branch Warm 流核：仅读 2-bit Base 位面与尺度的超轻仿射预折叠解码核，彻底释放 cp.async 异步流水线。"""
    b_kv = tl.program_id(0)
    split_id = tl.program_id(1)
    b = b_kv // H_kv
    kv_h = b_kv % H_kv

    pages_per_split = tl.cdiv(num_sel_pages, num_splits)
    i_start = split_id * pages_per_split
    i_end = tl.minimum(num_sel_pages, i_start + pages_per_split)
    out_slot = split_offset + split_id

    offs_g = tl.arange(0, BLOCK_G)
    mask_g = offs_g < G
    offs_d4 = tl.arange(0, BLOCK_D4)
    mask_d4 = offs_d4 < D4
    offs_s = tl.arange(0, PAGE_SIZE)

    pm_out = part_m_ptr + b * stride_pm_b + (kv_h * G + offs_g) * stride_pm_h + out_slot * stride_pm_k
    pl_out = part_l_ptr + b * stride_pm_b + (kv_h * G + offs_g) * stride_pm_h + out_slot * stride_pm_k
    po_out = part_o_ptr + b * stride_po_b + (kv_h * G + offs_g[:, None]) * stride_po_h + out_slot * stride_po_k

    if i_start >= i_end:
        tl.store(pm_out, tl.full((BLOCK_G,), -1e20, tl.float32), mask=mask_g)
        tl.store(pl_out, tl.zeros((BLOCK_G,), tl.float32), mask=mask_g)
        z_o = tl.zeros((BLOCK_G, BLOCK_D4), tl.float32)
        tl.store(po_out + (0 * D4 + offs_d4[None, :]) * stride_po_d, z_o, mask=mask_g[:, None] & mask_d4[None, :])
        tl.store(po_out + (1 * D4 + offs_d4[None, :]) * stride_po_d, z_o, mask=mask_g[:, None] & mask_d4[None, :])
        tl.store(po_out + (2 * D4 + offs_d4[None, :]) * stride_po_d, z_o, mask=mask_g[:, None] & mask_d4[None, :])
        tl.store(po_out + (3 * D4 + offs_d4[None, :]) * stride_po_d, z_o, mask=mask_g[:, None] & mask_d4[None, :])
        return

    q_row_ptr = q_ptr + b * stride_qb + (kv_h * G + offs_g[:, None]) * stride_qh
    q0 = tl.load(q_row_ptr + (0 * D4 + offs_d4[None, :]) * stride_qd, mask=mask_g[:, None] & mask_d4[None, :], other=0.0).to(tl.float32) * scaling
    q1 = tl.load(q_row_ptr + (1 * D4 + offs_d4[None, :]) * stride_qd, mask=mask_g[:, None] & mask_d4[None, :], other=0.0).to(tl.float32) * scaling
    q2 = tl.load(q_row_ptr + (2 * D4 + offs_d4[None, :]) * stride_qd, mask=mask_g[:, None] & mask_d4[None, :], other=0.0).to(tl.float32) * scaling
    q3 = tl.load(q_row_ptr + (3 * D4 + offs_d4[None, :]) * stride_qd, mask=mask_g[:, None] & mask_d4[None, :], other=0.0).to(tl.float32) * scaling

    m_i = tl.full((BLOCK_G,), -1e20, tl.float32)
    l_i = tl.zeros((BLOCK_G,), tl.float32)
    acc0 = tl.zeros((BLOCK_G, BLOCK_D4), tl.float32)
    acc1 = tl.zeros((BLOCK_G, BLOCK_D4), tl.float32)
    acc2 = tl.zeros((BLOCK_G, BLOCK_D4), tl.float32)
    acc3 = tl.zeros((BLOCK_G, BLOCK_D4), tl.float32)

    pi_base = page_idx_ptr + b * stride_pi_b + kv_h * stride_pi_h
    kbase_base = k_base_ptr + b * stride_kb_b + kv_h * stride_kb_h
    kmin_base = k_min_ptr + b * stride_km_b + kv_h * stride_km_h
    kscale_base = k_scale_ptr + b * stride_km_b + kv_h * stride_km_h
    vbase_base = v_base_ptr + b * stride_kb_b + kv_h * stride_kb_h
    vmin_base = v_min_ptr + b * stride_vm_b + kv_h * stride_vm_h
    vscale_base = v_scale_ptr + b * stride_vm_b + kv_h * stride_vm_h

    for i in range(i_start, i_end):
        p = tl.load(pi_base + i * stride_pi_k).to(tl.int64)
        km_off = p * stride_km_p
        km0 = tl.load(kmin_base + km_off + (0 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        km1 = tl.load(kmin_base + km_off + (1 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        km2 = tl.load(kmin_base + km_off + (2 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        km3 = tl.load(kmin_base + km_off + (3 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)

        ks0 = tl.load(kscale_base + km_off + (0 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        ks1 = tl.load(kscale_base + km_off + (1 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        ks2 = tl.load(kscale_base + km_off + (2 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        ks3 = tl.load(kscale_base + km_off + (3 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)

        bias_k = (
            tl.sum(q0 * (km0[None, :] + 1.5 * ks0[None, :]), axis=1)
            + tl.sum(q1 * (km1[None, :] + 1.5 * ks1[None, :]), axis=1)
            + tl.sum(q2 * (km2[None, :] + 1.5 * ks2[None, :]), axis=1)
            + tl.sum(q3 * (km3[None, :] + 1.5 * ks3[None, :]), axis=1)
        )

        p_byte_off = p * stride_kb_p + offs_s[:, None] * stride_kb_s + offs_d4[None, :] * stride_kb_d4
        kb = tl.load(kbase_base + p_byte_off, mask=mask_d4[None, :], other=0)

        s_p = tl.broadcast_to(bias_k[:, None], (BLOCK_G, PAGE_SIZE))
        s_p = tl.dot((q0 * (4.0 * ks0[None, :])).to(tl.float16), tl.trans((kb & 3).to(tl.float16)), acc=s_p)
        s_p = tl.dot((q1 * (4.0 * ks1[None, :])).to(tl.float16), tl.trans(((kb >> 2) & 3).to(tl.float16)), acc=s_p)
        s_p = tl.dot((q2 * (4.0 * ks2[None, :])).to(tl.float16), tl.trans(((kb >> 4) & 3).to(tl.float16)), acc=s_p)
        s_p = tl.dot((q3 * (4.0 * ks3[None, :])).to(tl.float16), tl.trans(((kb >> 6) & 3).to(tl.float16)), acc=s_p)

        m_ij = tl.max(s_p, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(l_i == 0.0, 0.0, tl.exp(m_i - m_new))
        p_val = tl.exp(s_p - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p_val, axis=1)
        m_i = m_new

        acc0 = acc0 * alpha[:, None]
        acc1 = acc1 * alpha[:, None]
        acc2 = acc2 * alpha[:, None]
        acc3 = acc3 * alpha[:, None]

        vm = tl.load(vmin_base + p * stride_vm_p + offs_s * stride_vm_s).to(tl.float32)
        vs = tl.load(vscale_base + p * stride_vm_p + offs_s * stride_vm_s).to(tl.float32)
        vb = tl.load(vbase_base + p_byte_off, mask=mask_d4[None, :], other=0)

        scalar_bias = tl.sum(p_val * (vm[None, :] + 1.5 * vs[None, :]), axis=1)[:, None]
        p_sc = 4.0 * p_val * vs[None, :]
        row_scale = tl.maximum(tl.max(tl.abs(p_sc), axis=1), 1e-12)
        p_sc_n = (p_sc / row_scale[:, None]).to(tl.float16)

        acc0 += scalar_bias + row_scale[:, None] * tl.dot(p_sc_n, (vb & 3).to(tl.float16))
        acc1 += scalar_bias + row_scale[:, None] * tl.dot(p_sc_n, ((vb >> 2) & 3).to(tl.float16))
        acc2 += scalar_bias + row_scale[:, None] * tl.dot(p_sc_n, ((vb >> 4) & 3).to(tl.float16))
        acc3 += scalar_bias + row_scale[:, None] * tl.dot(p_sc_n, ((vb >> 6) & 3).to(tl.float16))

    inv_l = 1.0 / tl.maximum(l_i, 1e-30)
    tl.store(pm_out, m_i, mask=mask_g)
    tl.store(pl_out, l_i, mask=mask_g)
    tl.store(po_out + (0 * D4 + offs_d4[None, :]) * stride_po_d, acc0 * inv_l[:, None], mask=mask_g[:, None] & mask_d4[None, :])
    tl.store(po_out + (1 * D4 + offs_d4[None, :]) * stride_po_d, acc1 * inv_l[:, None], mask=mask_g[:, None] & mask_d4[None, :])
    tl.store(po_out + (2 * D4 + offs_d4[None, :]) * stride_po_d, acc2 * inv_l[:, None], mask=mask_g[:, None] & mask_d4[None, :])
    tl.store(po_out + (3 * D4 + offs_d4[None, :]) * stride_po_d, acc3 * inv_l[:, None], mask=mask_g[:, None] & mask_d4[None, :])

def triton_bitplane_dualstream_decode(
    query: torch.Tensor,
    cache: PackedBitPlaneKVCache | PagedKVBatch,
    scaling: float,
    hot_ratio: float = 0.15,
    warm_ratio: float = 0.35,
    ellipsoid_beta: float = 1.5,
    pin_page0: bool = True,
    return_stats: bool = False,
    score_mode: str = "anisotropic",
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """
    Zero-Branch 各向异性页排序路由 Dual-Stream Bit-Plane 融合解码核（终极高速主方法）。
    自动兼容连续页缓存 (`PackedBitPlaneKVCache`) 与生产级物理页池批次 (`PagedKVBatch`)。

    核心设计：
      1. 零额外索引开销的页排序启发式核仅扫 `(k_min, k_scale)` 元数据选页；
      2. 互斥索引切片驱动两个完全无分支的 Split-KV 核：
         Hot 流读取 4-bit 热点页，Warm 流超轻读取 2-bit Base 长尾页；
      3. 统一通过预分配分片缓存交由单次 Reduce 核合并 Hot + Warm + 全精尾部。
    """
    if isinstance(cache, PagedKVBatch):
        return triton_paged_bitplane_dualstream_decode(
            query=query,
            batch=cache,
            scaling=scaling,
            hot_ratio=hot_ratio,
            warm_ratio=warm_ratio,
            beta=ellipsoid_beta,
            score_mode=score_mode,
            pin_page0=pin_page0,
            return_stats=return_stats,
        )
    if query.shape[2] != 1:
        raise ValueError(f"解码 Triton 核要求 L_q == 1，实际收到 {query.shape[2]}")

    bsz, h_q, _, head_dim = query.shape
    h_kv = cache.num_kv_heads
    grp = h_q // h_kv
    num_pages = cache.num_pages
    page_size = cache.page_size
    tail_len = cache.tail_len
    has_tail = tail_len > 0

    if num_pages == 0:
        if not has_tail:
            raise ValueError("缓存中既无历史页也无尾部全精 KV")
        k_t = cache.k_tail[:, :, None, :, :].expand(bsz, h_kv, grp, -1, head_dim).reshape(bsz, h_q, -1, head_dim)
        v_t = cache.v_tail[:, :, None, :, :].expand(bsz, h_kv, grp, -1, head_dim).reshape(bsz, h_q, -1, head_dim)
        out = F.scaled_dot_product_attention(query.float(), k_t.float(), v_t.float(), scale=scaling).transpose(1, 2).contiguous().to(query.dtype)
        if return_stats:
            return out, {
                "hot_ratio": 0.0,
                "warm_ratio": 0.0,
                "skip_ratio": 0.0,
                "phys_read_bits": 16.0,
                "num_splits_hot": 0,
                "num_splits_warm": 0,
            }
        return out

    n_hot = 0 if hot_ratio <= 0.0 else max(1, min(num_pages, int(math.ceil(num_pages * hot_ratio))))
    n_warm = 0 if warm_ratio <= 0.0 else max(0, min(num_pages - n_hot, int(math.ceil(num_pages * warm_ratio))))
    n_keep = n_hot + n_warm
    if n_keep <= 0:
        raise ValueError("hot_ratio 与 warm_ratio 不能同时为 0")

    # 当 Hot 覆盖全部页时，无需椭球打分直接走满页 INT4 高速核
    if n_hot == num_pages:
        out = triton_int4_paged_decode(query, cache, scaling)
        if return_stats:
            return out, {
                "hot_ratio": 1.0,
                "warm_ratio": 0.0,
                "skip_ratio": 0.0,
                "phys_read_bits": 9.25,
                "num_splits_hot": _choose_num_splits(bsz, h_kv, num_pages),
                "num_splits_warm": 0,
            }
        return out

    d4 = head_dim // 4
    block_g = max(16, triton.next_power_of_2(grp))
    block_d4 = max(16, triton.next_power_of_2(d4))
    block_d = max(16, triton.next_power_of_2(head_dim))
    block_t = max(16, triton.next_power_of_2(max(1, tail_len)))
    device = query.device

    q_c = query.squeeze(2).contiguous()
    head_scores = torch.empty((bsz, h_q, num_pages), dtype=torch.float32, device=device)
    grp_scores = torch.empty((bsz, h_kv, num_pages), dtype=torch.float32, device=device)

    block_p_score = 32
    score_stages = 2 if head_dim >= 256 else 3
    use_ellip = float(ellipsoid_beta) > 0.0
    _ellipsoid_score_kernel[(bsz * h_kv, triton.cdiv(num_pages, block_p_score))](
        q_c,
        cache.k_min,
        cache.k_scale,
        head_scores,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        cache.k_min.stride(0),
        cache.k_min.stride(1),
        cache.k_min.stride(2),
        cache.k_min.stride(3),
        head_scores.stride(0),
        head_scores.stride(1),
        head_scores.stride(2),
        scaling,
        float(ellipsoid_beta),
        num_pages,
        H_kv=h_kv,
        G=grp,
        HEAD_DIM=head_dim,
        BLOCK_G=block_g,
        BLOCK_D=block_d,
        BLOCK_P=block_p_score,
        USE_ELLIPSOID=use_ellip,
        num_warps=4,
        num_stages=score_stages,
    )

    tail_m = torch.empty((bsz, h_q), dtype=torch.float32, device=device)
    tail_l = torch.empty((bsz, h_q), dtype=torch.float32, device=device)
    tail_o = torch.empty((bsz, h_q, head_dim), dtype=torch.float32, device=device)

    use_kernel_tail = (not has_tail) or (tail_len <= 64)
    kt_ref = cache.k_tail if (has_tail and use_kernel_tail) else q_c[:, :h_kv, :1]
    vt_ref = cache.v_tail if (has_tail and use_kernel_tail) else q_c[:, :h_kv, :1]

    _dualstream_agg_and_tail_kernel[(bsz * h_kv,)](
        q_c,
        kt_ref,
        vt_ref,
        head_scores,
        tail_m,
        tail_l,
        tail_o,
        grp_scores,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        kt_ref.stride(0),
        kt_ref.stride(1),
        kt_ref.stride(2) if kt_ref.ndim == 4 else 1,
        kt_ref.stride(3) if kt_ref.ndim == 4 else 1,
        head_scores.stride(0),
        head_scores.stride(1),
        head_scores.stride(2),
        tail_m.stride(0),
        tail_m.stride(1),
        tail_o.stride(0),
        tail_o.stride(1),
        tail_o.stride(2),
        grp_scores.stride(0),
        grp_scores.stride(1),
        grp_scores.stride(2),
        scaling,
        num_pages,
        tail_len,
        H_kv=h_kv,
        G=grp,
        HEAD_DIM=head_dim,
        BLOCK_G=block_g,
        BLOCK_D=block_d,
        BLOCK_T=block_t,
        BLOCK_P=256,
        HAS_TAIL=has_tail,
        COMPUTE_TAIL=use_kernel_tail,
        PIN_PAGE0=bool(pin_page0),
        num_warps=4,
    )

    if has_tail and (not use_kernel_tail):
        q_g = query.squeeze(2).view(bsz, h_kv, grp, head_dim).float()
        scores_t = torch.matmul(q_g, cache.k_tail.float().transpose(-2, -1)) * scaling
        tm_g = scores_t.max(dim=-1).values
        exp_t = torch.exp(scores_t - tm_g.unsqueeze(-1))
        tl_g = exp_t.sum(dim=-1)
        to_g = torch.matmul(exp_t / torch.clamp(tl_g.unsqueeze(-1), min=1e-30), cache.v_tail.float())
        tail_m = tm_g.reshape(bsz, h_q)
        tail_l = tl_g.reshape(bsz, h_q)
        tail_o = to_g.reshape(bsz, h_q, head_dim)

    # 紧凑互斥路由表（零 .contiguous() 额外拷贝，直接传 stride）
    top_idx = torch.topk(grp_scores, k=n_keep, dim=-1, sorted=True).indices.to(torch.int32)
    hot_idx = top_idx[:, :, :n_hot]
    warm_idx = top_idx[:, :, n_hot:n_keep]

    sm_cnt = _get_sm_count(device)
    num_splits_hot = _choose_dual_splits(bsz, h_kv, n_hot, head_dim=head_dim, sm_count=sm_cnt)
    num_splits_warm = _choose_dual_splits(bsz, h_kv, n_warm, head_dim=head_dim, sm_count=sm_cnt)
    total_splits = num_splits_hot + num_splits_warm

    part_m = torch.empty((bsz, h_q, total_splits), dtype=torch.float32, device=device)
    part_l = torch.empty((bsz, h_q, total_splits), dtype=torch.float32, device=device)
    part_o = torch.empty((bsz, h_q, total_splits, head_dim), dtype=torch.float32, device=device)

    if n_hot > 0:
        _indexed_int4_splitkv_kernel[(bsz * h_kv, num_splits_hot)](
            q_c,
            hot_idx,
            cache.k_base_packed,
            cache.k_res_packed,
            cache.k_min,
            cache.k_scale,
            cache.v_base_packed,
            cache.v_res_packed,
            cache.v_min,
            cache.v_scale,
            part_m,
            part_l,
            part_o,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            hot_idx.stride(0),
            hot_idx.stride(1),
            hot_idx.stride(2),
            cache.k_base_packed.stride(0),
            cache.k_base_packed.stride(1),
            cache.k_base_packed.stride(2),
            cache.k_base_packed.stride(3),
            cache.k_base_packed.stride(4),
            cache.k_min.stride(0),
            cache.k_min.stride(1),
            cache.k_min.stride(2),
            cache.k_min.stride(3),
            cache.v_min.stride(0),
            cache.v_min.stride(1),
            cache.v_min.stride(2),
            cache.v_min.stride(3),
            part_m.stride(0),
            part_m.stride(1),
            part_m.stride(2),
            part_o.stride(0),
            part_o.stride(1),
            part_o.stride(2),
            part_o.stride(3),
            scaling,
            n_hot,
            num_splits_hot,
            0,
            H_kv=h_kv,
            G=grp,
            D4=d4,
            PAGE_SIZE=page_size,
            BLOCK_G=block_g,
            BLOCK_D4=block_d4,
            num_warps=4,
        )

    if n_warm > 0:
        _indexed_base2_splitkv_kernel[(bsz * h_kv, num_splits_warm)](
            q_c,
            warm_idx,
            cache.k_base_packed,
            cache.k_min,
            cache.k_scale,
            cache.v_base_packed,
            cache.v_min,
            cache.v_scale,
            part_m,
            part_l,
            part_o,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            warm_idx.stride(0),
            warm_idx.stride(1),
            warm_idx.stride(2),
            cache.k_base_packed.stride(0),
            cache.k_base_packed.stride(1),
            cache.k_base_packed.stride(2),
            cache.k_base_packed.stride(3),
            cache.k_base_packed.stride(4),
            cache.k_min.stride(0),
            cache.k_min.stride(1),
            cache.k_min.stride(2),
            cache.k_min.stride(3),
            cache.v_min.stride(0),
            cache.v_min.stride(1),
            cache.v_min.stride(2),
            cache.v_min.stride(3),
            part_m.stride(0),
            part_m.stride(1),
            part_m.stride(2),
            part_o.stride(0),
            part_o.stride(1),
            part_o.stride(2),
            part_o.stride(3),
            scaling,
            n_warm,
            num_splits_warm,
            num_splits_hot,
            H_kv=h_kv,
            G=grp,
            D4=d4,
            PAGE_SIZE=page_size,
            BLOCK_G=block_g,
            BLOCK_D4=block_d4,
            num_warps=4,
        )

    out_fp32 = torch.empty((bsz, 1, h_q, head_dim), dtype=torch.float32, device=device)
    out_v = out_fp32.squeeze(1)
    _splitk_reduce_kernel[(bsz * h_q,)](
        part_m,
        part_l,
        part_o,
        tail_m,
        tail_l,
        tail_o,
        out_v,
        part_m.stride(0),
        part_m.stride(1),
        part_m.stride(2),
        part_o.stride(0),
        part_o.stride(1),
        part_o.stride(2),
        part_o.stride(3),
        tail_m.stride(0),
        tail_m.stride(1),
        tail_o.stride(0),
        tail_o.stride(1),
        tail_o.stride(2),
        out_v.stride(0),
        out_v.stride(1),
        out_v.stride(2),
        total_splits,
        H_q=h_q,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        HAS_TAIL=has_tail,
    )
    out = out_fp32.to(query.dtype)

    if return_stats:
        hot_r = n_hot / num_pages
        warm_r = n_warm / num_pages
        skip_r = max(0.0, 1.0 - hot_r - warm_r)
        lrb = compute_logical_read_bits_per_kv_elem(
            "bitplane_dualstream", hot_ratio=hot_r, warm_ratio=warm_r, skip_ratio=skip_r,
            head_dim=head_dim, page_size=page_size,
        )
        return out, {
            "hot_ratio": hot_r,
            "warm_ratio": warm_r,
            "skip_ratio": skip_r,
            "phys_read_bits": lrb,
            "logical_read_bits_per_kv_elem": lrb,
            "eff_bits_per_elem": lrb,
            "num_splits_hot": num_splits_hot,
            "num_splits_warm": num_splits_warm,
        }
    return out
