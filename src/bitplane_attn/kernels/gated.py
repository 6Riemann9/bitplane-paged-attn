"""Single-pass anchor-gated bit-plane decode Triton kernels."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ..packed_cache import PackedBitPlaneKVCache
from ..quant_bitplane import compute_logical_read_bits_per_kv_elem

from ._common import _choose_num_splits, _splitk_reduce_kernel


@triton.jit
def _anchor_and_tail_kernel(
    q_ptr,
    k_base_ptr,
    k_min_ptr,
    k_scale_ptr,
    k_tail_ptr,
    v_tail_ptr,
    tail_m_ptr,
    tail_l_ptr,
    tail_o_ptr,
    m_anchor_ptr,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kb_b,
    stride_kb_h,
    stride_kb_s,
    stride_kb_d4,
    stride_km_b,
    stride_km_h,
    stride_km_d,
    stride_kt_b,
    stride_kt_h,
    stride_kt_s,
    stride_kt_d,
    stride_tm_b,
    stride_tm_h,
    stride_to_b,
    stride_to_h,
    stride_to_d,
    scaling,
    tail_len,
    H_kv: tl.constexpr,
    G: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D4: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_D4: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    COMPUTE_TAIL: tl.constexpr,
):
    """
    锚点与尾部融合单核（Grid = B * H_kv）：
      1. 可选计算尾部全精小窗口的 Online Softmax 统计 (tail_m, tail_l, tail_o)；
      2. 读取 Page 0 (Attention Sink) 2-bit K_base 计算 p0_max，与 tail_m 取逐头最大得出 m_anchor。
    """
    b_kv = tl.program_id(0)
    b = b_kv // H_kv
    kv_h = b_kv % H_kv

    offs_g = tl.arange(0, BLOCK_G)
    mask_g = offs_g < G
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_DIM
    offs_d4 = tl.arange(0, BLOCK_D4)
    mask_d4 = offs_d4 < D4
    offs_s = tl.arange(0, PAGE_SIZE)

    m_t = tl.full((BLOCK_G,), -1e20, tl.float32)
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

    # 计算 Page 0 (Attention Sink) 的 2-bit K_base 粗分最大值 p0_max
    q_row_ptr = q_ptr + b * stride_qb + (kv_h * G + offs_g[:, None]) * stride_qh
    q0 = tl.load(q_row_ptr + (0 * D4 + offs_d4[None, :]) * stride_qd, mask=mask_g[:, None] & mask_d4[None, :], other=0.0).to(tl.float32) * scaling
    q1 = tl.load(q_row_ptr + (1 * D4 + offs_d4[None, :]) * stride_qd, mask=mask_g[:, None] & mask_d4[None, :], other=0.0).to(tl.float32) * scaling
    q2 = tl.load(q_row_ptr + (2 * D4 + offs_d4[None, :]) * stride_qd, mask=mask_g[:, None] & mask_d4[None, :], other=0.0).to(tl.float32) * scaling
    q3 = tl.load(q_row_ptr + (3 * D4 + offs_d4[None, :]) * stride_qd, mask=mask_g[:, None] & mask_d4[None, :], other=0.0).to(tl.float32) * scaling

    kmin_p0 = k_min_ptr + b * stride_km_b + kv_h * stride_km_h
    kscale_p0 = k_scale_ptr + b * stride_km_b + kv_h * stride_km_h
    km0 = tl.load(kmin_p0 + (0 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
    km1 = tl.load(kmin_p0 + (1 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
    km2 = tl.load(kmin_p0 + (2 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
    km3 = tl.load(kmin_p0 + (3 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
    ks0 = tl.load(kscale_p0 + (0 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
    ks1 = tl.load(kscale_p0 + (1 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
    ks2 = tl.load(kscale_p0 + (2 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
    ks3 = tl.load(kscale_p0 + (3 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)

    bias_p0 = (
        tl.sum(q0 * (km0[None, :] + 1.5 * ks0[None, :]), axis=1)
        + tl.sum(q1 * (km1[None, :] + 1.5 * ks1[None, :]), axis=1)
        + tl.sum(q2 * (km2[None, :] + 1.5 * ks2[None, :]), axis=1)
        + tl.sum(q3 * (km3[None, :] + 1.5 * ks3[None, :]), axis=1)
    )
    kb0 = tl.load(
        k_base_ptr + b * stride_kb_b + kv_h * stride_kb_h + offs_s[:, None] * stride_kb_s + offs_d4[None, :] * stride_kb_d4,
        mask=mask_d4[None, :],
        other=0,
    )
    acc_p0 = tl.broadcast_to(bias_p0[:, None], (BLOCK_G, PAGE_SIZE))
    acc_p0 = tl.dot((q0 * (4.0 * ks0[None, :])).to(tl.float16), tl.trans((kb0 & 3).to(tl.float16)), acc=acc_p0)
    acc_p0 = tl.dot((q1 * (4.0 * ks1[None, :])).to(tl.float16), tl.trans(((kb0 >> 2) & 3).to(tl.float16)), acc=acc_p0)
    acc_p0 = tl.dot((q2 * (4.0 * ks2[None, :])).to(tl.float16), tl.trans(((kb0 >> 4) & 3).to(tl.float16)), acc=acc_p0)
    acc_p0 = tl.dot((q3 * (4.0 * ks3[None, :])).to(tl.float16), tl.trans(((kb0 >> 6) & 3).to(tl.float16)), acc=acc_p0)

    p0_max = tl.max(acc_p0, axis=1)
    m_anchor = tl.maximum(m_t, p0_max) if (HAS_TAIL and COMPUTE_TAIL) else p0_max
    tl.store(m_anchor_ptr + b * stride_tm_b + (kv_h * G + offs_g) * stride_tm_h, m_anchor, mask=mask_g)

@triton.jit
def _bitplane_singlepass_gated_kernel(
    q_ptr,
    m_anchor_ptr,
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
    tier_out_ptr,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_ma_b,
    stride_ma_h,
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
    stride_to_b,
    stride_to_h,
    stride_to_p,
    scaling,
    tau_hot,
    tau_skip,
    num_pages,
    num_splits,
    H_kv: tl.constexpr,
    G: tl.constexpr,
    D4: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_D4: tl.constexpr,
    RECORD_TIERS: tl.constexpr,
):
    """
    Single-Pass Anchor-Gated Bit-Plane 核心解码核（零中间分数表、零 Top-k、零重读 k_scale）：
      - 仅扫描 2-bit K_base 并与静态全局锚点比对得出组共享三级路径：
        * Skip (<= -tau_skip 且 p != 0): 彻底跳过 k_res、Softmax 与全部 Value 读入；
        * Warm (-tau_skip < delta <= -tau_hot 且 p != 0): 复用 K_base 分数，仅读 2-bit V_base；
        * Hot (> -tau_hot 或 p == 0): 复用寄存器 K_scale + 按需读 K_res/V_res 精修至 4-bit。
    """
    b_kv = tl.program_id(0)
    split_id = tl.program_id(1)
    b = b_kv // H_kv
    kv_h = b_kv % H_kv

    pages_per_split = tl.cdiv(num_pages, num_splits)
    p_start = split_id * pages_per_split
    p_end = tl.minimum(num_pages, p_start + pages_per_split)

    offs_g = tl.arange(0, BLOCK_G)
    mask_g = offs_g < G
    offs_d4 = tl.arange(0, BLOCK_D4)
    mask_d4 = offs_d4 < D4
    offs_s = tl.arange(0, PAGE_SIZE)

    pm_out = part_m_ptr + b * stride_pm_b + (kv_h * G + offs_g) * stride_pm_h + split_id * stride_pm_k
    pl_out = part_l_ptr + b * stride_pm_b + (kv_h * G + offs_g) * stride_pm_h + split_id * stride_pm_k
    po_out = part_o_ptr + b * stride_po_b + (kv_h * G + offs_g[:, None]) * stride_po_h + split_id * stride_po_k

    if p_start >= p_end:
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

    m_anchor = tl.load(m_anchor_ptr + b * stride_ma_b + (kv_h * G + offs_g) * stride_ma_h, mask=mask_g, other=-1e20)

    m_i = tl.full((BLOCK_G,), -1e20, tl.float32)
    l_i = tl.zeros((BLOCK_G,), tl.float32)
    acc0 = tl.zeros((BLOCK_G, BLOCK_D4), tl.float32)
    acc1 = tl.zeros((BLOCK_G, BLOCK_D4), tl.float32)
    acc2 = tl.zeros((BLOCK_G, BLOCK_D4), tl.float32)
    acc3 = tl.zeros((BLOCK_G, BLOCK_D4), tl.float32)

    kbase_base = k_base_ptr + b * stride_kb_b + kv_h * stride_kb_h
    kres_base = k_res_ptr + b * stride_kb_b + kv_h * stride_kb_h
    kmin_base = k_min_ptr + b * stride_km_b + kv_h * stride_km_h
    kscale_base = k_scale_ptr + b * stride_km_b + kv_h * stride_km_h
    vbase_base = v_base_ptr + b * stride_kb_b + kv_h * stride_kb_h
    vres_base = v_res_ptr + b * stride_kb_b + kv_h * stride_kb_h
    vmin_base = v_min_ptr + b * stride_vm_b + kv_h * stride_vm_h
    vscale_base = v_scale_ptr + b * stride_vm_b + kv_h * stride_vm_h
    tier_base = tier_out_ptr + b * stride_to_b + kv_h * stride_to_h

    for p in range(p_start, p_end):
        km_off = p * stride_km_p
        km0 = tl.load(kmin_base + km_off + (0 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        km1 = tl.load(kmin_base + km_off + (1 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        km2 = tl.load(kmin_base + km_off + (2 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        km3 = tl.load(kmin_base + km_off + (3 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)

        ks0 = tl.load(kscale_base + km_off + (0 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        ks1 = tl.load(kscale_base + km_off + (1 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        ks2 = tl.load(kscale_base + km_off + (2 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)
        ks3 = tl.load(kscale_base + km_off + (3 * D4 + offs_d4) * stride_km_d, mask=mask_d4, other=0.0).to(tl.float32)

        bias_p = (
            tl.sum(q0 * (km0[None, :] + 1.5 * ks0[None, :]), axis=1)
            + tl.sum(q1 * (km1[None, :] + 1.5 * ks1[None, :]), axis=1)
            + tl.sum(q2 * (km2[None, :] + 1.5 * ks2[None, :]), axis=1)
            + tl.sum(q3 * (km3[None, :] + 1.5 * ks3[None, :]), axis=1)
        )
        p_byte_off = p * stride_kb_p + offs_s[:, None] * stride_kb_s + offs_d4[None, :] * stride_kb_d4
        kb = tl.load(kbase_base + p_byte_off, mask=mask_d4[None, :], other=0)

        s_p = tl.broadcast_to(bias_p[:, None], (BLOCK_G, PAGE_SIZE))
        s_p = tl.dot((q0 * (4.0 * ks0[None, :])).to(tl.float16), tl.trans((kb & 3).to(tl.float16)), acc=s_p)
        s_p = tl.dot((q1 * (4.0 * ks1[None, :])).to(tl.float16), tl.trans(((kb >> 2) & 3).to(tl.float16)), acc=s_p)
        s_p = tl.dot((q2 * (4.0 * ks2[None, :])).to(tl.float16), tl.trans(((kb >> 4) & 3).to(tl.float16)), acc=s_p)
        s_p = tl.dot((q3 * (4.0 * ks3[None, :])).to(tl.float16), tl.trans(((kb >> 6) & 3).to(tl.float16)), acc=s_p)

        m_base_p = tl.max(s_p, axis=1)
        delta_page = tl.max(tl.where(mask_g, m_base_p - m_anchor, -1e20))

        need_page = (p == 0) or (delta_page > -tau_skip)
        is_hot = (p == 0) or (delta_page > -tau_hot)

        if RECORD_TIERS:
            t_code = 2 if is_hot else (1 if need_page else 0)
            tl.store(tier_base + p * stride_to_p, t_code)

        if need_page:
            if is_hot:
                # 热点页：直接复用寄存器 ks0..ks3 增量读取 K_res 修正至 4-bit
                qks0 = q0 * ks0[None, :]
                qks1 = q1 * ks1[None, :]
                qks2 = q2 * ks2[None, :]
                qks3 = q3 * ks3[None, :]
                res_bias = -1.5 * (
                    tl.sum(qks0, axis=1)
                    + tl.sum(qks1, axis=1)
                    + tl.sum(qks2, axis=1)
                    + tl.sum(qks3, axis=1)
                )
                kr = tl.load(kres_base + p_byte_off, mask=mask_d4[None, :], other=0)
                s_p += res_bias[:, None]
                s_p = tl.dot(qks0.to(tl.float16), tl.trans((kr & 3).to(tl.float16)), acc=s_p)
                s_p = tl.dot(qks1.to(tl.float16), tl.trans(((kr >> 2) & 3).to(tl.float16)), acc=s_p)
                s_p = tl.dot(qks2.to(tl.float16), tl.trans(((kr >> 4) & 3).to(tl.float16)), acc=s_p)
                s_p = tl.dot(qks3.to(tl.float16), tl.trans(((kr >> 6) & 3).to(tl.float16)), acc=s_p)

            m_ij_eff = tl.max(s_p, axis=1)
            m_new = tl.maximum(m_i, m_ij_eff)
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

            if is_hot:
                vr = tl.load(vres_base + p_byte_off, mask=mask_d4[None, :], other=0)
                scalar_bias = tl.sum(p_val * vm[None, :], axis=1)[:, None]
                p_sc = p_val * vs[None, :]
                row_scale = tl.maximum(tl.max(tl.abs(p_sc), axis=1), 1e-12)
                p_sc_n = (p_sc / row_scale[:, None]).to(tl.float16)

                acc0 += scalar_bias + row_scale[:, None] * tl.dot(p_sc_n, 4.0 * (vb & 3).to(tl.float16) + (vr & 3).to(tl.float16))
                acc1 += scalar_bias + row_scale[:, None] * tl.dot(p_sc_n, 4.0 * ((vb >> 2) & 3).to(tl.float16) + ((vr >> 2) & 3).to(tl.float16))
                acc2 += scalar_bias + row_scale[:, None] * tl.dot(p_sc_n, 4.0 * ((vb >> 4) & 3).to(tl.float16) + ((vr >> 4) & 3).to(tl.float16))
                acc3 += scalar_bias + row_scale[:, None] * tl.dot(p_sc_n, 4.0 * ((vb >> 6) & 3).to(tl.float16) + ((vr >> 6) & 3).to(tl.float16))
            else:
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

def triton_bitplane_gated_decode(
    query: torch.Tensor,
    cache: PackedBitPlaneKVCache,
    scaling: float,
    tau_hot: float = 2.0,
    tau_skip: float = 4.5,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """
    Single-Pass Anchor-Gated Bit-Plane 融合解码核（零中间表读写、零 Top-k、三 Launch 全闭环）。

    Args:
        query: (B, H_q, 1, d)
        cache: PackedBitPlaneKVCache
        scaling: 1 / sqrt(d)
        tau_hot: Hot (4-bit) 门控阈值（默认 2.0）
        tau_skip: Skip (免读 Value) 门控阈值（默认 4.5）
        return_stats: 为 True 时记录并返回实际触发的 hot/warm/skip 比例与物理读取比特
    """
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
            return out, {"hot_ratio": 0.0, "warm_ratio": 0.0, "skip_ratio": 0.0, "phys_read_bits": 16.0}
        return out

    d4 = head_dim // 4
    block_g = max(16, triton.next_power_of_2(grp))
    block_d4 = max(16, triton.next_power_of_2(d4))
    block_d = max(16, triton.next_power_of_2(head_dim))
    block_t = max(16, triton.next_power_of_2(max(1, tail_len)))
    num_splits = _choose_num_splits(bsz, h_kv, num_pages)
    device = query.device

    q_c = query.squeeze(2).contiguous()
    tail_m = torch.empty((bsz, h_q), dtype=torch.float32, device=device)
    tail_l = torch.empty((bsz, h_q), dtype=torch.float32, device=device)
    tail_o = torch.empty((bsz, h_q, head_dim), dtype=torch.float32, device=device)
    m_anchor = torch.empty((bsz, h_q), dtype=torch.float32, device=device)

    use_kernel_tail = (not has_tail) or (tail_len <= 64)
    kt_ref = cache.k_tail if (has_tail and use_kernel_tail) else q_c[:, :h_kv, :1]
    vt_ref = cache.v_tail if (has_tail and use_kernel_tail) else q_c[:, :h_kv, :1]

    _anchor_and_tail_kernel[(bsz * h_kv,)](
        q_c,
        cache.k_base_packed,
        cache.k_min,
        cache.k_scale,
        kt_ref,
        vt_ref,
        tail_m,
        tail_l,
        tail_o,
        m_anchor,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        cache.k_base_packed.stride(0),
        cache.k_base_packed.stride(1),
        cache.k_base_packed.stride(3),
        cache.k_base_packed.stride(4),
        cache.k_min.stride(0),
        cache.k_min.stride(1),
        cache.k_min.stride(3),
        kt_ref.stride(0),
        kt_ref.stride(1),
        kt_ref.stride(2) if kt_ref.ndim == 4 else 1,
        kt_ref.stride(3) if kt_ref.ndim == 4 else 1,
        tail_m.stride(0),
        tail_m.stride(1),
        tail_o.stride(0),
        tail_o.stride(1),
        tail_o.stride(2),
        scaling,
        tail_len,
        H_kv=h_kv,
        G=grp,
        HEAD_DIM=head_dim,
        D4=d4,
        PAGE_SIZE=page_size,
        BLOCK_G=block_g,
        BLOCK_D=block_d,
        BLOCK_D4=block_d4,
        BLOCK_T=block_t,
        HAS_TAIL=has_tail,
        COMPUTE_TAIL=use_kernel_tail,
        num_warps=4,
        num_stages=1,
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
        m_anchor = torch.maximum(m_anchor, tail_m)

    part_m = torch.empty((bsz, h_q, num_splits), dtype=torch.float32, device=device)
    part_l = torch.empty((bsz, h_q, num_splits), dtype=torch.float32, device=device)
    part_o = torch.empty((bsz, h_q, num_splits, head_dim), dtype=torch.float32, device=device)

    if return_stats:
        tier_out = torch.empty((bsz, h_kv, num_pages), dtype=torch.uint8, device=device)
    else:
        tier_out = torch.empty((1, 1, 1), dtype=torch.uint8, device=device)

    _bitplane_singlepass_gated_kernel[(bsz * h_kv, num_splits)](
        q_c,
        m_anchor,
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
        tier_out,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        m_anchor.stride(0),
        m_anchor.stride(1),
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
        tier_out.stride(0),
        tier_out.stride(1),
        tier_out.stride(2),
        scaling,
        float(tau_hot),
        float(tau_skip),
        num_pages,
        num_splits,
        H_kv=h_kv,
        G=grp,
        D4=d4,
        PAGE_SIZE=page_size,
        BLOCK_G=block_g,
        BLOCK_D4=block_d4,
        RECORD_TIERS=return_stats,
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
        num_splits,
        H_q=h_q,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        HAS_TAIL=has_tail,
    )
    out = out_fp32.to(query.dtype)

    if return_stats:
        hot_r = float((tier_out == 2).float().mean().item())
        warm_r = float((tier_out == 1).float().mean().item())
        skip_r = float((tier_out == 0).float().mean().item())
        lrb = compute_logical_read_bits_per_kv_elem(
            "bitplane_gated", hot_ratio=hot_r, warm_ratio=warm_r, skip_ratio=skip_r,
            head_dim=head_dim, page_size=page_size,
        )
        return out, {
            "hot_ratio": hot_r,
            "warm_ratio": warm_r,
            "skip_ratio": skip_r,
            "phys_read_bits": lrb,
            "logical_read_bits_per_kv_elem": lrb,
            "eff_bits_per_elem": lrb,
            "num_splits": num_splits,
        }
    return out
