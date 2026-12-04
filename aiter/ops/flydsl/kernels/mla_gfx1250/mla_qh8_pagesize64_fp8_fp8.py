# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MLA decode stage 1 for gfx1250: 8 query heads, FP8 Q and KV, page size 64, qlen 1.

Same contract as the ASM ``mla_a8w8_qh8_1tg_8mx1_32nx4_np_3p`` kernel, so the output feeds the
same stage-2 reducer:

* Q: ``[total_s, 8, 576]`` FP8 with a 768-byte head stride (``[nope 512 | rope 64 | pad]``).
* KV: page-segmented FP8 pages of 36864 bytes, ``[64 x 512 nope | 64 x 64 rope]``.
* A sequence is cut into 128-token chunks (two pages); chunk ``c`` belongs to split ``c % S``.
* ``num_splits == 1``: BF16 output written straight to ``o`` plus LSE; ``num_splits > 1``: FP32
  partials ``[total_s, S, 8, 512]`` and natural-log LSE ``[total_s, S, 8, 1]``, and
  ``valid_split_count[b] = min(ceil(seq_len / 128), S)``.

One workgroup of four wave32s per (sequence, split). QK: each wave owns 16 tokens of each page
(32 per chunk). PV: each wave owns 128 output columns over the whole chunk; maxima and FP8
probabilities are exchanged through LDS.

Pipeline (splits with >= 5 chunks): three LDS slots, chunk t in slot t % 3. K and V of chunk t
are both read in step t - 1, so a slot is free after that step's P-exchange barrier and chunk
t + 4 is issued there: two chunks stay in flight beyond the one being read. The loop body is
unrolled 6x (LCM of 3 slots and 2 V register banks) so every slot index is static: slot
offsets fold into the ds immediates and the address VGPRs stay loop invariant. Shorter splits
use a one-chunk-at-a-time fallback.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl, tdm_ops
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from ..gemm_common_gfx1250 import make_lds_copy_ops
from ..tensor_shim import buf_copy_store, buf_load_scalar, ptr_buf_tensor, ptr_rsrc
from .mla_common import (
    _concat_ds_tr8_b64,
    _concat_wmma_operand_k64,
    _rmem_i32,
    _xor16_f32,
    make_fp8_wmma_atom,
    make_global_load_b128,
)

NUM_HEADS = 8
BLOCK_THREADS = 128
CHUNK_TOKENS = 128
PAGE_BYTES = 64 * 576
Q_HEAD_DWORDS = 192  # 768-byte Q head stride
LDS_BYTES = 262144
WAVE_BYTES = 65536  # each wave's copy region; V is read across all four
SLOT = 19200  # one chunk in a wave's region: 2 pages x (16 rows x 528 B) + RoPE
PAGE_ROWS_BYTES = 8448  # 16 rows x 528 B (512 B nope + 16 B pad)
ROPE = 16896
MAX_OFF = 57600
P_OFF = 58624
DUMP_OFF = 61440  # unused 4 KiB per wave region (P exchange ends at 60672 in wave 0)
MIN_PIPELINE_CHUNKS = 5  # prologue issues chunks 0..4
LSE_EMPTY = -1e20
_DEFAULT_STREAM = fx.Stream(None)


@flyc.jit
def launch_mla_qh8_pagesize64_fp8_fp8(
    Out: fx.Pointer,
    Lse: fx.Pointer,
    Q: fx.Pointer,
    KV: fx.Pointer,
    KvIndptr: fx.Pointer,
    KvPageIndices: fx.Pointer,
    KvLastPageLens: fx.Pointer,
    QoIndptr: fx.Pointer,
    ValidSplits: fx.Pointer,
    QScale: fx.Pointer,
    KVScale: fx.Pointer,
    softmax_scale: fx.Float32,
    num_page_indices: fx.Int32,
    batch: fx.Int32,
    num_splits: fx.Int32,
    out_bf16_nosplit: fx.Constexpr[int],
    stream: fx.Stream = _DEFAULT_STREAM,
):
    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def kernel(
        Out: fx.Pointer,
        Lse: fx.Pointer,
        Q: fx.Pointer,
        KV: fx.Pointer,
        KvIndptr: fx.Pointer,
        KvPageIndices: fx.Pointer,
        KvLastPageLens: fx.Pointer,
        QoIndptr: fx.Pointer,
        ValidSplits: fx.Pointer,
        QScale: fx.Pointer,
        KVScale: fx.Pointer,
        softmax_scale: fx.Float32,
        num_page_indices: fx.Int32,
        num_splits: fx.Int32,
    ):
        S = num_splits
        # The wave-uniform and scheduling primitives below are raw rocdl ops: FlyDSL 0.5.0 has no
        # typed spelling for readfirstlane, sched_barrier, the gfx1250 split counter waits
        # (s_wait_dscnt / s_wait_asynccnt) or the split workgroup barrier.
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid & 31
        wave = rocdl.readfirstlane(T.i32, tid >> 5)  # uniform -> SGPR
        seq = fx.Int32(fx.block_idx.x)
        split = fx.Int32(fx.block_idx.y)
        col = lane & 15
        head = lane & 7
        half = lane >> 4
        base = fx.SharedAllocator(static=False).allocate(LDS_BYTES)._ptr
        addr = fx.index_cast(T.index, fx.ptrtoint(base))
        ld128, st128 = make_lds_copy_ops(128)
        ld64, st64 = make_lds_copy_ops(64)
        ld32, st32 = make_lds_copy_ops(32)
        global128 = make_global_load_b128()

        # ---- per-sequence geometry -------------------------------------------------------------
        page_begin = fx.Int32(ptr_buf_tensor(KvIndptr, fx.Int32)[seq])
        pages = fx.Int32(ptr_buf_tensor(KvIndptr, fx.Int32)[seq + 1]) - page_begin
        last_raw = fx.Int32(ptr_buf_tensor(KvLastPageLens, fx.Int32)[seq])
        last = (last_raw == fx.Int32(0)).select(fx.Int32(64), last_raw)
        has_pages = pages > fx.Int32(0)
        seq_len = has_pages.select((pages - 1) * 64 + last, fx.Int32(0))
        chunks = (pages + 1) >> 1
        count = (split < chunks).select((chunks - split + S - 1) // S, fx.Int32(0))
        tail_valid = (
            seq_len - (chunks - 1) * CHUNK_TOKENS
        )  # tokens in the sequence's last chunk
        has_tail = has_pages & (tail_valid < CHUNK_TOKENS) & (split == (chunks - 1) % S)
        tail_tile = count - 1  # only meaningful when has_tail
        row = fx.Int32(ptr_buf_tensor(QoIndptr, fx.Int32)[seq])
        page_rsrc = ptr_rsrc(KvPageIndices, num_page_indices * 4)

        def load_pair(chunk):
            # Physical page ids of a valid chunk (callers clamp). An absent second page (odd page
            # count) reuses the first, so every chunk issues the same copies and the copy-counter
            # waits stay exact. Select the index, not the loaded value: the ids are loaded a step
            # ahead and must not be consumed (s_wait_kmcnt) until they are used.
            i0 = page_begin + 2 * chunk
            i1 = i0 + (2 * chunk + 1 < pages).select(fx.Int32(1), fx.Int32(0))
            p0 = fx.Int32(buf_load_scalar(page_rsrc, i0, dwords=1))
            p1 = fx.Int32(buf_load_scalar(page_rsrc, i1, dwords=1))
            return p0, p1

        qs = ptr_buf_tensor(QScale, fx.Float32)[0]
        vs = ptr_buf_tensor(KVScale, fx.Float32)[0]
        factor = softmax_scale * qs * vs * fx.Float32(math.log2(math.e))
        qbase = fx.add_offset(Q, (row * NUM_HEADS + head) * Q_HEAD_DWORDS)
        atom = make_fp8_wmma_atom(64)
        qops = []
        for f in range_constexpr(9):
            chunks_q = [
                fx.Vector(global128(qbase, f * 16 + half * 4 + c * 8))
                for c in range_constexpr(2)
            ]
            qops.append(_rmem_i32(8, _concat_wmma_operand_k64(chunks_q)))
        zero = fx.Vector.filled(8, 0.0, fx.Float32)
        neg_inf = fx.Float32(float("-inf"))
        vrow = (lane >> 3) * 4 + (lane & 3)
        vcol = ((lane & 7) >> 2) * 8

        # ---- copies ------------------------------------------------------------------------------
        def issue_ids(p0, p1, stage):
            for page in range_constexpr(2):
                phys = p0 if page == 0 else p1
                # 64-bit page base (pools may exceed 2 GiB) kept wave-uniform; per-lane offsets stay
                # 32-bit so the async loads use the saddr + 32-bit vaddr form.
                page_ptr = fx.add_offset(KV, fx.Int64(phys) * PAGE_BYTES)
                src = fx.add_offset(page_ptr, wave * 8192)
                gv = fx.Tensor(fx.make_view(src, fx.make_layout((16, 512), (512, 1))))
                tile_shape = (16, 512)
                tdm, coords = rocdl.cdna5.make_tiled_tdm_atom(
                    rocdl.TensorLoad(),
                    gv,
                    fx.make_layout(tile_shape, (528, 1)),
                    tile_shape,
                    num_warps=1,
                )
                dst = fx.add_offset(
                    base, wave * WAVE_BYTES + stage * SLOT + page * PAGE_ROWS_BYTES
                )
                lv = fx.Tensor(
                    fx.make_view(
                        dst,
                        fx.make_layout((tile_shape, 1), ((528, 1), PAGE_ROWS_BYTES)),
                    )
                )
                blk = fx.zipped_divide(coords, tile_shape)[None, (0, None)]
                ts, tg = rocdl.cdna5.tdm_partition(
                    tdm, 0, fx.make_layout(1, 1), lv, blk
                )
                fx.copy(tdm, tg[None, 0], ts[None, 0])
                r = lane >> 2
                dc = (lane & 3) * 16
                # (phys >> 31) & 1 is 0 for every valid page id but not provably so: it keeps the
                # per-lane 32-bit offset inside the loop (LICM would otherwise hoist it as a 64-bit
                # value) and known non-negative, so the async loads use the wave-uniform 64-bit page
                # base (saddr) + a 32-bit offset instead of a 64-bit VALU add per load.
                page_dep = (phys >> 31) & 1
                for sub in range_constexpr(2):
                    gp = fx.add_offset(
                        page_ptr, page_dep + 32768 + (wave * 16 + r + sub * 8) * 64 + dc
                    )
                    lp = fx.add_offset(
                        base,
                        wave * WAVE_BYTES
                        + stage * SLOT
                        + ROPE
                        + page * 1024
                        + (r + sub * 8) * 64
                        + dc,
                    ).llvm_ptr
                    # Raw intrinsic: FlyDSL 0.5 has no async global->LDS copy atom.
                    rocdl.global_load_async_to_lds_b128(gp.llvm_ptr, lp, 0)

        def issue(chunk, stage):
            p0, p1 = load_pair(chunk)
            issue_ids(p0, p1, stage)

        def zero_tail_rows(stage):
            # Tail slots of a partial page may hold NaN, and P = 0 times NaN poisons PV, so each wave
            # zeroes the V (nope) rows of its own 32 tokens that lie past the sequence end. Call
            # after the wave's own copy wait and before the barrier that publishes the chunk.
            # Lane L owns row L; lanes with a valid row write the zeros to an unused dump area, so
            # there is no lane-divergent branch (LLVM would otherwise test exec on every step).
            page = lane >> 4
            r = lane & 15
            row_off = (page * 64 + wave * 16 + r >= tail_valid).select(
                wave * WAVE_BYTES + stage * SLOT + page * PAGE_ROWS_BYTES + r * 528,
                wave * WAVE_BYTES + DUMP_OFF,
            )
            zero4 = fx.Vector.filled(4, 0, fx.Int32)
            for k in range_constexpr(32):
                st128(addr, row_off + k * 16, zero4)

        def mask_tail_scores(scores):
            # Scores of tokens past the sequence end -> -inf (token = page*64 + wave*16 + half*8 + i).
            out = []
            for page in range_constexpr(2):
                tok0 = page * 64 + wave * 16 + half * 8
                out.append(
                    fx.Vector.from_elements(
                        [
                            (tok0 + i < tail_valid).select(scores[page][i], neg_inf)
                            for i in range_constexpr(8)
                        ],
                        fx.Float32,
                    )
                )
            return out

        # ---- LDS operand reads and matrix products -------------------------------------------------
        def load_keys(stage):
            keys = []
            for page in range_constexpr(2):
                for f in range_constexpr(9):
                    off = (
                        wave * WAVE_BYTES
                        + stage * SLOT
                        + (
                            page * PAGE_ROWS_BYTES + col * 528 + f * 64
                            if f < 8
                            else ROPE + page * 1024 + col * 64
                        )
                    )
                    parts = [
                        fx.Vector(ld128(addr, off + half * 16 + c * 32))
                        for c in range_constexpr(2)
                    ]
                    keys.append(_concat_wmma_operand_k64(parts))
            return keys

        def value_fragment(stage, j):
            dv = j // 2
            page = j % 2
            parts = []
            for w in range_constexpr(4):
                ptr = fx.add_offset(
                    base,
                    w * WAVE_BYTES
                    + stage * SLOT
                    + page * PAGE_ROWS_BYTES
                    + vrow * 528
                    + vcol
                    + wave * 128
                    + dv * 16,
                )
                # Raw intrinsic: FlyDSL 0.5 has no transposing LDS copy atom for FP8 WMMA B operands.
                parts.append(
                    fx.Vector(rocdl.ds_load_tr8_b64(T.vec(2, T.i32), ptr.llvm_ptr))
                )
            return _concat_ds_tr8_b64(parts)

        def gather_v(stage):
            return [value_fragment(stage, j) for j in range_constexpr(16)]

        def gather_p():
            pops = []
            for page in range_constexpr(2):
                parts = [
                    fx.Vector(
                        ld128(addr, P_OFF + (col + half * 16) * 64 + page * 32 + j * 16)
                    )
                    for j in range_constexpr(2)
                ]
                pops.append(_concat_wmma_operand_k64(parts))
            return pops

        def qk(keys, stage=None):
            # QK for one chunk. With ``stage``, the chunk's 16 V fragments are read between the first
            # 16 WMMAs (scheduling groups of four) so the LDS reads overlap the matrix work.
            acs = []
            for page in range_constexpr(2):
                ac = fx.make_rmem_tensor(8, fx.Float32)
                ac.store(zero)
                acs.append(ac)
            operands = []
            n = 0
            for page in range_constexpr(2):
                for f in range_constexpr(9):
                    if const_expr(stage is not None and n < 16):
                        operands.append(value_fragment(stage, n))
                    fx.gemm(
                        atom,
                        acs[page],
                        _rmem_i32(8, keys[page * 9 + f]),
                        qops[f],
                        acs[page],
                    )
                    if const_expr(stage is not None and (n + 1) % 4 == 0):
                        rocdl.sched_barrier(0)
                    n += 1
            if const_expr(stage is not None):
                rocdl.sched_barrier(0)
            return [fx.Vector(ac.load()) * factor for ac in acs], operands

        def dot_pv(pops, operands, outs, alpha):
            result = []
            for dv in range_constexpr(8):
                ac = fx.make_rmem_tensor(8, fx.Float32)
                ac.store(outs[dv] * alpha)
                for page in range_constexpr(2):
                    fx.gemm(
                        atom,
                        ac,
                        _rmem_i32(8, operands[dv * 2 + page]),
                        _rmem_i32(8, pops[page]),
                        ac,
                    )
                result.append(fx.Vector(ac.load()))
            return result

        # ---- softmax ---------------------------------------------------------------------------------
        def exp2(x):
            # Raw intrinsic: fmath.exp2 lowers to the OCML range-reduced exp2 (ldexp/compare/cndmask
            # around v_exp); scores are bounded, so the native v_exp_f32 is exact enough and shorter.
            return fx.Float32(rocdl.exp2(T.f32, x.ir_value()))

        def fmax(a, b):
            # maxnum (v_max_num / v_max3_num): scores are finite or -inf; NaN propagation not needed.
            return fx.Float32(fx.maxnumf(a, b))

        def reduce_max(vals):
            # Two independent chains so LLVM forms two v_max3_num chains.
            h = len(vals) // 2
            a = vals[0]
            for v in vals[1:h]:
                a = fmax(a, v)
            b = vals[h]
            for v in vals[h + 1 :]:
                b = fmax(b, v)
            return fmax(a, b)

        def tree_sum(vals):
            if const_expr(len(vals) == 1):
                return vals[0]
            h = len(vals) // 2
            return tree_sum(vals[:h]) + tree_sum(vals[h:])

        def sum_probs(vals):
            # f32x2 tree -> v_pk_add_f32.
            pairs = [
                fx.Vector.from_elements([vals[2 * k], vals[2 * k + 1]], fx.Float32)
                for k in range(len(vals) // 2)
            ]
            t = tree_sum(pairs)
            return t[0] + t[1]

        def pack4(vals, base_index):
            # Raw intrinsic: no FP8 pack op in FlyDSL 0.5. A poison "old" operand for the first half
            # word avoids the v_mov_b16 zero-initialisation a zero constant costs.
            lo = rocdl.cvt_pk_fp8_f32(
                T.i32,
                vals[base_index],
                vals[base_index + 1],
                llvm.mlir_poison(T.i32),
                0,
            )
            return fx.Int32(
                rocdl.cvt_pk_fp8_f32(
                    T.i32, vals[base_index + 2], vals[base_index + 3], lo, 1
                )
            )

        def publish_max(scores, m):
            local = reduce_max(
                [m] + [scores[page][i] for page in range(2) for i in range(8)]
            )
            local = fmax(local, _xor16_f32(local))
            st32(
                addr,
                MAX_OFF + wave * 128 + lane * 4,
                fx.Vector.from_elements([local.bitcast(fx.Int32)], fx.Int32),
            )

        def read_max():
            return [
                fx.Vector(ld32(addr, MAX_OFF + w * 128 + lane * 4))[0].bitcast(
                    fx.Float32
                )
                for w in range_constexpr(4)
            ]

        def softmax(scores, m, lsum, maxs):
            # New running max, rescale factor, FP32 denominator, and FP8 P stored for the exchange
            # (both P pages stored after all exps).
            new = reduce_max([m] + list(maxs))
            alpha = exp2(m - new)
            vals = [exp2(scores[n // 8][n % 8] - new) for n in range_constexpr(16)]
            denom = lsum * alpha + sum_probs(vals)
            packed = [
                fx.Vector.from_elements(
                    [
                        pack4(vals[page * 8 : page * 8 + 8], 0),
                        pack4(vals[page * 8 : page * 8 + 8], 4),
                    ],
                    fx.Int32,
                )
                for page in range(2)
            ]
            rocdl.sched_barrier(0)
            for page in range_constexpr(2):
                st64(addr, P_OFF + lane * 64 + wave * 8 + page * 32, packed[page])
            return new, denom, alpha

        def barrier():
            # Not gemm_common_gfx1250.workgroup_barrier (gpu.barrier): that adds its own LDS fence,
            # and this kernel places every s_wait_dscnt itself (e.g. dscnt 36 / 2 in the loop).
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)

        def softmax_sync(scores, m, lsum):
            # Stand-alone softmax step: exchange maxima, softmax, publish P.
            publish_max(scores, m)
            rocdl.s_wait_dscnt(0)
            barrier()
            m, lsum, alpha = softmax(scores, m, lsum, read_max())
            rocdl.s_wait_dscnt(0)
            barrier()
            return m, lsum, alpha

        # ---- main computation ------------------------------------------------------------------------
        result = [neg_inf, fx.Float32(0.0)] + [zero for _ in range_constexpr(8)]
        if count >= MIN_PIPELINE_CHUNKS:
            # Prologue: chunks 0..2 in flight; read chunk 0, then chunk 1; issue chunks 3 and 4.
            issue(split, fx.Int32(0))
            issue(split + S, fx.Int32(1))
            issue(split + 2 * S, fx.Int32(2))
            tdm_ops.tensor_wait(
                4
            )  # own chunk-0 copies done; chunks 1, 2 (2 TDM + 4 async each) may remain
            rocdl.s_wait_asynccnt(8)
            barrier()
            s0, _ = qk(load_keys(0))
            v0 = gather_v(0)
            m, lsum, alpha = softmax_sync(s0, neg_inf, fx.Float32(0.0))
            p0 = gather_p()
            tdm_ops.tensor_wait(2)
            rocdl.s_wait_asynccnt(4)
            rocdl.s_wait_dscnt(0)
            barrier()  # publishes chunk 1; all waves' slot-0 reads are complete
            issue(split + 3 * S, fx.Int32(0))
            s1, _ = qk(load_keys(1))
            v1 = gather_v(1)
            rocdl.s_wait_dscnt(0)
            barrier()
            issue(split + 4 * S, fx.Int32(1))  # slot 1 free: chunk-1 reads done
            pa, pb = load_pair(split + (count > 5).select(fx.Int32(5), count - 1) * S)
            # state: m, lsum, alpha | 8 outs | 2 P(i-1) | 16 V(i-1) | 16 V(i) | 2 scores(i) | ids of chunk i+4
            carried = (
                [m, lsum, alpha]
                + [zero for _ in range_constexpr(8)]
                + p0
                + v0
                + v1
                + s1
                + [pa, pb]
            )
            for cycle_start, state in range(
                fx.Int64(1), fx.Int64(count - 1), fx.Int64(6), init=carried
            ):
                carried = state
                for j in range_constexpr(6):
                    # Step i reads chunk i + 1 (K and V) from slot (i + 1) % 3 and issues chunk i + 4
                    # into it after barrier B. cycle_start = 1 (mod 3), so both slots are static.
                    nextstage = (2 + j) % 3
                    prev_x = (
                        j % 2 == 0
                    )  # V(i-1) bank: X (state 13..28) on even copies, Y (29..44) on odd
                    i = fx.Int32(cycle_start) + j
                    if i < count - 1:
                        m = fx.Float32(carried[0])
                        lsum = fx.Float32(carried[1])
                        alpha = fx.Float32(carried[2])
                        outs = [fx.Vector(carried[3 + k]) for k in range_constexpr(8)]
                        pprev = [fx.Vector(carried[11 + k]) for k in range_constexpr(2)]
                        vprev = [
                            fx.Vector(carried[(13 if prev_x else 29) + k])
                            for k in range_constexpr(16)
                        ]
                        vcur = [
                            fx.Vector(carried[(29 if prev_x else 13) + k])
                            for k in range_constexpr(16)
                        ]
                        scores = [
                            fx.Vector(carried[45 + k]) for k in range_constexpr(2)
                        ]
                        publish_max(scores, m)
                        # Own copies of chunk i + 1 done; chunks i + 2 and i + 3 may stay in flight.
                        if i + 3 < count:
                            tdm_ops.tensor_wait(4)
                            rocdl.s_wait_asynccnt(8)
                        else:
                            if i + 2 < count:
                                tdm_ops.tensor_wait(2)
                                rocdl.s_wait_asynccnt(4)
                            else:
                                tdm_ops.tensor_wait(0)
                                rocdl.s_wait_asynccnt(0)
                        if has_tail & (i + 1 == tail_tile):
                            zero_tail_rows(nextstage)
                        rocdl.s_wait_dscnt(0)
                        barrier()  # A: maxima and chunk i + 1 published
                        maxs = read_max()
                        rocdl.sched_barrier(0)
                        keys = load_keys(nextstage)
                        rocdl.sched_barrier(0)
                        outs = dot_pv(pprev, vprev, outs, alpha)
                        rocdl.s_wait_dscnt(
                            36
                        )  # the four max reads are older than the 36 K reads
                        m, lsum, alpha = softmax(scores, m, lsum, maxs)
                        rocdl.sched_barrier(0)
                        rocdl.s_wait_dscnt(
                            2
                        )  # K ready; the two younger P stores may be pending
                        s_next, v_next = qk(keys, nextstage)
                        rocdl.sched_barrier(0)
                        rocdl.s_wait_dscnt(
                            0
                        )  # all reads of slot (i + 1) % 3 complete before barrier B
                        barrier()  # B: P published; slot (i + 1) % 3 free
                        rocdl.sched_barrier(0)
                        p_next = gather_p()
                        if i + 4 < count:
                            issue_ids(
                                fx.Int32(carried[47]), fx.Int32(carried[48]), nextstage
                            )
                        future = (i + 5 < count).select(i + 5, count - 1)
                        next_a, next_b = load_pair(split + future * S)
                        # V(i + 1) replaces the consumed V(i - 1) bank: no register rotation.
                        if const_expr(prev_x):
                            carried = (
                                [m, lsum, alpha]
                                + outs
                                + p_next
                                + v_next
                                + vcur
                                + s_next
                                + [next_a, next_b]
                            )
                        else:
                            carried = (
                                [m, lsum, alpha]
                                + outs
                                + p_next
                                + vcur
                                + v_next
                                + s_next
                                + [next_a, next_b]
                            )
                carried = yield carried
            # Drain: PV of chunk count - 2, softmax and PV of chunk count - 1. count - 2 steps ran;
            # the bank holding V(count - 2) depends on their parity (workgroup-uniform branch).
            m = fx.Float32(carried[0])
            lsum = fx.Float32(carried[1])
            alpha = fx.Float32(carried[2])
            pl = [fx.Vector(carried[11 + k]) for k in range_constexpr(2)]
            outs = [fx.Vector(carried[3 + k]) for k in range_constexpr(8)]
            scores = [fx.Vector(carried[45 + k]) for k in range_constexpr(2)]
            if (
                has_tail
            ):  # the tail chunk is always this split's last: mask once, outside the loop
                scores = mask_tail_scores(scores)
            if count % 2 == 0:
                outs = dot_pv(
                    pl,
                    [fx.Vector(carried[13 + k]) for k in range_constexpr(16)],
                    outs,
                    alpha,
                )
                m, lsum, alpha = softmax_sync(scores, m, lsum)
                outs = dot_pv(
                    gather_p(),
                    [fx.Vector(carried[29 + k]) for k in range_constexpr(16)],
                    outs,
                    alpha,
                )
            else:
                outs = dot_pv(
                    pl,
                    [fx.Vector(carried[29 + k]) for k in range_constexpr(16)],
                    outs,
                    alpha,
                )
                m, lsum, alpha = softmax_sync(scores, m, lsum)
                outs = dot_pv(
                    gather_p(),
                    [fx.Vector(carried[13 + k]) for k in range_constexpr(16)],
                    outs,
                    alpha,
                )
            result = [m, lsum] + outs
        else:
            if count > 0:
                # Short split (< 5 chunks): one chunk at a time in slot 0, full waits.
                for t, state in range(
                    fx.Int64(0), fx.Int64(count), fx.Int64(1), init=result
                ):
                    ti = fx.Int32(t)
                    issue(split + ti * S, fx.Int32(0))
                    tdm_ops.tensor_wait(0)
                    rocdl.s_wait_asynccnt(0)
                    if has_tail & (ti == tail_tile):
                        zero_tail_rows(0)
                    rocdl.s_wait_dscnt(0)
                    barrier()
                    s, _ = qk(load_keys(0))
                    if has_tail & (ti == tail_tile):
                        s = mask_tail_scores(s)
                    m, lsum, alpha = softmax_sync(
                        s, fx.Float32(state[0]), fx.Float32(state[1])
                    )
                    outs = dot_pv(
                        gather_p(),
                        gather_v(0),
                        [fx.Vector(state[2 + k]) for k in range_constexpr(8)],
                        alpha,
                    )
                    rocdl.s_wait_dscnt(0)
                    barrier()  # all reads of slot 0 complete before the next chunk is issued
                    result = yield [m, lsum] + outs

        # ---- epilogue: merge wave denominators, normalise, store ------------------------------------
        m = fx.Float32(result[0])
        lsum = fx.Float32(result[1])
        lsum = lsum + _xor16_f32(lsum)
        st32(
            addr,
            MAX_OFF + wave * 128 + lane * 4,
            fx.Vector.from_elements([lsum.bitcast(fx.Int32)], fx.Int32),
        )
        rocdl.s_wait_dscnt(0)
        barrier()
        den = fx.Float32(0.0)
        for w in range_constexpr(4):
            den = den + fx.Vector(ld32(addr, MAX_OFF + w * 128 + lane * 4))[0].bitcast(
                fx.Float32
            )
        active = den > fx.Float32(0.0)
        scale = active.select(
            vs / den, fx.Float32(0.0)
        )  # one divide per lane; empty -> O = 0
        if const_expr(out_bf16_nosplit):
            out_row = row * NUM_HEADS + col
            outv = ptr_buf_tensor(Out, fx.BFloat16, unit_elems=8)
            if col < NUM_HEADS:
                for dv in range_constexpr(8):
                    vals = [
                        (fx.Float32(result[2 + dv][k]) * scale).to(fx.BFloat16)
                        for k in range_constexpr(8)
                    ]
                    buf_copy_store(
                        outv,
                        (out_row * 512 + wave * 128 + dv * 16 + half * 8) >> 3,
                        fx.Vector.from_elements(vals, fx.BFloat16),
                        elem=fx.BFloat16,
                        unit_elems=8,
                    )
            if (wave == fx.Int32(0)) & (lane < fx.Int32(NUM_HEADS)):
                lse = active.select(
                    m * fx.Float32(math.log(2.0)) + fmath.log(den),
                    fx.Float32(LSE_EMPTY),
                )
                ptr_buf_tensor(Lse, fx.Float32)[row * NUM_HEADS + lane] = lse
        else:
            # Inactive splits write nothing; the reducer reads only the first valid_split_count.
            out_row = (row * S + split) * NUM_HEADS + col
            outv = ptr_buf_tensor(Out, fx.Float32, unit_elems=4)
            if count > 0:
                if col < NUM_HEADS:
                    for dv in range_constexpr(8):
                        for h in range_constexpr(2):
                            vals = [
                                fx.Float32(result[2 + dv][4 * h + k]) * scale
                                for k in range_constexpr(4)
                            ]
                            buf_copy_store(
                                outv,
                                (
                                    out_row * 512
                                    + wave * 128
                                    + dv * 16
                                    + half * 8
                                    + 4 * h
                                )
                                >> 2,
                                fx.Vector.from_elements(vals, fx.Float32),
                                elem=fx.Float32,
                                unit_elems=4,
                            )
                if (wave == fx.Int32(0)) & (lane < fx.Int32(NUM_HEADS)):
                    ptr_buf_tensor(Lse, fx.Float32)[
                        (row * S + split) * NUM_HEADS + lane
                    ] = m * fx.Float32(math.log(2.0)) + fmath.log(den)
            if (split == fx.Int32(0)) & (tid == fx.Int32(0)):
                ptr_buf_tensor(ValidSplits, fx.Int32)[seq] = (chunks < S).select(
                    chunks, S
                )

    kernel(
        Out,
        Lse,
        Q,
        KV,
        KvIndptr,
        KvPageIndices,
        KvLastPageLens,
        QoIndptr,
        ValidSplits,
        QScale,
        KVScale,
        softmax_scale,
        num_page_indices,
        num_splits,
    ).launch(grid=(batch, num_splits), block=(BLOCK_THREADS,), stream=stream)


# Software-managed dependency counters (expert scheduling) measured faster than hardware
# interlocks for this kernel; iterative-ilp is the strategy the schedule was tuned with.
launch_mla_qh8_pagesize64_fp8_fp8.compile_hints = {
    "llvm_options": {
        "amdgpu-expert-scheduling-mode": True,
        "amdgpu-sched-strategy": "iterative-ilp",
    }
}
