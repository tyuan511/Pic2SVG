// SAM.swift — SAM ViT-B encoder ("sam_model") of the DeepEncoder.
//
// Input:  (1, 2048, 2048, 3) NHWC, normalized to [-1, 1]
// Output: (1, 32, 32, 1024)  NHWC — 1024 compressed visual tokens
//
// 128×128 patch grid (patch 16 over 2048); absolute pos embeds bicubically
// interpolated 64→128 (antialiased Keys cubic a = -0.5); 12 blocks with 14×14
// windowed attention except indexes {2, 5, 8, 11} which use global attention
// with decomposed relative position embeddings (tables linearly interpolated
// when the grid exceeds the pretraining size); neck convs; two stride-2 convs.

import Foundation
import MLX
import MLXNN

// MARK: - Relative position helpers

/// Linearly interpolate a relative-position table of shape (L, C) to the queried
/// size. Mirrors SAM's `get_rel_pos` including the q/k coordinate scaling.
func samRelPos(qSize: Int, kSize: Int, relPos: MLXArray) -> MLXArray {
    let maxRelDist = 2 * max(qSize, kSize) - 1
    let dtype = relPos.dtype
    var table = relPos
    if relPos.dim(0) != maxRelDist {
        // (L, C) -> (1, C, L); linear interpolation along the table axis.
        let src = relPos.asType(.float32).transposed(1, 0)[.newAxis, 0..., 0...]  // (1, C, L)
        let scale = Float(relPos.dim(0)) / Float(maxRelDist)
        let indices = MLX.maximum((MLX.arange(0, maxRelDist, dtype: .float32) + 0.5) * scale - 0.5, MLXArray(0))
        let idxFloor = MLX.floor(indices).asType(.int32)
        let idxCeil = MLX.minimum(idxFloor + 1, MLXArray(Int32(relPos.dim(0) - 1)))
        let weight = indices - idxFloor.asType(.float32)
        let lo = MLX.take(src, idxFloor, axis: 2)                    // (1, C, maxRelDist)
        let hi = MLX.take(src, idxCeil, axis: 2)
        let wLo = (1 - weight)[.newAxis, .newAxis, 0...]                 // (1, 1, maxRelDist)
        let wHi = weight[.newAxis, .newAxis, 0...]
        let resized = (lo * wLo + hi * wHi).asType(dtype)
        table = resized.reshaped(-1, maxRelDist).transposed(1, 0)    // (maxRelDist, C)
    }
    // Scale coords with the short-side ratio, then index the table.
    let ratioQK = max(Float(kSize) / Float(qSize), 1.0)
    let ratioKQ = max(Float(qSize) / Float(kSize), 1.0)
    let qCoords = MLX.arange(0, qSize, dtype: .float32)[0..., .newAxis] * ratioQK
    let kCoords = MLX.arange(0, kSize, dtype: .float32)[.newAxis, 0...] * ratioKQ
    let relCoords = (qCoords - kCoords) + (Float(kSize) - 1.0) * ratioKQ
    return MLX.take(table, relCoords.asType(.int32), axis: 0)        // (qSize, kSize, C)
}

// MARK: - Attention

public final class SAMAttention {
    /// Query-chunk size for the windowed/global attention; tunable for profiling.
    /// 512 pairs best with 2-deep asyncEval inside the 512 MiB MLX allocator cache.
    public static var chunkSize = 512
    var biasMs = 0.0, sdpaMs = 0.0
    let numHeads: Int
    let headDim: Int
    let scale: Float

    let qkv: Linear
    let proj: Linear
    let relPosH: MLXArray
    let relPosW: MLXArray
    private var relPosCache: (h: Int, w: Int, rhT: MLXArray, rwT: MLXArray)?
    private static var paramsCache: [UInt64: MLXArray] = [:]
    private static var fusedParamsCache: [String: MLXArray] = [:]
    private static let paramsLock = NSLock()

    /// Fused FlashAttention Metal kernel with on-the-fly 2D decomposed relative
    /// position bias (BQ=32, BK=32, BD=64, 4 simdgroups, online softmax in log2).
    /// Eliminates the 192 MiB/chunk bias materialization (~48 GiB DRAM traffic across
    /// the 4 global blocks + ~1.5 GiB across the 8 windowed blocks), chunking,
    /// output concatenation, and the post-attention (B,H,L,D)→(B,L,H*D) transpose.
    private static let fusedAttnHeader = """
        #include <metal_simdgroup_matrix>
        using namespace metal;

        inline short2 sam_sg_coord(ushort lane) {
            short qid = lane >> 2;
            short fm = (qid & 4) + ((lane >> 1) & 3);
            short fn = ((qid & 2) << 1) + ((lane & 1) << 1);
            return short2(fn, fm); // (col, row)
        }

        template <typename T, int BK, int LD, int NTHREADS>
        inline void sam_load_tile_vec8_unsafe(
            threadgroup T* dst,
            const device T* src,
            int64_t lds,
            int k_start,
            uint tid) {
            constexpr int VEC = 8;
            constexpr int TPR = 64 / VEC; // 8 threads per 64-elem row
            constexpr int RPP = NTHREADS / TPR;
            uint r_in = tid / TPR;
            uint c8 = (tid % TPR) * VEC;
            #pragma clang loop unroll(full)
            for (int pass = 0; pass < BK / RPP; ++pass) {
                int r = int(r_in) + pass * RPP;
                *reinterpret_cast<threadgroup uint4*>(dst + r * LD + c8) =
                    *reinterpret_cast<const device uint4*>(src + int64_t(k_start + r) * lds + c8);
            }
        }

        template <typename T, int BK, int LD, int NTHREADS>
        inline void sam_load_tile_vec8(
            threadgroup T* dst,
            const device T* src,
            int64_t lds,
            int k_start,
            int valid_rows,
            uint tid) {
            constexpr int VEC = 8;
            constexpr int TPR = 64 / VEC;
            constexpr int RPP = NTHREADS / TPR;
            uint r_in = tid / TPR;
            uint c8 = (tid % TPR) * VEC;
            for (int pass = 0; pass < BK / RPP; ++pass) {
                int r = int(r_in) + pass * RPP;
                threadgroup uint4* dp = reinterpret_cast<threadgroup uint4*>(dst + r * LD + c8);
                if (r < valid_rows) {
                    *dp = *reinterpret_cast<const device uint4*>(src + int64_t(k_start + r) * lds + c8);
                } else {
                    *dp = uint4(0);
                }
            }
        }
        """

    private static let fusedAttnKernel = MLXFast.metalKernel(
        name: "sam_fused_relpos_fa_32x32",
        inputNames: ["qkv", "rel_h", "rel_w", "params"],
        outputNames: ["out"],
        source: """
            constexpr int BQ = 32;
            constexpr int BK = 32;
            constexpr int BD = 64;
            constexpr int LD = 72; // BD + 8 (16-byte aligned, reduces bank conflicts)
            constexpr int K_TILES = 4;
            constexpr int NT = 128;
            constexpr float LOG2E = 1.4426950408889634f;
            constexpr float NEG_INF = -3.402823466e+38f;

            uint nq_idx = threadgroup_position_in_grid.x;
            uint h_idx = threadgroup_position_in_grid.y;
            uint b_idx = threadgroup_position_in_grid.z;
            uint sg = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;
            uint tid = sg * 32 + lane;

            int q_base = int(nq_idx) * BQ;
            int bh = int(b_idx) * NH + int(h_idx);

            float scale_log2 = as_type<float>(params[0]);
            int64_t qkv_b_stride = int64_t(params[1]);
            int64_t qkv_h_stride = int64_t(params[2]);
            int64_t qkv_l_stride = int64_t(params[3]);
            int64_t kv_delta = int64_t(params[4]);
            int64_t out_l_stride = int64_t(NH * BD);

            const device T* Q_ptr = qkv + int64_t(b_idx) * qkv_b_stride + int64_t(h_idx) * qkv_h_stride;
            const device T* K_ptr = Q_ptr + kv_delta;
            const device T* V_ptr = K_ptr + kv_delta;
            // Write directly into (B, H, W, NH * BD) layout to eliminate post-attention transpose.
            device T* O_ptr = out + (int64_t(b_idx) * L) * out_l_stride + int64_t(h_idx) * BD;

            threadgroup T Ks[BK * LD];
            threadgroup T Vs[BK * LD];

            short2 sc = sam_sg_coord(lane); // sc.x = col (0,2,4,6), sc.y = row (0..7)
            int my_q_row = q_base + int(sg) * 8 + int(sc.y);
            bool q_valid = (my_q_row < L);

            // Stage Q through Ks (temporary) before the K/V loop so global loads are coalesced.
            threadgroup T* Qs = Ks;
            {
                constexpr int VEC = 8;
                constexpr int TPR = 64 / VEC;
                constexpr int RPP = NT / TPR;
                uint r_in = tid / TPR;
                uint c8 = (tid % TPR) * VEC;
                for (int pass = 0; pass < BQ / RPP; ++pass) {
                    int r = int(r_in) + pass * RPP;
                    int qr = q_base + r;
                    threadgroup uint4* dp = reinterpret_cast<threadgroup uint4*>(Qs + r * LD + c8);
                    if (ALIGN_Q || qr < L) {
                        *dp = *reinterpret_cast<const device uint4*>(Q_ptr + int64_t(qr) * qkv_l_stride + c8);
                    } else {
                        *dp = uint4(0);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<T, 8, 8> Q_frag[8];
            #pragma clang loop unroll(full)
            for (int dd = 0; dd < 8; ++dd) {
                simdgroup_load(Q_frag[dd], Qs + int(sg) * 8 * LD + dd * 8, LD);
            }

            simdgroup_matrix<float, 8, 8> O_frag[8];
            #pragma clang loop unroll(full)
            for (int dd = 0; dd < 8; ++dd) {
                O_frag[dd] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }

            float m_i = NEG_INF;
            float l_i = 0.0f;

            const device T* rh_row = rel_h + (int64_t(bh) * L + (q_valid ? my_q_row : 0)) * H;
            const device T* rw_row = rel_w + (int64_t(bh) * L + (q_valid ? my_q_row : 0)) * W;
            float cached_rh = 0.0f;
            int cached_kh = -1;

            int nk = (L + BK - 1) / BK;
            for (int kb = 0; kb < nk; ++kb) {
                int k_start = kb * BK;
                int valid_k = min(BK, L - k_start);

                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ALIGN_K || valid_k == BK) {
                    sam_load_tile_vec8_unsafe<T, BK, LD, NT>(Ks, K_ptr, qkv_l_stride, k_start, tid);
                    sam_load_tile_vec8_unsafe<T, BK, LD, NT>(Vs, V_ptr, qkv_l_stride, k_start, tid);
                } else {
                    sam_load_tile_vec8<T, BK, LD, NT>(Ks, K_ptr, qkv_l_stride, k_start, valid_k, tid);
                    sam_load_tile_vec8<T, BK, LD, NT>(Vs, V_ptr, qkv_l_stride, k_start, valid_k, tid);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> S_frag[K_TILES];
                #pragma clang loop unroll(full)
                for (int j = 0; j < K_TILES; ++j) {
                    S_frag[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
                #pragma clang loop unroll(full)
                for (int dd = 0; dd < 8; ++dd) {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < K_TILES; ++j) {
                        simdgroup_matrix<T, 8, 8> K_frag;
                        simdgroup_load(K_frag, Ks + (j * 8) * LD + dd * 8, LD, 0, true);
                        simdgroup_multiply_accumulate(S_frag[j], Q_frag[dd], K_frag, S_frag[j]);
                    }
                }

                float row_max = m_i;
                if (W_POW2 != 0) {
                    int kh = k_start / W;
                    if (kh != cached_kh) {
                        cached_rh = q_valid ? (float(rh_row[kh]) * LOG2E) : 0.0f;
                        cached_kh = kh;
                    }
                    int kw_base = k_start & (W - 1);
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < K_TILES; ++j) {
                        int kw0 = kw_base + j * 8 + int(sc.x);
                        vec<T, 2> rwp = *reinterpret_cast<const device vec<T, 2>*>(rw_row + kw0);
                        float rw0 = q_valid ? (float(rwp[0]) * LOG2E) : 0.0f;
                        float rw1 = q_valid ? (float(rwp[1]) * LOG2E) : 0.0f;
                        auto& te = S_frag[j].thread_elements();
                        float v0 = fma(te[0], scale_log2, cached_rh + rw0);
                        float v1 = fma(te[1], scale_log2, cached_rh + rw1);
                        if (!ALIGN_K) {
                            if (j * 8 + int(sc.x) >= valid_k) v0 = NEG_INF;
                            if (j * 8 + int(sc.x) + 1 >= valid_k) v1 = NEG_INF;
                        }
                        te[0] = v0;
                        te[1] = v1;
                        row_max = max(row_max, max(v0, v1));
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < K_TILES; ++j) {
                        int c0 = j * 8 + int(sc.x);
                        int k0 = k_start + c0;
                        int k1 = k0 + 1;
                        float v0 = NEG_INF, v1 = NEG_INF;
                        if (c0 < valid_k) {
                            int kh0 = k0 / W;
                            int kw0 = k0 - kh0 * W;
                            float b0 = q_valid ? (float(rh_row[kh0]) + float(rw_row[kw0])) * LOG2E : 0.0f;
                            v0 = fma(S_frag[j].thread_elements()[0], scale_log2, b0);
                        }
                        if (c0 + 1 < valid_k) {
                            int kh1 = k1 / W;
                            int kw1 = k1 - kh1 * W;
                            float b1 = q_valid ? (float(rh_row[kh1]) + float(rw_row[kw1])) * LOG2E : 0.0f;
                            v1 = fma(S_frag[j].thread_elements()[1], scale_log2, b1);
                        }
                        S_frag[j].thread_elements()[0] = v0;
                        S_frag[j].thread_elements()[1] = v1;
                        row_max = max(row_max, max(v0, v1));
                    }
                }

                // Row reduction across the 4 lanes owning the same row in an 8x8 simdgroup_matrix.
                row_max = max(row_max, simd_shuffle_xor(row_max, 1));
                row_max = max(row_max, simd_shuffle_xor(row_max, 8));

                float alpha = fast::exp2(m_i - row_max);
                m_i = row_max;
                l_i *= alpha;

                #pragma clang loop unroll(full)
                for (int dd = 0; dd < 8; ++dd) {
                    O_frag[dd].thread_elements()[0] *= alpha;
                    O_frag[dd].thread_elements()[1] *= alpha;
                }

                float row_sum = 0.0f;
                simdgroup_matrix<T, 8, 8> P_frag[K_TILES];
                #pragma clang loop unroll(full)
                for (int j = 0; j < K_TILES; ++j) {
                    float p0 = fast::exp2(S_frag[j].thread_elements()[0] - row_max);
                    float p1 = fast::exp2(S_frag[j].thread_elements()[1] - row_max);
                    row_sum += (p0 + p1);
                    P_frag[j].thread_elements()[0] = T(p0);
                    P_frag[j].thread_elements()[1] = T(p1);
                }
                row_sum += simd_shuffle_xor(row_sum, 1);
                row_sum += simd_shuffle_xor(row_sum, 8);
                l_i += row_sum;

                #pragma clang loop unroll(full)
                for (int j = 0; j < K_TILES; ++j) {
                    #pragma clang loop unroll(full)
                    for (int dd = 0; dd < 8; ++dd) {
                        simdgroup_matrix<T, 8, 8> V_frag;
                        simdgroup_load(V_frag, Vs + (j * 8) * LD + dd * 8, LD);
                        simdgroup_multiply_accumulate(O_frag[dd], P_frag[j], V_frag, O_frag[dd]);
                    }
                }
            }

            float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;
            int row0 = q_base + int(sg) * 8;
            if (ALIGN_Q || row0 + 8 <= L) {
                #pragma clang loop unroll(full)
                for (int dd = 0; dd < 8; ++dd) {
                    simdgroup_matrix<T, 8, 8> o_out;
                    o_out.thread_elements()[0] = T(O_frag[dd].thread_elements()[0] * inv_l);
                    o_out.thread_elements()[1] = T(O_frag[dd].thread_elements()[1] * inv_l);
                    simdgroup_store(o_out, O_ptr + int64_t(row0) * out_l_stride + dd * 8, out_l_stride);
                }
            } else if (q_valid) {
                #pragma clang loop unroll(full)
                for (int dd = 0; dd < 8; ++dd) {
                    int my_col = dd * 8 + int(sc.x);
                    O_ptr[int64_t(my_q_row) * out_l_stride + my_col] = T(O_frag[dd].thread_elements()[0] * inv_l);
                    O_ptr[int64_t(my_q_row) * out_l_stride + my_col + 1] = T(O_frag[dd].thread_elements()[1] * inv_l);
                }
            }
            """,
        header: fusedAttnHeader,
        ensureRowContiguous: false
    )

    /// Fused Metal kernel for decomposed 2D relative position bias:
    ///   out[bh, q, kh * W + kw] = relH[bh, start + q, kh] + relW[bh, start + q, kw]
    /// Avoids slicing/reshaping `relH`/`relW` and performs coalesced writes.
    private static let biasKernel = MLXFast.metalKernel(
        name: "sam_decomposed_bias",
        inputNames: ["rel_h", "rel_w", "params"],
        outputNames: ["out"],
        source: """
            uint kw = thread_position_in_grid.x;
            uint kh0 = thread_position_in_grid.y * 8;
            uint bq = thread_position_in_grid.z;
            uint start = params[0];
            uint n = params[1];
            uint total_bq = params[2];
            if (kw >= W || bq >= total_bq) return;
            uint bh = bq / n;
            uint q = bq - bh * n;
            uint row = bh * L + (start + q);
            float w_val = float(rel_w[row * W + kw]);
            uint h_base = row * H;
            uint out_base = bq * (H * W) + kw;
            for (uint i = 0; i < 8; ++i) {
                uint kh = kh0 + i;
                if (kh < H) {
                    out[out_base + kh * W] = T(float(rel_h[h_base + kh]) + w_val);
                }
            }
        """
    )

    init(bag: WeightBag, prefix: String, dim: Int, numHeads: Int) throws {
        self.numHeads = numHeads
        self.headDim = dim / numHeads
        self.scale = pow(Float(self.headDim), -0.5)

        let qkvL = Linear(weight: try bag.get("\(prefix).attn.qkv.weight"), bias: try bag.get("\(prefix).attn.qkv.bias"))
        qkv = qkvL
        let projL = Linear(weight: try bag.get("\(prefix).attn.proj.weight"), bias: try bag.get("\(prefix).attn.proj.bias"))
        proj = projL
        relPosH = try bag.get("\(prefix).attn.rel_pos_h")
        relPosW = try bag.get("\(prefix).attn.rel_pos_w")
    }

    private static func cachedFusedParams(scale: Float, L: Int, numHeads: Int, headDim: Int) -> MLXArray {
        let log2e: Float = 1.4426950408889634
        let scaleBits = (scale * log2e).bitPattern
        let key = "\(scaleBits)_\(L)_\(numHeads)_\(headDim)"
        paramsLock.lock()
        defer { paramsLock.unlock() }
        if let existing = fusedParamsCache[key] { return existing }
        let sl = 3 * numHeads * headDim
        let sb = L * sl
        let sh = headDim
        let kd = numHeads * headDim
        let arr = MLXArray([scaleBits, UInt32(sb), UInt32(sh), UInt32(sl), UInt32(kd)])
        MLX.eval(arr)
        fusedParamsCache[key] = arr
        return arr
    }

    private static func cachedParams(start: Int, n: Int, totalBQ: Int) -> MLXArray {
        let key = (UInt64(start) << 40) | (UInt64(n) << 20) | UInt64(totalBQ)
        paramsLock.lock()
        defer { paramsLock.unlock() }
        if let existing = paramsCache[key] { return existing }
        let arr = MLXArray([UInt32(start), UInt32(n), UInt32(totalBQ)])
        MLX.eval(arr)
        paramsCache[key] = arr
        return arr
    }

    /// Compute (B, numHeads, end-start, H*W) additive bias from contiguous
    /// relH (B*numHeads, L, H) and relW (B*numHeads, L, W).
    static func makeBiasMetal(relH: MLXArray, relW: MLXArray, start: Int, end: Int,
                              B: Int, numHeads: Int, H: Int, W: Int) -> MLXArray {
        let L = H * W
        let n = end - start
        let bh = B * numHeads
        let totalBQ = bh * n
        let params = cachedParams(start: start, n: n, totalBQ: totalBQ)
        let gridY = (H + 7) / 8
        let tgX = W <= 256 ? W : 128
        let tgY = (tgX * 2 <= 256 && gridY % 2 == 0) ? 2 : 1
        return biasKernel(
            [relH, relW, params],
            template: [("T", relH.dtype), ("L", L), ("H", H), ("W", W)],
            grid: (W, gridY, totalBQ),
            threadGroup: (tgX, tgY, 1),
            outputShapes: [[B, numHeads, n, L]],
            outputDTypes: [relH.dtype]
        )[0]
    }

    /// x: (B, H, W, C) — full grid (global blocks) or windowed batch. Returns same shape.
    func callAsFunction(_ x: MLXArray, applyProj: Bool = true) -> MLXArray {
        let B = x.dim(0), H = x.dim(1), W = x.dim(2), L = H * W

        let qkvRaw = self.qkv(x)                           // (B, H, W, 3 * numHeads * headDim)
        let qkv = qkvRaw
            .reshaped(B, L, 3, numHeads, headDim)
            .transposed(2, 0, 3, 1, 4)                    // (3, B, heads, L, hd)
        let q = qkv[0]
        perfSink?("att.qkv", qkvRaw)
        // Fold heads into batch for the rel-pos helper (python parity).
        let qFlat = q.reshaped(B * numHeads, L, headDim)
        let rhT: MLXArray
        let rwT: MLXArray
        if let cached = relPosCache, cached.h == H, cached.w == W {
            rhT = cached.rhT
            rwT = cached.rwT
        } else {
            let computedHT = samRelPos(qSize: H, kSize: H, relPos: relPosH).transposed(0, 2, 1)
            let computedWT = samRelPos(qSize: W, kSize: W, relPos: relPosW).transposed(0, 2, 1)
            MLX.eval(computedHT, computedWT)
            relPosCache = (H, W, computedHT, computedWT)
            rhT = computedHT
            rwT = computedWT
        }
        let rq = qFlat.reshaped(B * numHeads, H, W, headDim)
        let relH = MLX.matmul(rq, rhT).reshaped(B * numHeads, L, H)
        let relW = MLX.matmul(rq.transposed(0, 2, 1, 3), rwT)
            .transposed(0, 2, 1, 3)
            .reshaped(B * numHeads, L, W)
        perfSink?("att.relpos", relH)

        let out: MLXArray
        if headDim == 64 {
            let qkvC = MLX.contiguous(qkvRaw)
            let relHC = MLX.contiguous(relH)
            let relWC = MLX.contiguous(relW)
            let params = Self.cachedFusedParams(scale: scale, L: L, numHeads: numHeads, headDim: headDim)
            let wPow2 = ((W & (W - 1)) == 0 && W >= 32) ? 1 : 0
            let alignQ = (L % 32 == 0) ? 1 : 0
            let alignK = (L % 32 == 0) ? 1 : 0
            let nq = (L + 31) / 32
            out = Self.fusedAttnKernel(
                [qkvC, relHC, relWC, params],
                template: [
                    ("T", qkvC.dtype),
                    ("NH", numHeads),
                    ("L", L),
                    ("H", H),
                    ("W", W),
                    ("W_POW2", wPow2),
                    ("ALIGN_Q", alignQ),
                    ("ALIGN_K", alignK),
                ],
                grid: (nq * 128, numHeads, B),
                threadGroup: (128, 1, 1),
                outputShapes: [[B, H, W, numHeads * headDim]],
                outputDTypes: [qkvC.dtype]
            )[0]
            perfSink?("att.sdpa", out)
            perfSink?("att.reshape", out)
        } else {
            let k = qkv[1], v = qkv[2]
            let chunk = Self.chunkSize
            let joined: MLXArray
            if L <= chunk {
                let bias = Self.makeBiasMetal(relH: relH, relW: relW, start: 0, end: L,
                                              B: B, numHeads: numHeads, H: H, W: W)
                joined = MLXFast.scaledDotProductAttention(
                    queries: q, keys: k, values: v, scale: scale, mask: bias)
            } else {
                var outs: [MLXArray] = []
                outs.reserveCapacity((L + chunk - 1) / chunk)
                var prev: MLXArray? = nil
                var start = 0
                while start < L {
                    let end = min(start + chunk, L)
                    let bias = Self.makeBiasMetal(relH: relH, relW: relW, start: start, end: end,
                                                  B: B, numHeads: numHeads, H: H, W: W)
                    let o = MLXFast.scaledDotProductAttention(
                        queries: q[0..., 0..., start..<end, 0...], keys: k, values: v,
                        scale: scale, mask: bias)
                    MLX.asyncEval(o)
                    if let p = prev { MLX.eval(p) }
                    prev = o
                    outs.append(o)
                    start = end
                }
                if let p = prev { MLX.eval(p) }
                joined = MLX.concatenated(outs, axis: 2)
            }
            perfSink?("att.sdpa", joined)
            out = joined
                .reshaped(B, numHeads, H, W, headDim)
                .transposed(0, 2, 3, 1, 4)
                .reshaped(B, H, W, -1)
            perfSink?("att.reshape", out)
        }
        if !applyProj { return out }
        let projected = proj(out)
        perfSink?("att.proj", projected)
        return projected
    }
}

// MARK: - Blocks

final class SAMBlock {
    let norm1: LN
    let norm2: LN
    let attn: SAMAttention
    let lin1: Linear
    let lin2: Linear
    let windowSize: Int

    init(bag: WeightBag, prefix: String, dim: Int, numHeads: Int,
         windowSize: Int) throws {
        norm1 = LN(weight: try bag.get("\(prefix).norm1.weight"), bias: try bag.get("\(prefix).norm1.bias"), eps: 1e-6)
        norm2 = LN(weight: try bag.get("\(prefix).norm2.weight"), bias: try bag.get("\(prefix).norm2.bias"), eps: 1e-6)
        attn = try SAMAttention(bag: bag, prefix: prefix, dim: dim, numHeads: numHeads)
        lin1 = Linear(weight: try bag.get("\(prefix).mlp.lin1.weight"), bias: try bag.get("\(prefix).mlp.lin1.bias"))
        lin2 = Linear(weight: try bag.get("\(prefix).mlp.lin2.weight"), bias: try bag.get("\(prefix).mlp.lin2.bias"))
        self.windowSize = windowSize
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let shortcut = x
        let a = norm1(x)
        let attended: MLXArray
        if windowSize > 0 {
            let (windows, padHW) = windowPartition(a, windowSize: windowSize)
            perfSink?("blk.partition", windows)
            let w = attn(windows, applyProj: false)
            let unpartitioned = windowUnpartition(w, windowSize: windowSize, padHW: padHW, hw: (x.dim(1), x.dim(2)))
            attended = attn.proj(unpartitioned)
            perfSink?("att.proj", attended)
        } else {
            attended = attn(a)
        }
        let y = shortcut + attended
        let n2 = norm2(y)
        let g = geluExact(lin1(n2))
        perfSink?("blk.mlp1", g)
        let m = lin2(g)
        perfSink?("blk.mlp", m)
        return y + m
    }
}

/// Exact (erf-based) GELU matching `nn.GELU()` defaults (compiled/fused in MLXNN).
func geluExact(_ x: MLXArray) -> MLXArray {
    MLXNN.gelu(x)
}

// MARK: - Window partition

func windowPartition(_ x: MLXArray, windowSize: Int) -> (MLXArray, (Int, Int)) {
    let (B, H, W, C) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
    let padH = (windowSize - H % windowSize) % windowSize
    let padW = (windowSize - W % windowSize) % windowSize
    var padded = x
    if padH > 0 || padW > 0 {
        padded = MLX.padded(x, widths: [IntOrPair((0, 0)), IntOrPair((0, padH)),
                                IntOrPair((0, padW)), IntOrPair((0, 0))])
    }
    let (Hp, Wp) = (H + padH, W + padW)
    let windows = padded
        .reshaped(B, Hp / windowSize, windowSize, Wp / windowSize, windowSize, C)
        .transposed(0, 1, 3, 2, 4, 5)
        .reshaped(-1, windowSize, windowSize, C)
    return (windows, (Hp, Wp))
}

func windowUnpartition(_ windows: MLXArray, windowSize: Int,
                       padHW: (Int, Int), hw: (Int, Int)) -> MLXArray {
    let (Hp, Wp) = padHW
    let (H, W) = hw
    let total = windows.dim(0)
    let B = total / (Hp / windowSize * Wp / windowSize)
    var x = windows
        .reshaped(B, Hp / windowSize, Wp / windowSize, windowSize, windowSize, -1)
        .transposed(0, 1, 3, 2, 4, 5)
        .reshaped(B, Hp, Wp, -1)
    if Hp > H || Wp > W {
        x = x[0..., 0..<H, 0..<W, 0...]
    }
    return x
}

// MARK: - Encoder

final class SAMEncoder {
    let patchEmbed: Conv2
    let posEmbed: MLXArray                              // (1, 64, 64, 768)
    let blocks: [SAMBlock]
    let neckConv1: Conv2
    let neckLN1: LN
    let neckConv2: Conv2
    let neckLN2: LN
    let net2: Conv2
    let net3: Conv2
    private var posEmbedCache: (grid: Int, dtype: DType, pe: MLXArray)?

    init(bag: WeightBag) throws {
        patchEmbed = try Conv2(bag: bag, key: "sam_model.patch_embed.proj.weight", stride: 16, padding: 0, bias: true)
        posEmbed = try bag.get("sam_model.pos_embed")

        var bs: [SAMBlock] = []
        bs.reserveCapacity(SVGModelConfig.samDepth)
        for i in 0..<SVGModelConfig.samDepth {
            let window = SVGModelConfig.samGlobalAttnIndexes.contains(i) ? 0 : SVGModelConfig.samWindowSize
            bs.append(try SAMBlock(
                bag: bag, prefix: "sam_model.blocks.\(i)",
                dim: SVGModelConfig.samEmbedDim,
                numHeads: SVGModelConfig.samNumHeads,
                windowSize: window))
        }
        blocks = bs

        neckConv1 = try Conv2(bag: bag, key: "sam_model.neck.0.weight", stride: 1, padding: 0, bias: false)
        neckLN1 = LN(weight: try bag.get("sam_model.neck.1.weight"), bias: try bag.get("sam_model.neck.1.bias"), eps: 1e-6)
        neckConv2 = try Conv2(bag: bag, key: "sam_model.neck.2.weight", stride: 1, padding: 1, bias: false)
        neckLN2 = LN(weight: try bag.get("sam_model.neck.3.weight"), bias: try bag.get("sam_model.neck.3.bias"), eps: 1e-6)
        net2 = try Conv2(bag: bag, key: "sam_model.net_2.weight", stride: 2, padding: 1, bias: false)
        net3 = try Conv2(bag: bag, key: "sam_model.net_3.weight", stride: 2, padding: 1, bias: false)
    }

    /// x: (1, 2048, 2048, 3) → (1, 32, 32, 1024)
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = patchEmbed(x)                                        // (1, 128, 128, 768)
        perfSink?("sam.patch", h)
        // Absolute pos embed: NHWC → NCHW Float32 bicubic 64→128 → NHWC (cached).
        let grid = h.dim(1)
        let pe: MLXArray
        if let cached = posEmbedCache, cached.grid == grid, cached.dtype == h.dtype {
            pe = cached.pe
        } else {
            let computed = bicubicNCHW(posEmbed.transposed(0, 3, 1, 2).asType(.float32),
                                       outH: grid, outW: grid).asType(h.dtype)
                .transposed(0, 2, 3, 1)
            MLX.eval(computed)
            posEmbedCache = (grid, h.dtype, computed)
            pe = computed
        }
        h = h + pe
        perfSink?("sam.posembed", h)
        for (i, blk) in blocks.enumerated() {
            h = blk(h)
            perfSink?("sam.block\(i)", h)
        }
        h = neckLN1(neckConv1(h))
        perfSink?("sam.neckconv", h)
        h = neckLN2(neckConv2(h))
        h = net2(h)                                                  // (1, 64, 64, 512)
        h = net3(h)                                                  // (1, 32, 32, 1024)
        perfSink?("sam.neck", h)
        return h
    }
}
