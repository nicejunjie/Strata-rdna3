// [claude 12-24] the recurrence step of a self-committing window (one row a slot) without rewriting the state each token.
// gdn_step_norm_multi_kernel<false> reads and writes a head's 64 KB of state for every token: 16 streams x 30 layers is 0.94 GB a
// window, the memory bandwidth's bound.  Here a step's update - the key k, the column factors delta and the decay g, 1 KB - is
// appended beside the state, and the next steps replay the pending updates on what they read, in order, with the same expression
// (s = fmaf(g, s, k * delta)): every value is bitwise the eager kernel's.  The step that finds kGdnPend - 1 updates pending writes
// the state back.  gdn_lazy_settle writes a slot's state back at any point; the state's other readers and writers call it first.
#pragma once
// a layer's pending block: [head] { [P][S] k, [P][S] delta, [P] g, count, padding to 32 floats }
constexpr int kGdnPendHead = kGdnPend * 2 * S + 32;
static_assert(kGdnPend + 1 <= 32, "gdn_lazy: the g and the count share 32 floats");

template <bool Q>
__global__ void __launch_bounds__(S * RG) gdn_step_lazy_kernel(const float* __restrict__ hbuf, int C, const float* __restrict__ gate,
                                                               const float* __restrict__ beta, const float* __restrict__ z,
                                                               const float* __restrict__ gamma, float eps, float* __restrict__ y,
                                                               int h_k, int h_v, GdnQ81* __restrict__ xq, GdnGroups grp, GdnPendRef pr) { STRATA_KACQ();
    __shared__ __align__(16) float pk[kGdnPend][S];
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][S];
    __shared__ float wsum[S / 32];
    const int gi = blockIdx.y, f = grp.first[gi], head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y;
    float* __restrict__ const state = grp.state[gi];
    float* __restrict__ const pend = pr.pend[gi] + (size_t) head * kGdnPendHead;
    const int qh = head % h_k, qk = S * h_k, value_dim = S * h_v;
    const float* const ht = hbuf + (size_t) f * C;
    // every read first
    float* const base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
    float s[RPG];
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    float d[kGdnPend - 1], pg[kGdnPend - 1], kq;
#pragma unroll
    for (int i = 0; i < kGdnPend - 1; ++i) d[i] = pend[(kGdnPend + i) * S + col];
#pragma unroll
    for (int i = 0; i < kGdnPend - 1; ++i) pg[i] = pend[2 * kGdnPend * S + i];
    const int m = reinterpret_cast<const int*>(pend)[2 * kGdnPend * S + kGdnPend];
    const float v = ht[2 * qk + head * S + col], be = beta[(size_t) f * h_v + head], ga = gate[(size_t) f * h_v + head];
    kq = rg == 0 ? ht[qk + qh * S + col] : rg == 1 ? ht[qh * S + col] : 0.0f;
    float kp[(kGdnPend - 1 + RG - 1) / RG];
#pragma unroll
    for (int j = 0; j < (kGdnPend - 1 + RG - 1) / RG; ++j) { const int i = j * RG + rg; kp[j] = i < kGdnPend - 1 ? pend[i * S + col] : 0.0f; }
    const float gam = rg == 0 ? gamma[col] : 0.0f;
    if (rg == 0) sk[col] = kq;
    if (rg == 1) sq[col] = kq;
#pragma unroll
    for (int j = 0; j < (kGdnPend - 1 + RG - 1) / RG; ++j) { const int i = j * RG + rg; if (i < kGdnPend) pk[i][col] = kp[j]; }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kGdnPend - 1; ++i) {
        if (i >= m) break;
        const float4* const k4 = reinterpret_cast<const float4*>(&pk[i][rg * RPG]);
        float4 q[RPG / 4];
#pragma unroll
        for (int r = 0; r < RPG / 4; ++r) q[r] = k4[r];
#pragma unroll
        for (int r = 0; r < RPG / 4; ++r) {
            s[4 * r] = fmaf(pg[i], s[4 * r], q[r].x * d[i]); s[4 * r + 1] = fmaf(pg[i], s[4 * r + 1], q[r].y * d[i]);
            s[4 * r + 2] = fmaf(pg[i], s[4 * r + 2], q[r].z * d[i]); s[4 * r + 3] = fmaf(pg[i], s[4 * r + 3], q[r].w * d[i]);
        }
    }
    const float g = __expf(ga);
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
    red[rg][col] = kv;
    __syncthreads();
    const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
    const float delta = (v - g * kv_col) * be;
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
        o = fmaf(s[r], sq[rg * RPG + r], o);
    }
    __syncthreads();
    red[rg][col] = o;
    __syncthreads();
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
        sq_part = oc * oc;
    }
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
    __syncthreads();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz = z[(size_t) f * value_dim + head * S + col];
        const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
        y[(size_t) f * value_dim + head * S + col] = yv;
        if constexpr (Q) gdn_q8_1_store(xq + (size_t) f * value_dim / 32, (size_t) head * S + col, yv);
    }
    if (m >= kGdnPend - 1) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        if (rg == 0 && col == 0) reinterpret_cast<int*>(pend)[2 * kGdnPend * S + kGdnPend] = 0;
    } else if (rg == 0) {
        pend[(size_t) m * S + col] = kq;
        pend[(size_t) (kGdnPend + m) * S + col] = delta;
        if (col == 0) { pend[2 * kGdnPend * S + m] = g; reinterpret_cast<int*>(pend)[2 * kGdnPend * S + kGdnPend] = m + 1; }
    }
}

// a slot's pending updates into its state, every layer (blockIdx.y = layer); the counts go to 0
__global__ void __launch_bounds__(S * RG) gdn_lazy_settle_kernel(float* __restrict__ state, long long state_stride, float* __restrict__ pend,
                                                                 long long pend_stride, int h_v) { STRATA_KACQ();
    __shared__ float pk[kGdnPend][S];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y;
    pend += (size_t) blockIdx.y * pend_stride + (size_t) head * kGdnPendHead;
    int* const cnt = reinterpret_cast<int*>(pend) + 2 * kGdnPend * S + kGdnPend;
    const int m = *cnt;
    __syncthreads();
    if (m <= 0) return;
    for (int i = rg; i < m; i += RG) pk[i][col] = pend[(size_t) i * S + col];
    float* const base = state + (size_t) blockIdx.y * state_stride + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
    float s[RPG];
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    __syncthreads();
    for (int i = 0; i < m; ++i) {
        const float gj = pend[2 * kGdnPend * S + i], di = pend[(size_t) (kGdnPend + i) * S + col];
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = fmaf(gj, s[r], pk[i][rg * RPG + r] * di);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    if (rg == 0 && col == 0) *cnt = 0;
}

// [claude 12-24] the recurrence step of a window whose rows are checked before they count (a stream's row and its drafts: groups of 1..kGdnPend
// rows).  gdn_step_norm_multi_kernel<true> left the state alone and the batch commit read and rewrote all of it for the kept rows (0.94 GB a
// 16-stream window, ~1.4 ms on the card the drafter needs then).  Here the window's rows leave their updates (k, delta, g) in the free
// places of the pending block, uncounted; the commit only adds the number of kept rows to the count (gdn_lazy_keep_kernel).  A step that
// finds no room for its rows first writes the state back with the counted updates (the replay it has done anyway).  Replay and step are
// gdn_step_commit_body's / gdn_step_norm_multi_kernel's expressions: every output and every settled state bitwise theirs.
template <bool Q>
__global__ void __launch_bounds__(S * RG) gdn_step_lazy_multi_kernel(const float* __restrict__ hbuf, int C, const float* __restrict__ gate,
                                                                     const float* __restrict__ beta, const float* __restrict__ z,
                                                                     const float* __restrict__ gamma, float eps, float* __restrict__ y,
                                                                     int h_k, int h_v, GdnQ81* __restrict__ xq, GdnGroups grp, GdnPendRef pr) { STRATA_KACQ();
    __shared__ __align__(16) float pk[kGdnPend][S];
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S / 32];
    const int gi = blockIdx.y, f = grp.first[gi], T = grp.ntok[gi], head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y;
    float* __restrict__ const state = grp.state[gi];
    float* __restrict__ const pend = pr.pend[gi] + (size_t) head * kGdnPendHead;
    hbuf += (size_t) f * C;
    gate += (size_t) f * h_v;
    beta += (size_t) f * h_v;
    z += (size_t) f * S * h_v;
    y += (size_t) f * S * h_v;
    if constexpr (Q) xq += (size_t) f * S * h_v / 32;
    const int qh = head % h_k, qk = S * h_k, value_dim = S * h_v;
    // every read first
    float* const base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
    float s[RPG];
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    float d[kGdnPend], pg[kGdnPend];
#pragma unroll
    for (int i = 0; i < kGdnPend; ++i) d[i] = pend[(kGdnPend + i) * S + col];
#pragma unroll
    for (int i = 0; i < kGdnPend; ++i) pg[i] = pend[2 * kGdnPend * S + i];
    const int m = reinterpret_cast<const int*>(pend)[2 * kGdnPend * S + kGdnPend];
    float kp[(kGdnPend + RG - 1) / RG];
#pragma unroll
    for (int j = 0; j < (kGdnPend + RG - 1) / RG; ++j) { const int i = j * RG + rg; kp[j] = i < kGdnPend ? pend[i * S + col] : 0.0f; }
    const float gam = (rg == 0) ? gamma[col] : 0.0f;
    if (rg == 0) sk[0][col] = hbuf[qk + qh * S + col];
    else if (rg == 1) sq[0][col] = hbuf[qh * S + col];
#pragma unroll
    for (int j = 0; j < (kGdnPend + RG - 1) / RG; ++j) { const int i = j * RG + rg; if (i < kGdnPend) pk[i][col] = kp[j]; }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kGdnPend; ++i) {
        if (i >= m) break;
        const float4* const k4 = reinterpret_cast<const float4*>(&pk[i][rg * RPG]);
        float4 q[RPG / 4];
#pragma unroll
        for (int r = 0; r < RPG / 4; ++r) q[r] = k4[r];
#pragma unroll
        for (int r = 0; r < RPG / 4; ++r) {
            s[4 * r] = fmaf(pg[i], s[4 * r], q[r].x * d[i]); s[4 * r + 1] = fmaf(pg[i], s[4 * r + 1], q[r].y * d[i]);
            s[4 * r + 2] = fmaf(pg[i], s[4 * r + 2], q[r].z * d[i]); s[4 * r + 3] = fmaf(pg[i], s[4 * r + 3], q[r].w * d[i]);
        }
    }
    // no room for this window's rows: the counted updates into the state now.  (The count can reach kGdnPend after the commit, one more
    // than gdn_step_lazy_kernel replays: the host settles a slot before a one-row window follows a window of this kind - GdnLazy::full.)
    const bool wb = m + T > kGdnPend;
    if (wb) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
    const int mm = wb ? 0 : m;
    for (int t = 0; t < T; ++t) {
        const int cur = t & 1, nxt = (t + 1) & 1;
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        if (t + 1 < T) {
            const float* ht_next = ht + C;
            if (rg == 0) sk[nxt][col] = ht_next[qk + qh * S + col];
            else if (rg == 1) sq[nxt][col] = ht_next[qh * S + col];
        }
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[cur][rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            o = fmaf(s[r], sq[cur][rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        if (rg == 0) {   // the row's update, uncounted until the commit keeps the row
            pend[(size_t) (mm + t) * S + col] = sk[cur][col];
            pend[(size_t) (kGdnPend + mm + t) * S + col] = delta;
            if (col == 0) pend[2 * kGdnPend * S + mm + t] = g;
        }
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            if constexpr (Q) gdn_q8_1_store(xq, (size_t) t * value_dim + head * S + col, yv);
        }
    }
    if (wb && rg == 0 && col == 0) reinterpret_cast<int*>(pend)[2 * kGdnPend * S + kGdnPend] = 0;
}

// [claude 12-25] the same step with the convolutions in front of it in one launch (gdn_conv_groups_kernel + gdn_step_lazy_multi_kernel, a launch and
// its gap a layer less): the two heads that share a k and q block each compute it.  h is not written: with the updates kept beside the state
// (pend) nothing reads it after the step.  Every output, the pending block and every settled state bitwise the two launches'.
template <bool Q>
__global__ void __launch_bounds__(S * RG) gdn_conv_step_lazy_kernel(GdnConvGroups cg, const float* __restrict__ qkv, const float* __restrict__ w, float ceps, int C, const float* __restrict__ gate,
                                                                     const float* __restrict__ beta, const float* __restrict__ z,
                                                                     const float* __restrict__ gamma, float eps, float* __restrict__ y,
                                                                     int h_k, int h_v, GdnQ81* __restrict__ xq, GdnGroups grp, GdnPendRef pr) { STRATA_KACQ();
    __shared__ __align__(16) float pk[kGdnPend][S];
    __shared__ float hk[kGdnPend][S], hq[kGdnPend][S], hv[kGdnPend][S];   // the rows' convolved k (normalised), q (normalised) and v
    __shared__ float cpart[2 * kGdnPend][S / 32];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S / 32];
    const int gi = blockIdx.y, f = grp.first[gi], T = grp.ntok[gi], head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y;
    float* __restrict__ const state = grp.state[gi];
    float* __restrict__ const pend = pr.pend[gi] + (size_t) head * kGdnPendHead;
    qkv += (size_t) f * C;
    const float* const hist = cg.hist[gi];
    gate += (size_t) f * h_v;
    beta += (size_t) f * h_v;
    z += (size_t) f * S * h_v;
    y += (size_t) f * S * h_v;
    if constexpr (Q) xq += (size_t) f * S * h_v / 32;
    const int qh = head % h_k, qk = S * h_k, value_dim = S * h_v;
    // every read first
    float* const base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
    float s[RPG];
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    float d[kGdnPend], pg[kGdnPend];
#pragma unroll
    for (int i = 0; i < kGdnPend; ++i) d[i] = pend[(kGdnPend + i) * S + col];
#pragma unroll
    for (int i = 0; i < kGdnPend; ++i) pg[i] = pend[2 * kGdnPend * S + i];
    const int m = reinterpret_cast<const int*>(pend)[2 * kGdnPend * S + kGdnPend];
    float kp[(kGdnPend + RG - 1) / RG];
#pragma unroll
    for (int j = 0; j < (kGdnPend + RG - 1) / RG; ++j) { const int i = j * RG + rg; kp[j] = i < kGdnPend ? pend[i * S + col] : 0.0f; }
    const float gam = (rg == 0) ? gamma[col] : 0.0f;
    // the convolutions of this head's three channel blocks: row j on the waves j % RG (gdn_conv_l2_body's expressions)
#pragma unroll
    for (int j0 = 0; j0 < (kGdnPend + RG - 1) / RG; ++j0) {
        const int j = j0 * RG + rg;
        if (j >= T || j >= kGdnPend) break;
        float yc[3];
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            const int c = (b == 0 ? qk + qh * S : b == 1 ? qh * S : 2 * qk + head * S) + col;
            float win[3];
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const int src = j + i;
                win[i] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
            }
            const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) j * C + c];
            float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
            yc[b] = sum / (1.0f + __expf(-sum));
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            float sq = yc[b] * yc[b];
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((col & 31) == 0) cpart[2 * j + b][col >> 5] = sq;
        }
        hk[j][col] = yc[0];
        hq[j][col] = yc[1];
        hv[j][col] = yc[2];
    }
#pragma unroll
    for (int j = 0; j < (kGdnPend + RG - 1) / RG; ++j) { const int i = j * RG + rg; if (i < kGdnPend) pk[i][col] = kp[j]; }
    __syncthreads();
#pragma unroll
    for (int j0 = 0; j0 < (kGdnPend + RG - 1) / RG; ++j0) {
        const int j = j0 * RG + rg;
        if (j >= T || j >= kGdnPend) break;
        const float* const a = cpart[2 * j];
        const float* const b = cpart[2 * j + 1];
        const float sa = a[0] + a[1] + a[2] + a[3], sb = b[0] + b[1] + b[2] + b[3];
        hk[j][col] *= rsqrtf(sa + ceps);
        hq[j][col] *= rsqrtf(sb + ceps);
    }
#pragma unroll
    for (int i = 0; i < kGdnPend; ++i) {
        if (i >= m) break;
        const float4* const k4 = reinterpret_cast<const float4*>(&pk[i][rg * RPG]);
        float4 q[RPG / 4];
#pragma unroll
        for (int r = 0; r < RPG / 4; ++r) q[r] = k4[r];
#pragma unroll
        for (int r = 0; r < RPG / 4; ++r) {
            s[4 * r] = fmaf(pg[i], s[4 * r], q[r].x * d[i]); s[4 * r + 1] = fmaf(pg[i], s[4 * r + 1], q[r].y * d[i]);
            s[4 * r + 2] = fmaf(pg[i], s[4 * r + 2], q[r].z * d[i]); s[4 * r + 3] = fmaf(pg[i], s[4 * r + 3], q[r].w * d[i]);
        }
    }
    // no room for this window's rows: the counted updates into the state now.  (The count can reach kGdnPend after the commit, one more
    // than gdn_step_lazy_kernel replays: the host settles a slot before a one-row window follows a window of this kind - GdnLazy::full.)
    const bool wb = m + T > kGdnPend;
    if (wb) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
    const int mm = wb ? 0 : m;
    for (int t = 0; t < T; ++t) {
        if (t == 0) __syncthreads();   // (the normalised rows)
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], hk[t][rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (hv[t][col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], hk[t][rg * RPG + r] * delta);
            o = fmaf(s[r], hq[t][rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        if (rg == 0) {   // the row's update, uncounted until the commit keeps the row
            pend[(size_t) (mm + t) * S + col] = hk[t][col];
            pend[(size_t) (kGdnPend + mm + t) * S + col] = delta;
            if (col == 0) pend[2 * kGdnPend * S + mm + t] = g;
        }
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            if constexpr (Q) gdn_q8_1_store(xq, (size_t) t * value_dim + head * S + col, yv);
        }
    }
    if (wb && rg == 0 && col == 0) reinterpret_cast<int*>(pend)[2 * kGdnPend * S + kGdnPend] = 0;
}

// the batch commit of such windows: every (layer, group, head)'s count goes up by the group's kept rows (blockIdx.x = layer * n + group)
__global__ void gdn_lazy_keep_kernel(GdnCommitSlots g, GdnPendRef pr, long long pend_stride, int h_v) {
    const int gi = blockIdx.x % g.n, l = blockIdx.x / g.n, head = threadIdx.x;
    const int n = *g.keep[gi];
    if (n <= 0 || head >= h_v) return;
    int* const cnt = reinterpret_cast<int*>(pr.pend[gi] + (size_t) l * pend_stride + (size_t) head * kGdnPendHead) + 2 * kGdnPend * S + kGdnPend;
    *cnt += n;
}
