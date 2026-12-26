# NemoChonk-Nano-95B-A7B on RDNA3 — native backend plan

Status: **Native reference backend parity-validated (M1 done); first custom HIP GEMV accelerator
implemented (M2 partial, `--hip`).** `strata-nemochonk` loads both MXFP4_MOE shards, runs the
full 40-layer model and matches llama.cpp `b13445` greedily token-for-token. `--hip` accelerates
large quantized F32/F16/Q8_0/MXFP4 matrix-vector calls on one gfx1100 GPU with a dense-matrix
VRAM cache; the rest of the graph is still CPU. **Not yet done:** fully GPU-resident optimized
kernels, tensor parallelism, and Strata HTTP-server/front-end integration. The production server
today remains upstream `llama.cpp` `b13445` (HIP, gfx1100), used as oracle and fallback.

Target artifact: `Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF`, revision
`67de8f2f33eca08afcc3a44ef1d24c83ffc647a4`, `MXFP4_MOE/` (2 shards, 53,382,742,464 bytes).
Run `python tools/nemochonk/audit.py <MXFP4_MOE dir>` to validate the contract below.
The generated summary is in [nemochonk-inventory.json](nemochonk-inventory.json).

## What the artifact actually contains

- Architecture `nemochonk`; 2 shards; 1,048 tensors; weight payload **49.698 GiB**.
- Dtypes: **MXFP4** 44.625 GiB (routed experts only), **Q8_0** 4.900 GiB (dense matrices,
  embedding and output heads), **F32** 0.174 GiB (norms, small SSM/router/HC vectors),
  **F16** (3×3 HC mix matrices).
- Embedding width 3072; vocab 262,144 (`tekken-num3` tokenizer); 3 hyper-connection streams.
- 40 trunk layers:
  - **8 attention layers** at `[3, 7, 12, 17, 22, 27, 32, 36]`: 16 Q heads × 256, one KV head
    × 256, plus a learned lightning indexer (4 heads × 128, top-k 2048).
  - **32 recurrent GDP layers**: 24 groups, state width 128, inner width 1536 (64 per group),
    conv width 4, 3 Householder updates per token, SiLU gate and output RMSNorm.
  - **28 MoE layers** `[3,4,5,7,8,9,10,12,13,14,15,17,18,19,20,22,23,24,25,27,28,29,30,32,33,34,36,37]`:
    latent down/up 768, 512 MXFP4 routed experts top-10, one shared Q8_0 expert, sigmoid
    routing with bias, weights-norm and scale 3.16, squared-ReLU FFN, Q8_0 latent/shared matrices.
  - **4 dense FFN layers** `[0, 1, 38, 39]`: Q8_0 up/down, FF 12288, squared-ReLU.
  - **8 mixer-only layers** `[2, 6, 11, 16, 21, 26, 31, 35]`: no FFN tensors at all.
- The two GGUF shards together hold all layers 0–39 (layers 32–39 are in shard 2); a loader must
  read both directories before allocating. No MTP/draft head is present in this 40-layer set; upstream llama.cpp's
  `--mtp` draft is a separate optional GGUF and is out of scope for first correctness.

## Reuse map (what is close, what is not)

| NemoChonk block | Nearest existing Strata code | Reuse expectation |
|---|---|---|
| Hyper-connection read/write/mix (3 streams) | `src/kernels/cuda/gr.cu`, `fused_gr.cu`; `dsv41` HC in `ds4_model.cu` | Same reshape/gating pattern; tiny 3×3 F16 mix. Reuse helpers or write a small dedicated kernel. |
| Recurrent GDP (DeltaNet-style, r=3) | `src/kernels/cuda/gdn.cu`, `native_gdn.cu`, `fused_gdn.cu`; same names in `dsv41` | Closest major block, but q/k/v channels are replicated r=3, decay is applied on first update, and Householder count is 3. Needs new wrapper/state layout; not a drop-in call. |
| Sparse attention + lightning indexer | Qwen QSA kernels/tests in `src/kernels/`, `dsv41` indexer, `q36_engine.cu` attention | For `n_kv <= 2048` the top-k mask is absent: initial milestone can use plain causal MQA and skip indexer. Above 2048 needs lightning-indexer scores/top-k/mask. |
| MoE router / shared expert | `src/kernels/native_router.*`, `native_expert_grouped`, `q36_engine.cu` MoE; `dsv41` top-k | Similar 512-expert/top-10/shared shape; NemoChonk uses latent 768 down/up, squared-ReLU and sigmoid with bias/scale/norm. New routing glue required. |
| MXFP4 experts | `src/dsv41/ds4_gguf.cu`, `ds4_mx_kern.inc`, `ds4_iq*` | Only existing on-GPU MXFP4 code in tree. Strong numerical-kernel reuse candidate; extraction from `dsv41` layout into generic backend is real work. |
| Q8_0 dense matmuls | `src/kernels/native_mmvq.*`, `src/qwen35/q36_engine.cu` | Reuse patterns; Q8_0 is already a first-class path. |
| Tokenizer/template/server protocol | `serve/frontend.py`, `serve/server.py` (Qwen/DeepSeek-specific), `q36_engine.cu` serve protocol | Mistral Tekken tokens and Mistral v15 `[THINK]`/`[TOOL_CALLS]` template need their own front-end integration after model math works. `llama-server` already handles these today. |

## Milestones and exit gates

**M0 — artifact contract (done).** Audit both shards, tensor names/shapes/dtypes, layer schedule,
shard extents, and save inventory. Failure exits non-zero. No engine behavior changed.
The C++ side of the same contract is now the `strata-nemochonk` executable
(`include/strata/nemochonk/model.hpp`, `src/nemochonk/nemochonk_main.cpp`), built with
`-DSTRATA_BUILD_NEMOCHONK=ON`; it mmaps the shards through `GgufModel` and prints the audit.

**M1 — CPU reference forward, one token at a time.** Loader/contract floor and numeric weight
layer are in place in `src/nemochonk/` behind `STRATA_BUILD_NEMOCHONK=OFF` CMake option.
`weights.hpp` exposes typed `TensorView`s and exact scalar row dequantizers for F32, F16, Q8_0
and MXFP4; `strata-nemochonk` reads real rows of all four encodings from both shards, and
`strata-nemochonk-weights-test` checks the reference decoders. `ops.hpp` adds scalar RMSNorm,
activations, quantized-weight GEMV, embedding rows and 3-stream HC read/write, checked by
`strata-nemochonk-ops-test`. `forward.hpp` now binds the real embedding/HC/output views and runs
token 1 embedding → 3 streams → layer 0 HC read + RMSNorm → final HC read + output norm on the
real artifact (finite outputs, printed by `strata-nemochonk`). `ffn.hpp` implements quantized
linear, dense squared-ReLU FFN, shared-expert block and output logits (checked by
`strata-nemochonk-ffn-test`). `moe.hpp` implements the full reference latent MoE
(sigmoid router, score-space bias top-k, weight norm/scale, clamped squared-ReLU experts,
routed RMSNorm, latent up, shared expert), checked by `strata-nemochonk-moe-test`.
`attention.hpp` implements the dense causal MQA path for ≤2048 keys (plain scaled dot-product,
16 query heads / 1 KV head; upstream sets RoPE type NONE and applies no q/k norm), checked by
`strata-nemochonk-attention-test`. `gdp.hpp` implements the gated delta-net state recurrence
(transposed per-head D×D state, r-step log decay, beta residual update, last-step query readout),
checked by `strata-nemochonk-gdp-test`. `gdp_forward_layer` now packs q/k/v projections into
the expanded layout, runs causal conv state + SiLU, L2-normalizes q/k, expands first-step decay
and per-step beta, applies the recurrence, per-head gate × RMSNorm × ssm_norm and `wo`.
`forward_token` binds every real per-layer GDP/attention/dense/MoE view, advances persistent
KV + recurrent states, runs all 40 layers with HC updates, final read and output logits, and
greedy-generates from raw token IDs.

M1 result (met on greedy-token gate): oracle `llama-server` on 8090, same `/completion` token
prompt, temperature 0 / top_k 1:
- prompt `[1]` (BOS), 2 new tokens: native `1035 1032` = oracle `1035 1032`.
- prompt `[1, 21424]` (BOS + "Hello"), 3 new tokens: native `1266 48075 1376` = oracle
  `1266 48075 1376` ("\n\nReady to"). Native scalar time ~15 s/token first run.

Full top-k logprob distance and a longer 8-token gate remain future work; the token-exact
multi-token match is the runnable native correctness/smoke test.

**M2 — HIP bring-up (partial, first accelerator working).** `src/nemochonk/hip_matvec.cpp`
implements custom gfx1100 HIP GEMV kernels for F32/F16/Q8_0/MXFP4 (one 64-lane wavefront per row,
4 waves/block, shared-memory reduction). `--hip` installs the hook only for large GEMVs
(`rows*cols >= 262144`); RMSNorm, activations, conv/GDP recurrence, attention math, routing,
softmax, HC updates and all data movement between ops still run on the CPU. Single GPU (device 0)
only. Non-MXFP4 full matrices (about 5.1 GiB) are cached in VRAM on first use (7 GiB budget);
routed MXFP4 expert slices are still streamed from mmap per call through one reusable scratch
buffer. The CPU path remains default and unchanged.

Second stage (same file): fused routed-expert kernels. For each selected expert, up-projection +
clamped squared-ReLU + down-projection + router-weighted accumulate run on GPU without returning
the intermediate `hidden[4096]` to CPU. Also added a persistent VRAM cache for routed MXFP4
expert slices (up and down separately, budget 14 GiB) alongside the dense cache.

Measured on the server with llama.cpp stopped (gfx1100, 1 GPU, prompt `[1,21424]`, `--hip`,
`STRATA_NEMOCHONK_HIP_PROFILE=1`):
- parity: `1266 48075 1376` on the short run, and the 24-output greedy sequence started with
  the earlier oracle-matching tokens; exact match to oracle/M1 on checked short prompt.
- 4 forwards (2 prompt + 2 generated): 2.60 s uncached -> **2.19 s** cached dense -> **2.04 s**
  with fused MoE (before expert-slice cache), vs 30.55 s scalar CPU baseline (rough comparison).
- 9 forwards: 3.38 s dense-cache only -> 3.13 s fused MoE -> **3.02 s** with expert cache.
  Profile: dense-cache cold fill ~0.66 s, fused MoE 0.98 s, expert cache 2264 hits / 2776 misses,
  4.32 GiB expert slices cached.
- **24 generated tokens / 26 forwards: 5.61 s total (~4.6 tok/s including cold cache fill).**
  Profile: dense cold fill 0.665 s, x_h2d 0.300 s, kernel+y wait 0.484 s, fused MoE 1.783 s;
  expert cache 9182 hits / 4818 misses (7.50 GiB cached). Remaining ~2.4 s is CPU-side scalar
  graph work (GDP recurrence, attention math, routing, norms, HC updates, softmax, etc.).
Third stage: GDP CPU cleanup. Conv weights are dequantized once per layer into a persistent F32
cache; GDP recurrence heads, conv channels and q/k L2 packing run in parallel with OpenMP.
Measured fixed prompt `[1,21424]`, 32 new tokens / 34 forwards, `--hip`:
- **5.87 s total (~0.173 s/token, ~5.8 tok/s including cold cache fill)**, profile: matvec
  11253 calls, x_h2d 0.404 s, launch 0.028 s, kernel+y wait 0.641 s, fused MoE 2.361 s,
  expert cache 12540 hits / 5940 misses (9.24 GiB cached); dense cold fill 0.691 s.
- llama.cpp `b13445` same prompt: prompt 27-29 ms, 32 predicted tokens in ~583 ms, **~53.2 tok/s**
  generation (3 runs). Native still ~10x slower.

Fourth stage: routed-expert cache uses 128 MiB VRAM slabs (no per-slice hipMalloc) and a pinned
host staging buffer; missing slices for a MoE layer are packed on CPU and transferred in one
`hipMemcpyAsync` on the default stream. Same 32-output/34-forward run, two trials:
**5.20-5.21 s (~6.5 tok/s including cold fill)**; fused MoE 2.36 s -> **1.83-1.88 s**, token
sequence unchanged. A 32-lane GEMV occupancy experiment was also tried and reverted (no gain).

Fifth stage: batched dense projections (`g_matvec_batch_accel`). GDP layer Q/K/V/gate projections
share one x upload and one combined output download; attention Q/K/V similarly; MoE router +
latent_down share routed input. Same 32-output/34-forward run: **4.69-4.94 s (~6.8 tok/s
including cold fill)** across two trials, token sequence unchanged. Pinned dense x/y staging was
also tried and reverted (regression). Profile of non-batched dense calls dropped to
weights+sched 0.31-0.36 s, x_h2d 0.22 s, kernel+y 0.28 s; fused MoE 1.78-1.81 s.
Sixth stage: added `ssm_alpha` and `ssm_beta` to the GDP six-way projection batch (they previously
ran on CPU via small-matvec fallback). Same benchmark: **4.12-4.15 s (~7.8 tok/s including cold
fill)** across two trials, token sequence unchanged; non-batched profile x_h2d dropped to ~0.125 s.

Seventh stage: OpenMP thread tuning. Default 64 logical CPUs oversubscribed the 24 GDP heads;
`OMP_NUM_THREADS=24` measured 3.77 s (vs 4.12 s default; 16 threads 4.07, 32 threads 3.81, 8 threads
4.12). The native executable now defaults to 24 OpenMP threads when `OMP_NUM_THREADS` is unset
(override kept); baked default measured 3.95 s on the same 32-output run, tokens unchanged.
A second 32-lane expert-up occupancy variant was tried and reverted (no gain).

Eighth stage: raised routed-expert cache budget 14 -> 16 GiB (dense cache ~5.1 GiB still fits
GPU 0's 23.98 GiB with headroom). 64-output run unchanged ~5.78 s (13.34 GiB cached); longer
**128-output / 130-forward run: 8.50 s total (~15.3 tok/s including cold fill)**, 15.52 GiB
cached, expert cache 61,934 hits / 10,306 misses; fused MoE 3.347 s, dense non-batched waits
0.87 s. Warm second half still ~60 ms/token (~16-17 tok/s), so cache size no longer the main gap.
Goal active: beat llama.cpp generation speed with native Strata HIP and leave native server on
8090; llama.cpp is stopped and must not be restored at finish. Remaining M2: move CPU graph ops
to GPU, batch/fuse matvec calls to cut synchronization, use GPU1/VRAM capacity for weights,
overlap expert transfers, then add native tokenizer/HTTP serving.

**M3 — serving path.** Add tokenizer/template support for Mistral Tekken and a Strata engine
protocol (`READY/GEN/T/DONE/STOP/PP`) or a documented adapter. Start with single request,
text-only; reasoning effort `low/high/max`; no vision, no MTP. Exit gate: `/v1/chat/completions`
through Strata returns identical greedy text to the oracle for short prompts.

**M4 — long context and speed.** Lightning indexer fast path above 2048 keys, KV/recurrent state
cache and growth, prompt chunk batching, fused kernels, two-GPU tensor parallel, optional MTP
draft. Only after M3; each needs parity tests and measurements.

## Risks / non-goals

- This is not a Qwen variant. Shared GDN/MoE/MXFP4 machinery reduces work, but every block's
  dimensions, gating and state layout must match NemoChonk exactly.
- `MXFP4` kernel extraction from `dsv41` is the largest single lever; if extraction slips,
  fallback for M2 is dequantize-to-F16/CPU expert path, slower but still native.
- The 53.38 GB set exceeds usable 48 GB VRAM on 2×RX 7900 XTX. Upstream `llama.cpp` auto-fit
  already offloads some tensors to CPU. Native engine must support partial offload or CPU lane
  before it can serve on this host; full-VRAM-only is out of scope.
- No vision tower or MTP draft exists in the downloaded GGUF; neither is required for first text
  support. Do not claim them in configs.
- The uncommitted DeepSeek edits in `src-next` are on another branch/worktree and are not touched
  by `feat/nemochonk`.
