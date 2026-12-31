# NemoChonk TP=2 HIP engine for gfx1100

This directory contains a standalone, opt-in HIP engine for
`NemoChonk-Nano-95B-A7B` in `MXFP4_MOE` format on two AMD RDNA3 GPUs. It lives
beside the default Strata build and adds no changes to the existing Qwen or
DeepSeek targets.

The tested configuration is two Radeon RX 7900 XTX cards (gfx1100, 24 GiB each)
with ROCm/HIP 10.2/7.17 on Linux. The model needs about 24 GiB per card for the
resident and phase-staged profiles below. A compatible external MTP head is
optional and is not embedded in the MXFP4 pack.

## Build

```sh
cmake -G Ninja -S rdna3/nemochonk-tp/engine/src/nemochonk/hip \
  -B build-nemochonk-tp \
  -DCMAKE_BUILD_TYPE=Release -DNC_HIP_ARCH="gfx1100" \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DBUILD_TESTING=ON
cmake --build build-nemochonk-tp -j 16
export LD_LIBRARY_PATH=/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
ctest --test-dir build-nemochonk-tp --output-on-failure
```

The executable is `build-nemochonk-tp/strata-nemochonk-pr`. The suite contains 18
tests, including 13 that execute GPU code.

## What it provides

- TP=2 sharding with mapped-host all-reduce and producer-fused reductions.
- Packed INT4/Q4 dense projections, gfx1100 WMMA prefill, async MoE routing and
  fused activation preparation.
- Routed MXFP4 experts resident in VRAM or explicitly spilled and staged during
  phase-resident operation; fused FP32 GDP WY prefill with reused workspace.
- Overlapped shared-FFN reductions and optional overlapped TP2 prefill
  reductions (`STRATA_NC_TP_PREFILL_OVERLAP=1`).
- EAGLE-3/MTP speculative decoding with exact sampled verification, optional
  draft segment graphs and optional verify-MoE graph replay. The MTP layer
  stays resident when trunk experts spill.
- The Strata `--serve` stdin/stdout protocol, standalone HTTP OpenAI-compatible
  mode, and CLI prompt/chat/benchmark modes. The shared web UI and telemetry are
  supplied by the ordinary Strata server, not by this engine.

## Run

> **Checked by the maintainers (2026-12-31, 2x RX 7900 XTX 24 GiB):** the spilled setting
> (`STRATA_NC_TP_SPILL=32`, `STRATA_NC_TP_SPILL_STAGE=16`, `STRATA_NC_SPILL_DECODE_RING=1`, chunk 192,
> profile C, no MTP) passed chat, a 32K-token prompt and the server in `tools/nemochonk`. The resident setting
> below ran out of VRAM while loading, and phase residency failed on the first decode
> (`phase pool hipMemSetAccess(ext) failed: invalid argument`). This engine is a community contribution and is
> not part of the Qwen4 / Flash-Next release tests.

Measure a short resident request (profile C, chunk 256, no expert spill):

```sh
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_PHASE_RESIDENT=0
build-nemochonk-tp/strata-nemochonk-pr \
  --model /path/to/MXFP4_MOE --gpus 2 --tp 2 --profile C \
  --ctx 8192 --chunk 256 --kv bf16 --mtp 0 --cuda-graph 0 --cpu-threads 32 \
  --host 127.0.0.1 --port 8095
```

Chunk 256 leaves little free VRAM. Use `--chunk 128` if another GPU job uses
memory or loading fails.

For long prompts, enable phase residency (chunk 8192, spill 46, stage 16):

```sh
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_TP_SPILL=46 STRATA_NC_TP_SPILL_STAGE=16
export STRATA_NC_SPILL_DECODE_RING=1 STRATA_NC_TP_PHASE_RESIDENT=1
export STRATA_NC_TP_PHASE_POLICY=krater STRATA_NC_TP_FAST_RELOAD=1
export STRATA_NC_GPU_PLAN=1 STRATA_NC_TP_PREFILL_OVERLAP=1
build-nemochonk-tp/strata-nemochonk-pr \
  --model /path/to/MXFP4_MOE --gpus 2 --tp 2 --profile C \
  --ctx 32768 --chunk 8192 --kv bf16 --mtp 0 --cuda-graph 0 --cpu-threads 32 \
  --expert-profile rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed \
  --reasoning high --host 127.0.0.1 --port 8095
```

`--expert-profile` is optional. The packaged profile is the hot-expert ordering
used for the measurements below; `off` or `auto` select another placement.

For speculative decoding, pass a compatible EAGLE-3 GGUF and the opt-in fast
settings (`d2` depth, spill 32):

```sh
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_TP_SPILL=32 STRATA_NC_TP_SPILL_STAGE=16
export STRATA_NC_SPILL_DECODE_RING=1 STRATA_NC_EAGLE3=1
export STRATA_NC_VERIFY_DIRECT=1 STRATA_NC_DRAFT_TP=3
export STRATA_NC_FUSED_AR_VERIFY=1 STRATA_NC_LOGIT_SCREEN=1
export STRATA_NC_VERIFY_SHORTCUT=1 STRATA_NC_AR_VECTOR_READ=1
export STRATA_NC_DRAFT_SEG_GRAPH=1 STRATA_NC_VERIFY_MOE_GRAPH=1
export STRATA_NC_DRAFT_MAPPED_RESULT=1
build-nemochonk-tp/strata-nemochonk-pr \
  --model /path/to/MXFP4_MOE --gpus 2 --tp 2 --profile C \
  --ctx 8192 --chunk 192 --kv bf16 --cpu-threads 32 --expert-profile \
  rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed \
  --mtp 1 --mtp-gguf /path/to/mtp-eagle3.gguf --mtp-depth 2 \
  --mtp-adaptive 0 --mtp-sample 1 --host 127.0.0.1 --port 8095
```

The benchmarked head was the Krater EAGLE-3 v9 sidecar
`Mistral-5-Nano-Preview-MXFP4.basalt.mtp`. Other heads and longer speculative
windows are untested here. The graph replay and mapped-result options are
opt-in and fall back to eager execution when a graph cannot be captured.

## Reproducible benchmarks

`tools/benchmark.py` needs Python 3 and a host C++ compiler for its CPU-only
tokenizer helper. Model weights and the optional MTP head are supplied by the
caller. Every run writes its exact command, binary hash, settings and outputs to
a new directory; keep raw results outside Git.

Long prefill and strict retrieval, 24,287-token prompt:

```sh
python3 rdna3/nemochonk-tp/tools/benchmark.py prefill \
  --binary build-nemochonk-tp/strata-nemochonk-pr \
  --model /path/to/MXFP4_MOE --out /tmp/nc-prefill
```

`prefill` uses the phase-resident settings above, including overlapped prefill
by default. Override any setting with `--env KEY=VALUE`; the Hamburg prompt
expects the final answer `34236`. On the submitted candidate on 2x RX 7900 XTX,
ROCm 10.2: **5,029.25 tok/s** prefill on 24,287 tokens, strict final answer
`34236`, prefill-to-decode transition 113.471 ms.

Six-write speculative decode, three seeds, 400 tokens per request:

```sh
python3 rdna3/nemochonk-tp/tools/benchmark.py decode \
  --binary build-nemochonk-tp/strata-nemochonk-pr \
  --model /path/to/MXFP4_MOE --mtp-gguf /path/to/mtp-eagle3.gguf \
  --out /tmp/nc-decode --round-timing
```

`decode` renders the six short prompts with the engine's own tokenizer, runs a
persistent `--serve` process, and reports engine decode time, accepted/drafted
counters and per-task totals. It uses the opt-in fast settings listed above.
Compare a fixed schedule with a saved run using `--compare /path/to/reference-run`.
On the submitted candidate: 18/18 measured requests completed, totaling **7,182
tokens in 32,321.54 ms = 222.20 tok/s**, with **3,441 / 7,508** accepted/drafted.
The three seed totals were 224.82, 226.29 and 215.80 tok/s. A second run with
`--compare` matched **18/18 responses and acceptance counters** and measured
223.76 tok/s. These are two runs, not a controlled head-to-head comparison.

Short resident prefill can be measured with the engine's own benchmark mode:

```sh
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_SPILL_STAGE=20 STRATA_NC_TP_PHASE_RESIDENT=0
export STRATA_NC_ENABLE_SPILL_STATS=0 STRATA_NC_Q4_WMMA_DECODE=0
unset STRATA_NC_W2_WARP_PRIVATE STRATA_NC_W2_SLICED STRATA_NC_PREFILL_W2_PARTIALS \
  STRATA_NC_Q4_MT STRATA_NC_Q4_W8 STRATA_NC_W1_WARP_PRIVATE STRATA_NC_GDP_W8 \
  STRATA_NC_GDP_SCAN STRATA_NC_GDP_WY_MIN_T STRATA_NC_ATTN_HILO \
  STRATA_NC_PREFILL_KERNEL STRATA_NC_GPU_PLAN
build-nemochonk-tp/strata-nemochonk-pr \
  --model /path/to/MXFP4_MOE --gen 1 --gpus 2 --tp 2 --ctx 8192 --chunk 256 \
  --kv bf16 --profile C --mtp 0 --cuda-graph 0 --cpu-threads 32 --reasoning low \
  --expert-profile rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed \
  --bench --pp 1024,4096,8192 --tg 0 --repeats 1
```

On the submitted candidate the three rows were **2,836.63 / 2,944.14 / 2,910.61
tok/s** for 1,024 / 4,096 / 8,192 prompt tokens.

For a saved numerical comparison, `tools/numerical_suite.py` runs
teacher-forced logits and optional greedy/sampled continuations against a
reference binary. It requires numpy and explicit model/reference/candidate/work
paths; see `python3 rdna3/nemochonk-tp/tools/numerical_suite.py --help`.

## Validation

Measured on 2x Radeon RX 7900 XTX (gfx1100, 24 GiB), Threadripper 3970X, 125 GiB
host RAM, ROCm/HIP 10.2/7.17, Release build with `NC_HIP_ARCH=gfx1100`, and the
NemoChonk Nano 95B A7B MXFP4_MOE model. The candidate tree commit is `ebf1e2c9`
(engine and tools); the following commit only inserts these measured results
into this README.

| Check | Result |
|---|---|
| CMake/Ninja build | Passed; executable SHA-256 `59640817ee8783f5657448d26e9054b1d82efb320602ad209bad70d566dc87f7`. |
| `ctest --output-on-failure` | Passed **18/18**, including 13 GPU tests. |
| `numerical_suite.py`, saved reference binary, 890 teacher-forced positions | Passed; top-1 agreement **1.0**, symmetric KL **0**, absolute error **0** at every position. |
| Long Hamburg prefill | **5,029.25 tok/s**, 24,287 tokens, strict `34236`, transition 113.471 ms. |
| Speculative `d2` decode | **18/18** valid requests; run 1: 7,182 tokens in 32,321.54 ms = **222.20 tok/s**; run 2 (`--compare`): **223.76 tok/s**, all 18 responses and acceptance counters matched; accepted/drafted 3,441/7,508. |
| Short resident prefill | **2,836.63 / 2,944.14 / 2,910.61 tok/s** at 1K / 4K / 8K. |

The numerical reference was built from the saved engine state before this
submission; the comparison ran with the same settings on both binaries. Decode
tokens are counted as generated tokens after the first and timed by the engine's
decode interval; acceptance counters come from `DONE`/`STATS`. Single fresh
measurements are shown; retest on your own machine before relying on a number.

Failed: none observed in the final checks above. Not run: CUDA/SYCL builds, other
AMD architectures, single-GPU operation, Windows, image input, tool calling, or
MTP heads/depths other than the v9 sidecar with depth 2. The shared web UI and
telemetry checks belong to the separate server integration.

## Limits

- Tested only on gfx1100 Linux/HIP with two RX 7900 XTX cards and the MXFP4_MOE
  model at TP=2. Other architectures, other quantization layouts, single-GPU
  operation and CUDA/SYCL builds are not validated here.
- This is an independent standalone target, not the default Strata server.
  Web UI, telemetry, slots, reload controls and expert heat are outside this PR.
- Chunk 256 and spill configurations are VRAM-sensitive. Long prompts need
  phase residency; other mixtures can hit HIP out of memory during load.
- Speculative decoding is opt-in and measured only with the v9 sidecar/depth-2
  configuration above. Approximate prefill overrides (`F`) are not enabled by
  default because their output can vary between runs.
- Performance figures above are for the stated hardware, workload and settings.
  They are not a controlled comparison against another engine or release.

## Third-party material

Portions of the engine design and the benchmark prompt inputs are attributed in
`engine/src/nemochonk/NOTICE.md`. The prompts under `tools/fixtures/krater` are
benchmark inputs only; raw benchmark logs and development histories stay out of
this tree.
