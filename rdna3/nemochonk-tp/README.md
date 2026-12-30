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
ROCm 10.2: **PREFILL_RESULT**.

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
On the submitted candidate: **DECODE_RESULT**.

Short resident prefill can be measured with the engine's own benchmark mode:

```sh
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_PHASE_RESIDENT=0
build-nemochonk-tp/strata-nemochonk-pr \
  --model /path/to/MXFP4_MOE --gpus 2 --tp 2 --profile C \
  --ctx 8192 --chunk 256 --kv bf16 --mtp 0 --cuda-graph 0 --cpu-threads 32 \
  --bench --pp 1024,4096,8192 --tg 0 --repeats 1
```

For a saved numerical comparison, `tools/numerical_suite.py` runs
teacher-forced logits and optional greedy/sampled continuations against a
reference binary. It requires numpy and explicit model/reference/candidate/work
paths; see `python3 rdna3/nemochonk-tp/tools/numerical_suite.py --help`.

## Validation

VALIDATION_SECTION

## Limits

- Tested only on gfx1100 Linux/HIP with two RX 7900 XTX cards and the MXFP4_MOE
  model at TP=2. Other architectures, other quantization layouts, single-GPU
  operation and CUDA/SYCL builds are not validated here.
- This is an independent standalone target, not the default Strata server.
  Web UI, telemetry, slots, reload controls and expert heat are outside this PR.
- Chunk 256 and spill configurations are VRAM-sensitive. Long prompts need
  phase residency; other mixtures can hit HIP out of memory during load.
- Speculative decoding is opt-in and measured only with the v9 sidecar/depth-2
  configuration above. Roughly approximate prefill overrides (`F`) are not
  enabled by default because their output can vary between runs.
- Performance figures below are for the stated hardware, workload and settings.
  They are not a controlled comparison against another engine or release.

## Third-party material

Portions of the engine design and the benchmark prompt inputs are attributed in
`engine/src/nemochonk/NOTICE.md`. The prompts under `tools/fixtures/krater` are
benchmark inputs only; raw benchmark logs and development histories stay out of
this tree.
