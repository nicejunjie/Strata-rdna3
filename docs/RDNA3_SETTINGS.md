# Settings behind the RDNA3 fork's measurements

Engine command lines and environment of production on **2026-12-01** (one or two RX 7900 XTX, gfx1100, Ryzen 9
9950X3D2, 128 GB RAM), the setups of the README's charts and table. `<pack dir>` is the model's expert pack (`setup.py`
builds it), `<model dir>` the GGUF shards, `<mtp dir>` the MTP draft head; relative paths are inside this repository.
With two GPUs both are visible (`HIP_VISIBLE_DEVICES=1,0` here: the first one listed is CUDA0), with one GPU only the
second card (`HIP_VISIBLE_DEVICES=1`). Production runs with `--conversation-cache-mib 8192`; the measurements used
`--conversation-cache-mib 0` (no prompt cache), everything else as below.

**What the engine sets by itself.** The environment below is short because on gfx1100 the engine applies its table of
measured switches at start and prints it: 67 switches on a tensor-parallel pair, 36 on one card (`strata: gfx1100
(...): N tuned switches on by default`). A switch set in the environment wins; `STRATA_GFX1100_DEFAULTS=0` turns the
table off. The two-GPU prompt-path thresholds come from the planner table (`--planner`, rows printed under each
setup): `TP_PREFILL_CHUNK` and `DP_PIPE_CHUNK` are derived from those rows by the engine and the deal budget
`TP_DEAL_BUDGET` is computed at load (b\* = 5,464 UD-Q4_K_XL, 8,643 IQ3_S, 7,188 UD-IQ4_XS on these cards). On one GPU
`--planner` names a cost model fitted to a profile measured on this host (a 40-line file of measured transfer and
compute rates, not portable); it sets where the CPU stops sharing a prompt's experts: 4,609 (IQ3_S), 6,145 (UD-IQ4_XS)
and 8,705 (UD-Q4_K_XL) tokens here.

**Engines.** 2 GPUs: `main` (since 2026-12-01 it carries the TP prompt-read scheduling, the compact TP loan, the
derived IQ3_S `DP_PIPE_CHUNK`, the TP-pair defaults `STRATA_PF_FUSED_KQ=1` and `STRATA_PREFILL_CPU_SHARE=auto`, the
load-time deal budget b\*, and the MMQ tile cap 32 on a TP pair with an IQ pack). 1 GPU: `main` too (since 2026-12-02 it carries
the one-card cost-model planner with its crash and exit fixes; `--planner` takes the one-card profile).

**On `main` today**, to get the same paths and thresholds:
- 2 GPUs: nothing to add; use the two-card planner tables (`--planner`, rows below) and the engine's defaults.
- 1 GPU: `--planner` with a profile measured on your own host (the cost model then sets the CPU-share limit; 4609 /
  6145 / 8705 are this host's). Without a profile, drop `--planner` and set `STRATA_PREFILL_CPU_SHARE_MAX` to a limit.

UD-Q4_K_XL on 2 GPUs: the sweep of 2026-12-01 ran with the engine's `STRATA_PREFILL_CPU_SHARE=auto`. An intermittent
slow first request at a new prompt size was traced the same day to the kernel's proactive memory compaction (fixed on
the host with `vm.compaction_proactiveness=0`), not to auto; production stays on auto after a re-gate.

Sampling defaults (the server's, for fields a request leaves out): temperature 0.6, top_p 0.95, top_k 20 and
presence_penalty 0 - also the fork's model-card default for Qwen3.8-Flash-Next since 2026-11-02 (upstream: 1.5 with
thinking off). Measured on IQ3_S 2 GPUs: 16K code decode 177.2 tok/s at 0 vs 157.1 at 1.5 (2.88 vs 2.54 tokens a window),
English 144.8 vs 147.3 (noise); qeval2 40/40, tools 24/24 and 0 loops in 40 long replies at both. Table: rdna3/README.md.

`GPU_MAX_HW_QUEUES` (8 with 2 GPUs, 6 with 1 GPU) and idle power: gfx1100 gives a process 8 compute queue slots a
card (`/sys/class/kfd/kfd/topology/nodes/<n>/properties`: `num_cp_queues 8`), and HIP opens `GPU_MAX_HW_QUEUES` queues
per priority level plus one 4 KB runtime queue. 8 is therefore 9 queues a card: the kernel's scheduler (MES) time-slices
them forever and **both cards stay at 100% busy, full clock, ~90-100 W while the server is idle** (no kernel runs; a
rocprofv3 trace of 40 idle seconds is empty). 7, 6 or the default (4) fit and idle at ~5 W, but on 2 GPUs they cost
the tensor-parallel prompt path 27-31% at 8K (IQ3_S, UD-IQ4_XS; at 7 the prompt's exchange stream shares a card's
compute queue) and UD-IQ4_XS 1K prompts 4%, and even a stream plan that keeps the prompt path at 7 decodes 2-5% slower,
so these settings keep 8. Since 2026-11-07 the engine fixes the idle power itself (`src/core/kfdq.cpp`): the 4 KB queue
is ROCr's utility queue, and after 2 s without any submission the engine deactivates it through KFD (the card then holds
8 queues and idles); the next submission reactivates it within 2 ms. Idle 98 + 91 W -> 5 + 13 W, prefill and ms/window
equal at 1K-128K (IQ3_S, UD-IQ4_XS, Q4_K_M). It only acts on a card holding more than 8 queues;
`STRATA_KFDQ=0` turns it off, `STRATA_KFDQ_LOG=1` logs it. 1 GPU: 6 (7 queues) is idle-clean anyway.

Verify-window launches and the AQL ring (#12, 2026-12-04): a decode window is one HIP graph (1,000-2,800 nodes) that waits
on host doorbells served by the engine's own thread, and `hipGraphLaunch` blocks once the graph's packets exceed the AQL
ring (`ROC_AQL_QUEUE_SIZE`, 16384 packets on Linux; far fewer on Windows). The engine therefore launches a window on a
persistent launcher thread when it does not fit (on Windows always for one card, never for a tensor-parallel pair - #25:
both cards on launcher threads deadlocked there, inline did not; on Linux when nodes x 2 + 256 > the ring) and inline
otherwise, so the Linux default path is unchanged. A stall report names each card's launch as inline, submitted or still
pending on the launcher thread. `STRATA_VERIFY_ASYNC_LAUNCH=1` forces the launcher thread, `0` the
inline launch. When the ring can fill (`ROC_AQL_QUEUE_SIZE` below 16384, or the forced thread) 9 queues on 8 slots let the
firmware unmap a queue that holds runnable work while the other card spins in the tensor-parallel exchange for it, and
both cards wait for good (2 GPUs, ring 1024: 3 of 3 windows stalled at 8 queues, 0 of 3 at 7). In that case only, the
engine lowers `GPU_MAX_HW_QUEUES` to the card's slots minus one before HIP starts and prints one line saying so; at the
default ring the 8 queues stay (7 costs the prompt as above). Measured on 2 x XTX, Q4: ring 1024 stalled 1 GPU 4 of 4
before, 0 of 7 after; default-ring decode, prefill and output text equal to the previous release (6 runs an arm).
The 8 slots are per card, not per process: when another process (a GPU vision server, a second engine) also holds
queues on the card and the total read from KFD's sysfs is over 8, the idle engine parks all of its queues there.
Cost: the first request after an idle period starts 4-10 ms later (waking the card; an idle card without parking
already adds 11-20 ms); decode and prefill speed are unchanged.
Measurements: the aibox notes of 2026-11-03 (hwq-20261103) and 2026-11-07 (kfdq-20261107).

## IQ3_S (GSQ-RCO), 2 GPUs

```
STRATA_HIPBLASLT_TUNING=tools/hip/gfx1100-hipblaslt-100200.txt
STRATA_RDNA_MMVQ_WAVE=3
STRATA_PEER_TRANSPORT=host
STRATA_HIP_WMMA=1
STRATA_SELECT_WMMA=1
STRATA_UNBUFFERED_LOAD=1
GPU_MAX_HW_QUEUES=8
strata \
  --serve \
  --pack <pack dir> \
  --native <model dir>/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --expert-profile data/expert-profile.bin \
  --prefill auto \
  --spec 4 \
  --spec-min-p 0.5 \
  --mtp <mtp dir> \
  --max-context 262144 \
  --kv int8 \
  --ple-io direct \
  --stats \
  --vision \
  --pool-workers 8 \
  --expert-cache auto \
  --ple-row-cache 1048576 \
  --conversation-cache-slots 8 \
  --mtp-draft-vocab rdna3/draft_vocab_zh60k.bin \
  --kv-resident 32768 \
  --mtp-q4 all \
  --mtp-window 4096 \
  --pcie-frac 0 \
  --vram-reserve-mib 512 \
  --tensor-parallel 2 \
  --adapt-every 1 \
  --adapt-swaps 48 \
  --planner <planner table> \
  --conversation-cache-mib 8192 \
  --layer-split 24
```

Planner table (`<planner table>`, the file holds only these rows):

```
row2 STRATA_TP_PREFILL_MIN 2305
row2 STRATA_TP_PREFILL_MAX 17408
row2 STRATA_PREFILL_AUTO_MAX 32768
row2 STRATA_FUSED_ROUTED_MAX 1152
row2 STRATA_REFILL_HEAD 2688
row2 STRATA_REFILL_HEAD_MIN 131072
row2 STRATA_REFILL_HEAD_TP_KEEP 900
row2 STRATA_REFILL_HEAD_BIG 1088
row2 STRATA_REFILL_HEAD_BIG_CHUNK 30720
```

## IQ3_S (GSQ-RCO), 1 GPU

```
STRATA_HIPBLASLT_TUNING=tools/hip/gfx1100-hipblaslt-100200.txt
STRATA_RDNA_MMVQ_WAVE=3
STRATA_PEER_TRANSPORT=host
STRATA_HIP_WMMA=1
STRATA_SELECT_WMMA=1
STRATA_UNBUFFERED_LOAD=1
STRATA_PREFILL_MMQ_TILE_ROWS=32
GPU_MAX_HW_QUEUES=6
STRATA_PREFILL_RING=192
strata \
  --serve \
  --pack <pack dir> \
  --native <model dir>/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --expert-profile data/expert-profile.bin \
  --prefill auto \
  --spec 4 \
  --spec-min-p 0.5 \
  --mtp <mtp dir> \
  --max-context 262144 \
  --kv int8 \
  --ple-io direct \
  --stats \
  --vision \
  --expert-cache auto \
  --ple-row-cache 1048576 \
  --conversation-cache-slots 8 \
  --mtp-draft-vocab rdna3/draft_vocab_zh60k.bin \
  --kv-resident 32768 \
  --pcie-frac 0 \
  --vram-reserve-mib 512 \
  --pool-workers 12 \
  --mtp-q4 all \
  --mtp-window 4096 \
  --adapt-every 1 \
  --adapt-swaps 32 \
  --planner <host planner file> \
  --conversation-cache-mib 8192
```

## Unsloth UD-IQ4_XS, 2 GPUs

```
STRATA_HIPBLASLT_TUNING=tools/hip/gfx1100-hipblaslt-100200.txt
STRATA_RDNA_MMVQ_WAVE=3
STRATA_PEER_TRANSPORT=host
STRATA_HIP_WMMA=1
STRATA_SELECT_WMMA=1
STRATA_UNBUFFERED_LOAD=1
STRATA_PREFILL_MMQ_TILE_ROWS=64
GPU_MAX_HW_QUEUES=8
strata \
  --serve \
  --pack <pack dir> \
  --native <model dir>/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf \
  --expert-profile data/expert-profile.bin \
  --prefill auto \
  --spec 4 \
  --spec-min-p 0.5 \
  --mtp <mtp dir> \
  --max-context 262144 \
  --kv int8 \
  --ple-io direct \
  --stats \
  --vision \
  --pool-workers 8 \
  --expert-cache auto \
  --ple-row-cache 1048576 \
  --conversation-cache-slots 8 \
  --mtp-draft-vocab rdna3/draft_vocab_zh60k.bin \
  --kv-resident 32768 \
  --mtp-q4 all \
  --mtp-window 4096 \
  --pcie-frac 0 \
  --vram-reserve-mib 512 \
  --tensor-parallel 2 \
  --adapt-every 1 \
  --adapt-swaps 48 \
  --planner <planner table> \
  --conversation-cache-mib 8192 \
  --layer-split 24
```

Planner table (`<planner table>`, the file holds only these rows):

```
row2 STRATA_TP_PREFILL_MIN 4609
row2 STRATA_TP_PREFILL_MAX 22016
row2 STRATA_DP_MIN 11000
row2 STRATA_PREFILL_AUTO_MAX 32768
row2 STRATA_REFILL_HEAD 1344
row2 STRATA_REFILL_HEAD_MIN 49152
row2 STRATA_REFILL_HEAD2 2688
row2 STRATA_REFILL_HEAD2_MIN 245760
row2 STRATA_REFILL_HEAD_TP_KEEP 800
```

## Unsloth UD-IQ4_XS, 1 GPU

```
STRATA_HIPBLASLT_TUNING=tools/hip/gfx1100-hipblaslt-100200.txt
STRATA_RDNA_MMVQ_WAVE=3
STRATA_PEER_TRANSPORT=host
STRATA_HIP_WMMA=1
STRATA_SELECT_WMMA=1
STRATA_UNBUFFERED_LOAD=1
STRATA_PREFILL_MMQ_TILE_ROWS=64
GPU_MAX_HW_QUEUES=6
STRATA_PREFILL_RING=192
STRATA_PF_FUSED_KQ=1
strata \
  --serve \
  --pack <pack dir> \
  --native <model dir>/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf \
  --expert-profile data/expert-profile.bin \
  --prefill auto \
  --spec 4 \
  --spec-min-p 0.5 \
  --mtp <mtp dir> \
  --max-context 262144 \
  --kv int8 \
  --ple-io direct \
  --stats \
  --vision \
  --expert-cache auto \
  --ple-row-cache 1048576 \
  --conversation-cache-slots 8 \
  --mtp-draft-vocab rdna3/draft_vocab_zh60k.bin \
  --kv-resident 32768 \
  --pcie-frac 0 \
  --vram-reserve-mib 512 \
  --pool-workers 12 \
  --mtp-q4 all \
  --mtp-window 4096 \
  --adapt-every 1 \
  --adapt-swaps 32 \
  --planner <host planner file> \
  --conversation-cache-mib 8192
```

## Unsloth UD-Q4_K_XL, 2 GPUs

```
STRATA_HIPBLASLT_TUNING=tools/hip/gfx1100-hipblaslt-100200.txt
STRATA_RDNA_MMVQ_WAVE=3
STRATA_PEER_TRANSPORT=host
STRATA_HIP_WMMA=1
STRATA_SELECT_WMMA=1
STRATA_UNBUFFERED_LOAD=1
GPU_MAX_HW_QUEUES=8
strata \
  --serve \
  --pack <pack dir> \
  --native <model dir>/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --expert-profile data/expert-profile.bin \
  --prefill auto \
  --spec 4 \
  --spec-min-p 0.5 \
  --mtp <mtp dir> \
  --max-context 262144 \
  --kv int8 \
  --ple-io direct \
  --stats \
  --pool-workers 8 \
  --expert-cache auto \
  --pcie-frac 0 \
  --vision \
  --ple-row-cache 1048576 \
  --conversation-cache-slots 8 \
  --mtp-draft-vocab rdna3/draft_vocab_zh60k.bin \
  --kv-resident 32768 \
  --mtp-q4 all \
  --mtp-window 4096 \
  --vram-reserve-mib 576 \
  --tensor-parallel 2 \
  --adapt-every 1 \
  --adapt-swaps 48 \
  --vram-reserve-later-mib 640 \
  --planner <planner table> \
  --conversation-cache-mib 8192 \
  --layer-split 24
```

Planner table (`<planner table>`, the file holds only these rows):

```
row2 STRATA_TP_PREFILL_MIN 7680
row2 STRATA_TP_PREFILL_MAX 28672
row2 STRATA_DP_MIN 18000
row2 STRATA_PREFILL_AUTO_MAX 40960
row2 STRATA_FUSED_ROUTED_MAX 3072
row2 STRATA_REFILL_HEAD 1344
row2 STRATA_REFILL_HEAD_MIN 49152
row2 STRATA_REFILL_HEAD2 2688
row2 STRATA_REFILL_HEAD2_MIN 245760
row2 STRATA_REFILL_HEAD_BIG 2688
row2 STRATA_REFILL_HEAD_TP_KEEP 1400
```

## Unsloth UD-Q4_K_XL, 1 GPU

```
STRATA_HIPBLASLT_TUNING=tools/hip/gfx1100-hipblaslt-100200.txt
STRATA_RDNA_MMVQ_WAVE=3
STRATA_PEER_TRANSPORT=host
STRATA_HIP_WMMA=1
STRATA_SELECT_WMMA=1
STRATA_UNBUFFERED_LOAD=1
GPU_MAX_HW_QUEUES=6
STRATA_PF_FUSED_KQ=1
STRATA_PREFILL_RING=384
strata \
  --serve \
  --pack <pack dir> \
  --native <model dir>/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --expert-profile data/expert-profile.bin \
  --spec 4 \
  --spec-min-p 0.5 \
  --mtp <mtp dir> \
  --max-context 262144 \
  --kv int8 \
  --ple-io direct \
  --stats \
  --expert-cache auto \
  --vision \
  --ple-row-cache 1048576 \
  --conversation-cache-slots 8 \
  --mtp-draft-vocab rdna3/draft_vocab_zh60k.bin \
  --kv-resident 32768 \
  --pcie-frac 0 \
  --vram-reserve-mib 512 \
  --pool-workers 12 \
  --mtp-q4 all \
  --prefill auto \
  --mtp-window 4096 \
  --adapt-every 1 \
  --adapt-swaps 48 \
  --planner <host planner file> \
  --conversation-cache-mib 8192
```
