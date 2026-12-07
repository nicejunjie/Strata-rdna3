<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="apps/host/public/brand/strata-lockup-dark.svg">
    <img src="apps/host/public/brand/strata-lockup-light.svg" alt="Strata" width="380">
  </picture>
</p>

<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a></p>

<h3 align="center">Run a state-of-the-art model on your own gaming PC</h3>

<p align="center">Support for NVIDIA, AMD, Intel · Windows, Linux, Mac · free and open source</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?include_prereleases&label=release" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/Niko1221/Strata/stargazers"><img src="https://img.shields.io/github/stars/Niko1221/Strata?style=flat" alt="GitHub stars"></a>
</p>

<p align="center"><a href="https://github.com/Niko1221/Strata/releases/download/v0.1.10/Pagoda.mp4"><img src="docs/media/pagoda-preview.webp" width="720" alt="A voxel pagoda garden that Strata's model wrote, running in the browser"></a><br>
<sub>A voxel pagoda garden, 1 shot prompt running on an RTX 5070 with Strata (IQ3_S, 128K context) ·
<a href="https://github.com/Niko1221/Strata/releases/download/v0.1.10/Pagoda.mp4">full video (49 s)</a></sub></p>

> [!NOTE]
> **This is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) tuned for AMD RDNA3 (RX 7900 XTX, gfx1100).**
> The upstream README follows below unchanged. This section describes what the fork adds and how fast it runs.
>
> **Benchmarks:** every number this fork publishes comes from the standard benchmark package in [`benchmarks/`](benchmarks/README.md) (English and code context sweep, the official `strata_bench` with a pinned workload, the 46-prompt A/B; frozen prompts, results carry the protocol id and engine hash).

## RDNA3 / RX 7900 XTX fork

Measured on **2026-12-01** on one or two **RX 7900 XTX** (24 GB each, PCIe 4.0 x8) with a Ryzen 9 9950X3D2 and 128 GB
of RAM, on the maintainer's production engines of that day, with every expert computed (no expert skipping).

> **Which code the numbers ran on.** The engines are built on the maintainer's machine and are not published as GitHub
> releases or tags; to run this fork, build it from `main`. Since 2026-12-02 the maintainer's production runs ONE build of
> `main` (7684e9da3) for all six setups below: the 2-GPU engine (tensor-parallel prompt scheduling, the smaller TP loan, the
> deal budget b\* at load and the MMQ tile rule) and the 1-GPU cost-model planner line with its crash and exit fixes. The
> numbers were measured on 2026-12-01, before that switch: a `main` build gives bit-identical outputs to those engines on
> both GPU counts for UD-Q4_K_XL and on 2 GPUs for all three quants; the 1-GPU IQ4_XS / IQ3_S numbers ran on the previous
> planner generation (same tables, small MTP draft-count differences; `main` was gated against it: decode, prompt speed and
> TTFT within 1 %). The multi-client server (`--batch`) still runs an older engine; moving it to `main` is a separate project.

**Your numbers will differ with the CPU and RAM.** On one GPU the CPU computes the experts the card does not hold, so a
CPU with fewer cores or slower RAM than the 16-core 9950X3D2 with DDR5-6000 reads prompts and decodes slower (an 8-core
9800X3D measured about 5% lower prefill at 32K, issue #13). Decode also depends on the kind of text (code drafts are
accepted more often) and warms up over the first requests while the expert cache adapts.

Lines are the median of 3 trials (the faint band is the trial range); all 324 requests (162 English, 162 code) were
checked for exact input length, 256 output tokens and correct retrieval, with no prompt cache.

**What the prompts are.** Each prompt is N tokens of synthetic warehouse records with 3 hidden codes. The model returns
the codes, then writes either an inventory-auditing guide (**English prose**) or a Python inventory-auditing module
(**Python code**). Decode speed depends on the text: the model's MTP head drafts ahead, and code drafts are accepted more
often (about 79 % vs 62 %), so code decodes 15-37 % faster on the same hardware. Compare tok/s only on the same kind
of text.

<p align="center"><img src="docs/media/rdna3/prefill.png" width="49%" alt="Flash-Next prefill speed, 1 and 2 RX 7900 XTX"> <img src="docs/media/rdna3/vs-rtx4090.png" width="49%" alt="1 and 2 RX 7900 XTX against a public RTX 4090 run (10-04 replayed, 11-08 estimated) on the same requests"></p>
<p align="center"><img src="docs/media/rdna3/decode-acceptance-english.png" width="49%" alt="English prose: decode speed and MTP acceptance"> <img src="docs/media/rdna3/decode-acceptance-code.png" width="49%" alt="Python code: decode speed and MTP acceptance"></p>

| Flash-Next, tokens/s (2026-12-01) | prefill 32K / 128K / ≈256K | decode, English prose 32K / 128K / ≈256K | decode, Python code 32K / 128K / ≈256K |
|---|---|---|---|
| IQ3_S, 2 GPUs | 6,978 / 6,845 / 6,453 | 143.3 / 139.4 / 133.1 | 170.3 / 168.2 / 167.7 |
| IQ3_S, 1 GPU | 3,608 / 3,637 / 3,398 | 110.2 / 115.1 / 110.3 | 143.0 / 140.3 / 132.7 |
| UD-IQ4_XS, 2 GPUs | 7,034 / 7,088 / 6,593 | 129.2 / 128.4 / 121.9 | 169.1 / 160.3 / 155.5 |
| UD-IQ4_XS, 1 GPU | 3,558 / 3,682 / 3,439 | 92.2 / 96.2 / 91.5 | 124.7 / 121.8 / 117.2 |
| UD-Q4_K_XL, 2 GPUs | 6,322 / 7,106 / 6,624 | 121.1 / 118.3 / 116.7 | 150.6 / 150.8 / 154.2 |
| UD-Q4_K_XL, 1 GPU | 3,688 / 3,748 / 3,502 | 75.0 / 79.9 / 72.2 | 91.8 / 95.4 / 91.3 |

Fastest measured decode: IQ3_S on 2 GPUs writing code, 194 tok/s (4K context). On 2 GPUs all three quants decode
tensor parallel; prompts take one of three paths by length (below). At 16K on 2 GPUs prefill is IQ3_S 5,933,
UD-IQ4_XS 6,004 and UD-Q4_K_XL 5,781 tok/s (English; 1.84x / 2.00x / 2.00x one GPU). Two GPUs beat one in every
measured cell: prefill 1.71-2.62x, decode 1.13-1.72x.

### How the two cards are used

| | IQ3_S, UD-IQ4_XS (2 GPUs) | UD-Q4_K_XL (2 GPUs) |
|---|---|---|
| Decode | tensor parallel (`--tensor-parallel 2`) | tensor parallel (since 2026-11-02; before: layer split + `--pipeline-windows 2`) |
| Short prompts | one chunk through the layer split, the idle card computing part of the other's experts | same, below 7,680 tokens |
| Mid-length prompts | tensor-parallel prefill in one chunk, 2,305 to 17,408 tokens (IQ3_S) / 4,609 to 22,016 (UD-IQ4_XS), with the refill head | tensor-parallel prefill in one chunk, 7,680 to 28,672 tokens, with the refill head |
| Long prompts | data parallel | data parallel |

The thresholds are those of 2026-12-01: they come from the planner table (`--planner`) and the engine's derivations
(below), not from fixed per-length settings. The sections that follow describe how each path was built and give the
measurements of the day it landed.

**Tensor-parallel decode.** Every layer runs on both cards: attention is split by head, the routed experts are split by
expert id across the two cards' expert caches, and the cards exchange their partial results once a layer over PCIe 4.0
x8. The layer split instead puts layers 0-23 on card 0 and 24-47 on card 1; `--pipeline-windows 2` starts the next
decode window on card 0 before the current one is verified, so both cards stay busy. Tensor parallel turns that pipeline
off. That pipeline had a cost: the early window has to be drafted about four tokens deep, and on UD-Q4_K_XL code its
acceptance fell to ~71 % against 79 % on one GPU. With the VRAM savings below, UD-Q4_K_XL moved to tensor parallel on
2026-11-02 (`--vram-reserve-mib 576 --vram-reserve-later-mib 640`, `STRATA_TP_DEAL_BUDGET=5200`). Against its layer split
on the same binary, over three rounds of 1K-256K sweeps:

- decode is +0.9..+9.1 % on code and +4.0..+12.3 % on English at every length;
- prefill is +0.6..+13.9 %;
- code acceptance returns to 75-82 %.

The refill of the borrowed expert slots runs beside the first decode windows, so the code windows of a 256-token answer
are 3-11 % longer at 8K-128K.

**What tensor parallel costs in VRAM, and what was won back.** At first each card held three extra things beside the
layer-split weights that prompt reading still uses: a sliced copy of the dense weights, a tensor-parallel session, and a
separate session for the data-parallel prompt path. Every MiB there is a MiB less of expert cache, and an expert that is
not cached has to come over PCIe. Three switches give most of it back (measured on UD-IQ4_XS, per card):

- `STRATA_TP_ALIAS` (on by default): the q/k/v slices are read in place from the full matrices: 207 MiB.
- `STRATA_TP_SHARE_DP=1`: the data-parallel prompt session lives in the tensor-parallel session's memory: 649 MiB.
- `STRATA_TP_ALIAS_MAP=rows`: the Q8_0 GDN projections are read from the full matrices through a row map: sliced dense
  weights 1,159 -> 394 MiB.

Together about 1.6 GiB a card; the expert cache grows from 7,178 + 6,566 to 7,807 + 7,186 slots. None of them changes
the arithmetic: the aliases read the same bytes, and every mapped slice is checked bit for bit against a dense copy at
start (`STRATA_TP_ALIAS_MAP_CHECK`, on by default).

**Prompt paths.** Data-parallel prefill (`STRATA_DP_PREFILL=1`) runs all 48 layers on both cards on alternating chunks;
each card streams the experts its own cache lacks, so most streamed experts cross PCIe twice. Tensor-parallel prefill
(`STRATA_TP_PREFILL=1`, from release `claude-20261102-rg24`) has both cards read every layer of the *same* chunk: GDN
split by head, attention by query (keys and values exchanged), experts by id. With `STRATA_TP_PREFILL_CHUNK=8448`,
`STRATA_TP_PREFILL_MAX=12288` and `STRATA_TP_PREFILL_MIN` 3072 (IQ3_S) / 5120 (UD-IQ4_XS), prefill against the previous
release: IQ3_S +18.5 % at 4K and +41.6 % at 8K, UD-IQ4_XS +31.8 % at 8K and about +15 % at 12K, decode unchanged.

rg24 stopped it at 12K because a prompt chunk borrows expert slots from the decode cache. Data parallel gives card 0's
slots back while card 1 is still reading; tensor parallel keeps both cards busy to the last layer, so both caches refill
under the first decode windows: read as one 16K chunk, the decode after it hit its cache about 96 % of the time instead
of 98 % and its windows were 2.7-5.4 % slower. **The refill head (release `claude-20261102-p16k`):** after a
tensor-parallel read of at least 8,449 tokens each card waits, before the first token, for every borrowed slot but its
coldest 900 (IQ3_S) / 800 (UD-IQ4_XS) / 1,400 (UD-Q4_K_XL) (`STRATA_REFILL_HEAD_TP_KEEP`, `STRATA_REFILL_HEAD_TP_MIN`),
about 0.2-0.35 s, so the decode starts with no more experts missing than after a data-parallel read. The refill goes
hottest first (an eighth of the borrowed slots holds ~60 % of the prompt's expert rows), and one big chunk saves more
than the wait costs. With the head (November 2), tensor-parallel prefill read one chunk up to 18,432 tokens on IQ3_S /
UD-IQ4_XS and from 10,240 to 28,672 on UD-Q4_K_XL (the ranges of 2026-12-01 are in the table above). Against rg24 in interleaved pairs: IQ3_S +7.5 % at 12K and +2.9 % at 16K, UD-IQ4_XS +26 % / +17.5 %,
UD-Q4_K_XL +19 / +37 / +31 / +14 % at 12K / 16K / 20K / 24K, decode windows equal or faster, 8K unchanged.
UD-Q4_K_XL was excluded before because on its layer split each card held only its own layers' experts and the read was
link-bound; on the tensor-parallel layout each card holds part of every layer, the streamed experts split evenly over
the two links, and the 16K read is 43 % faster even without the head.

**Against an RTX 4090** (IQ3_S, the exact requests of the public
[nvidia-4090-flash-next-inference](https://github.com/AnnoyingTechnology/nvidia-4090-flash-next-inference) run of
2026-10-04 on a 24 GB RTX 4090, replayed here): decode at 32K / 128K is 119 / 108 tok/s on the 4090, 115 / 117 on one
7900 XTX and 148 / 142 on two; fresh 32K prefill 4,672 vs 3,608 and 6,978 tok/s (our side all measured 2026-12-01).
The 4090 owner published a newer runtime on 2026-11-08 (newer upstream Strata with expert cache admission
`STRATA_ADAPT_FETCH=2`, and a 9950X3D2 CPU): decode +14.2 % on their own request set (119.4 -> 136.35 tok/s pooled) and
5,066 tok/s on an uncached 32K prompt. Those requests are not public, so they can't be replayed here; the chart
estimates the 11-08 decode as the 10-04 cells x 1.142 (136 / 124 tok/s at 32K / 128K). On that estimate one 7900 XTX
trails the 4090 by 16 % / 5 % and two lead it by 8 % / 15 %; prefill: one card 0.71x, two 1.38x. Against stock Strata on the same card (UD-IQ4_XS, 32K, stock as measured
before; fork 2026-12-01): prefill 1,151 -> 3,558 tok/s on one GPU and 1,727 -> 7,034 on two.

**What the fork adds** (all gfx1100 HIP). On an RX 7900 XTX the measured switches are on by default: the engine applies
its gfx1100 table at start and prints it (`STRATA_GFX1100_DEFAULTS=0` turns the table off; a switch set in the
environment always wins). The table applies to gfx1100 only.
- Two cards: tensor-parallel decode for IQ3_S / UD-IQ4_XS / UD-Q4_K_XL (every layer on both cards: attention by head,
  routed experts by id, one exchange a layer), with its VRAM copies aliased (`STRATA_TP_ALIAS`, `STRATA_TP_SHARE_DP`,
  `STRATA_TP_ALIAS_MAP=rows`); tensor-parallel prefill for mid-length prompts with a refill head before the first
  token; data-parallel prefill for long prompts; the cross-card MoE combine sums the peer's partial in FP16 (measured
  against FP32: error ~1e-4 a layer and an end-to-end divergence within that of an ordinary expert-placement change,
  while FP32 would cost 2-7 % TTFT).
- TP loan: a prompt chunk borrows expert-cache slots from the decode cache, and they are refilled hottest first. The
  prompt buffers of the tensor-parallel layout are carved compact (a card's own rows only, shared regions interleaved,
  no fixed draft-batch floor), so a read borrows fewer slots: 17 % fewer at 32K on UD-Q4_K_XL, and each of the three
  steps cut TTFT by about 1-2 %.
- Deal budget b\*: how many expert pairs tensor-parallel decode splits across the cards was a hand-set number per quant.
  The engine now computes it at load as the largest budget whose selected pairs all stay resident on both cards
  (b\* = 5,464 / 8,643 / 7,188 for UD-Q4_K_XL / IQ3_S / UD-IQ4_XS here).
- Cost-model planner: the prompt-path thresholds (where tensor-parallel prefill starts and stops, chunk sizes, the CPU
  share limit on one GPU) are no longer per-length switches. On one GPU they come from a cost model fitted to a measured
  profile of the host (`--planner`). On two GPUs they sit in a
  9-11-row table per quant (`--planner`): chunk sizes and the deal budget are derived by the engine, the path limits come from fixed rules over measured cells, and the refill-head rows are a
  stated decode-first policy. Of the 48 two-GPU keys of 2026-11-29, 22 are now derived, 20 policy, 3 deleted and 3 still
  hand-set (each with its reason in the table).
- MTP speculative decoding (the draft head itself is upstream): draft depth and floor chosen by measurement
  (`--spec 4 --spec-min-p 0.5`), fused draft-step kernels and adaptive expert-cache swaps every window.
- Decode kernels: RDNA hyper-connection reads (int8 / int8-activation, fused down+up with a grid barrier); multi-column
  Q4_K/Q5_K/Q6_K/IQ4_XS GEMVs; fused router publish, fused waits and CPU-row combine; a register top-k for QSA at 262K
  capacity, split across many CTAs past 96K; `--pcie-frac 0`.
- Prefill kernels: matrix-core (WMMA) prompt attention and QSA selection (imported from
  [xyzzing/Strata](https://github.com/xyzzing/Strata)); the chunked GDN recurrence on FP16 matrix cores; FP16 pair
  expert kernels (empty-column skip, 3 blocks a WGP, FP16 IQ codebooks); prompt hyper-connection kernels; K-quant MMQ
  with a tile-row cap (32 on a two-card IQ pack, decided by the engine); a routed CPU+GPU expert walk
  for short prompts; LDS-staged attention.
- Loading and idle: on Linux the expert arena is read with O_DIRECT when the page cache could not keep it (a 72 GB Q4
  arena loads at ~1.9 instead of ~1.0 GiB/s); an idle engine parks ROCr's utility queue, so two idle cards draw 5 + 13 W
  instead of 98 + 91 W.
- CPU: IQ AVX-512 init stays safe on AVX2-only hosts (PR #1).
- Fixes: MTP top-2 accounting, a one-token-window commit, a host deadlock in fused prefill batches, a graph-capture
  failure on the first decode past 98K on the Q4 layer split, a GPU fault at engine exit.

**Reproduce it:** [`rdna3/README.md`](rdna3/README.md) goes from a clean Linux install to the six setups: pinned
toolchain (`./setup.sh --build` installs ROCm, rocWMMA and llama.cpp at fixed versions and compiles the engine with
the fork's options), the six setups as ready configs (`rdna3/run.py`), and the benchmark that produced the numbers
(`rdna3/bench.py`, compared against `rdna3/reference.json`). The configs and the reference there are those of
2026-11-02; the settings of the 2026-12-01 numbers are in [`docs/RDNA3_SETTINGS.md`](docs/RDNA3_SETTINGS.md).

**Manual build** (what `./setup.sh --build` runs on gfx1100; ROCm from its `.venv`, rocWMMA headers at `1ab208f4`):

```bash
R=<rocm sdk root>  # e.g. .venv/lib/python3.13/site-packages/_rocm_sdk_devel
export HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr ROCM_PATH=$R HIP_PATH=$R PATH=$R/bin:$R/llvm/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_PREFILL_MMQ=ON \
  -DSTRATA_MMQ_KQUANTS=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=$R \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$R --rocm-device-lib-path=$R/lib/llvm/amdgcn/bitcode" \
  -DSTRATA_ROCWMMA_INCLUDE_DIR=<rocWMMA>/library/include -DCMAKE_PREFIX_PATH=$R
cmake --build build -j
```

`STRATA_MMQ_KQUANTS=ON` matters for the Q4 (k-quant) pack: without it, two-GPU Q4 prefill is 7-13 % slower
(32K: ~4,170 instead of ~4,770 tok/s).  IQ3/IQ4 are unaffected.  `CMAKE_PREFIX_PATH` lets CMake find `libhsa-runtime64`: without it the binary
builds with `STRATA_NO_HSA` and `STRATA_REFILL_SDMA=1` silently stays on `hipMemcpyAsync` (the configure step now warns).

**Settings used for the numbers above:** the command line, environment and planner table of each of the six setups
are in [`docs/RDNA3_SETTINGS.md`](docs/RDNA3_SETTINGS.md), with what to change on `main`. On gfx1100 the tuned paths
are engine defaults; `STRATA_GFX1100_DEFAULTS=0` turns them off.

Fork notes: [`AIBOX_RDNA3.txt`](AIBOX_RDNA3.txt), [`docs/AIBOX_FORK.txt`](docs/AIBOX_FORK.txt). License: MIT, as upstream.

---

Strata runs **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**, a 125-billion-parameter model that
normally needs a server, on a normal PC. It chats, writes code, reads pictures and works with your apps and coding
agents. Your chats and files stay on your PC.

**New here?** Check [what you need](#what-you-need), then [install the app](#option-a-the-strata-app).

- **Runs on a gaming PC.** 32 GB of RAM and graphics memory together is enough to start.
- **Works with your tools.** It speaks the OpenAI and Anthropic APIs, so Claude Code, Codex CLI, OpenCode and other agents connect to it.
- **Reads pictures.** They are on by default.
- **Free.** MIT license, no account, no cloud.
- **Private.** No telemetry. What Strata downloads, when it uses the internet and how it checks downloads is in [docs/SAFETY.md](docs/SAFETY.md).

Version 0.2.3 · engine 0.1.48

## What you need

**You need at least 32 GB of RAM and graphics memory (VRAM) together.** On a Mac or a Ryzen AI Max, that is the unified
memory. More memory gives a bigger model or a faster one.

- A 32 GB PC with a 12-16 GB card runs the Coder.
- 64 GB of RAM runs every size.

| Your computer | Details |
| --- | --- |
| **NVIDIA** GeForce RTX 20, 30, 40, 50 series (12 GB or more) | Install the app or the Terminal. |
| **AMD** Radeon RX 6800 and newer, Radeon AI PRO R9700 (12 GB or more) | [AMD cards](docs/AMD_HIP.md) |
| **Intel** Arc | [Intel Arc](docs/INTEL_ARC.md), [Intel engine](docs/INTEL.md) |
| **Apple Silicon Mac** (M1 or newer, macOS 15 or newer) | [Mac](docs/MAC.md) |
| **AMD Ryzen AI Max (Strix Halo)** and other unified-memory systems | [Strix Halo](docs/STRIX_HALO.md) |
| Older cards and processors | [Older GPUs](docs/OLDER_GPUS.md), [Older CPUs](docs/INSTALL.md#older-cpus-experimental) |

Also needed:

- about 80 GB of free disk (an SSD makes the first start much faster)
- Windows 10 / 11, Linux or macOS
- a current graphics driver

Two or three cards of the same make can share a model ([multi-GPU](docs/MULTI_GPU.md)). Strata never splits a model across
NVIDIA and AMD cards. Full list: [docs/INSTALL.md](docs/INSTALL.md#what-you-need).

## Install

Pick one option. They all start the same engine and use the same models.

### Option A: the Strata app

The easiest way. The app has the engine inside: install it, pick a model, chat. Download the file for your system and
graphics card from the [v0.2.3 release page](https://github.com/Niko1221/Strata/releases/tag/v0.2.3) (newer upstream versions: [latest](https://github.com/Niko1221/Strata/releases/latest)). Not sure which one? See the
line under the table.

| System | Your graphics card | File to download |
| --- | --- | --- |
| **Windows 10 / 11** | NVIDIA RTX, driver 580 or newer | [`Strata-0.2.3-windows-cuda13.exe`](https://github.com/Niko1221/Strata/releases/download/v0.2.3/Strata-0.2.3-windows-cuda13.exe) |
| | NVIDIA, older card or driver older than 580 | [`Strata-0.2.3-windows-cuda12.exe`](https://github.com/Niko1221/Strata/releases/download/v0.2.3/Strata-0.2.3-windows-cuda12.exe) |
| | AMD Radeon RX 9000 series or Radeon AI PRO R9700 | [`Strata-0.2.3-windows-hip.exe`](https://github.com/Niko1221/Strata/releases/download/v0.2.3/Strata-0.2.3-windows-hip.exe) |
| | AMD Radeon RX 7000 series or Ryzen AI Max (Strix Halo) | [`Strata-0.2.3-windows-hip-rdna3.exe`](https://github.com/Niko1221/Strata/releases/download/v0.2.3/Strata-0.2.3-windows-hip-rdna3.exe) |
| **Linux** | NVIDIA RTX, driver 580 or newer | [`Strata-0.2.3-linux-nvidia-cuda13.AppImage`](https://github.com/Niko1221/Strata/releases/download/v0.2.3/Strata-0.2.3-linux-nvidia-cuda13.AppImage) |
| | NVIDIA, older card or driver older than 580 | [`Strata-0.2.3-linux-nvidia-cuda12.AppImage`](https://github.com/Niko1221/Strata/releases/download/v0.2.3/Strata-0.2.3-linux-nvidia-cuda12.AppImage) |
| | AMD Radeon RX 9000 series or Radeon AI PRO R9700 | [`Strata-0.2.3-linux-amd-rx9070.AppImage`](https://github.com/Niko1221/Strata/releases/download/v0.2.3/Strata-0.2.3-linux-amd-rx9070.AppImage) |
| | AMD Radeon RX 7000 series | [`Strata-0.2.3-linux-amd-rx7900.AppImage`](https://github.com/Niko1221/Strata/releases/download/v0.2.3/Strata-0.2.3-linux-amd-rx7900.AppImage) |
| | AMD Ryzen AI Max (Strix Halo) | [`Strata-0.2.3-linux-amd-strixhalo.AppImage`](https://github.com/Niko1221/Strata/releases/download/v0.2.3/Strata-0.2.3-linux-amd-strixhalo.AppImage) |
| **Mac** (Apple Silicon, macOS 15 or newer) | built in | [`Strata-0.2.3-mac.dmg`](https://github.com/Niko1221/Strata/releases/download/v0.2.3/Strata-0.2.3-mac.dmg) |

**If you are unsure:** for NVIDIA, take `cuda13` if your driver is version 580 or newer, otherwise `cuda12`. `cuda12` is
for older cards and older drivers. The `hip` and `amd` files are for AMD cards. RX 6000 cards have no installer of
their own: install `hip-rdna3` (Windows) or `amd-rx7900` (Linux), and on a PC with an RX 6000 card it fetches the RX 6000 engine by itself
(also `strata update`). That engine is built but not yet tested on a real RX 6000 card: see [AMD cards](docs/AMD_HIP.md).

Then:

- **Windows:** run the `.exe`. It installs for your user and needs no administrator rights. If Windows says "Windows
  protected your PC", choose **More info**, then **Run anyway** (the installer is not code-signed yet).
- **Linux:** make the file runnable (`chmod +x`) and start it. It needs FUSE 2: `sudo apt install libfuse2` (Ubuntu 22.04)
  or `libfuse2t64` (Ubuntu 24.04 and newer).
- **Mac:** open the `.dmg` and drag Strata onto Applications.

On the first screen the app reads your PC and recommends a model that fits. Press install. The model is a big download
(about 40-70 GB) and continues where it stopped if it is interrupted. Closing the window stops Strata and the engine.

### Option B: the Terminal (one line)

The Terminal is the `strata` command, for scripts, servers and AI agents.

Linux and Mac:

```sh
curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

The script checks your PC, downloads the Terminal, verifies its SHA-256 and unpacks it into your home folder. It needs no
administrator rights. On Windows, open a new terminal window afterwards. Then start Strata:

```sh
strata launch
```

It asks one question at a time: model, context, pictures, who may connect. Then it downloads the engine for your graphics
card (signed, and test-started before use) and the model, and starts serving. For scripts and AI agents, use flags:

```sh
strata launch --model q2_0 --yes --no-tui
```

To read the install script before it runs, download it first with `curl -fsSL <address> -o install.sh`, read it, then run
`sh install.sh`. All screens and flags: [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md).

### Option C: let your AI set it up

Paste this into Claude Code, Cursor, Codex, GitHub Copilot or another coding assistant:

```text
Set up Strata on this PC for me: https://github.com/Niko1221/Strata - follow docs/AI_SETUP.md in that repository.
```

It checks your graphics card, RAM and disk, picks the model that fits, installs and starts it, and tells you how to
connect your apps. AI tools can also install, start and stop Strata through its [MCP server](docs/MCP_SERVER.md).

Prefer to build it yourself? See [Build from source](#build-from-source).

## Models

The app and `strata launch` recommend a model for your memory. It is one model in several sizes, compressed more or less.
Smaller sizes are faster. Larger sizes are a bit smarter.

### Low on memory? Try Gyro

[Gyro](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF) (by agentionai) is the smallest way to run this model.

| Size | Memory it needs (RAM + VRAM) | Download | What it is |
| --- | ---: | ---: | --- |
| **Gyro-S** | 27.6 GB | 58.5 GB | For PCs that fit nothing else. Quality is lower than IQ2_XS. |
| **Gyro-M** | 35 GB | 92.0 GB | About IQ3_XXS quality with about 20% less GPU memory. It writes answers 16% (12 GB RTX 3060) to 21% (R9700) slower than Q2_0. |

Gyro runs on NVIDIA and AMD cards (AMD is experimental) on Intel Arc cards on Linux (tested on an Arc A750) and, from 0.2.2, on Apple Silicon Macs (Gyro-S on a 32 GB Mac mini: 9 tok/s, streaming from the SSD; [docs/MAC.md](docs/MAC.md#gyro-s-and-gyro-m-agentionais-trellis-experts)). Details and measurements:
[docs/GYRO.md](docs/GYRO.md). Start it with `strata launch --model gyro-s`.

### The other sizes

The tiers count your RAM plus your VRAM, less 5 GB that Windows and the system keep for themselves. Every other size stays a choice.

| Your memory (RAM + VRAM) | Take | Notes |
| --- | --- | --- |
| **32 GB** | **Gyro-S**, or the **[Coder](docs/MODELS.md#coder)** for code | The Coder needs 32 GB of RAM and keeps half of the experts, so it is weaker outside code |
| **40 GB** | **[Swift 1.5](docs/MODELS.md#swift-15)** IQ2_XS (39.2 GB), or **Gyro-M** (35 GB) | Swift thinks for a shorter time before it answers. Gyro-M is close to IQ3_XXS in quality, but it writes answers 16-21% slower than Q2_0 |
| **48 GB** | **IQ3_XXS** (47.0 GB) | Slower, better |
| **64 GB** | **IQ3_S** (54.8 GB), the original or Swift 1.5 | The slowest, the best: it matches the full model on the published tests |
| **96 GB or more** | Unsloth's **UD-IQ4_XS** (about 72 GB of RAM) to **Q8_0** (about 136 GB), 4 to 8 bit | Closer to the full model. With less RAM, Strata reads part of them from the SSD, which is much slower |

Less RAM than a row says can still work: Strata switches to its
[low-RAM mode](docs/MODELS.md#a-big-graphics-card-and-little-ram) by itself. Expect it to be slower, and much slower
with a small graphics card.

More choices:

- **[Swift 1.5](docs/MODELS.md#swift-15)** is a fine-tune that thinks for a shorter time before it answers, at about the same quality and RAM.
- **[NVFP4](docs/NVFP4.md)** is NVIDIA's 4-bit version for NVIDIA cards. It needs about 80 GB of RAM to keep every expert in RAM.
- **[Qwen3.6-35B-A3B](docs/QWEN36.md)** is a smaller, different model that reads pictures and can answer several requests at once.
- **[OrcaRouter's Uncensored IQ3_XXS](docs/MODELS.md#orcarouter-uncensored-iq3_xxs)** is set up by hand.

Every size, download and what fits where: [docs/MODELS.md](docs/MODELS.md).

### DeepSeek V4.1-Flash (in the Terminal, from 0.2.4)

[DeepSeek V4.1-Flash](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) is a different, much bigger model. ISTA-DASLab made the three sets below. Strata runs them on a PC with one 12 GB graphics card and 46 to 64 GB of RAM, and reads the rest from your SSD. It runs on NVIDIA RTX 30 to 50 cards and on the Radeon AI PRO R9700. It uses its own engine package, `strata-dsv41`, which `strata launch` downloads when you pick DeepSeek. The desktop app does not offer it yet.

| Set | Download | Quality against the original model | Writes at |
| --- | ---: | --- | --- |
| **IQ1_M** (1.75 bits) | 239 GB | KL 0.217, perplexity 3.80 (+21%); code +8.9%, agent work +10.2%; weaker on plain English prose. ISTA-DASLab's model card: keeps 98.7% of the base model's task average (AIME25, GPQA-Diamond, LiveCodeBench v6). | not measured yet |
| **IQ2_XXS** (2.00 bits) | 257 GB | KL 0.170, perplexity 3.63 (+15.5%); code +8.6%, agent work +5.3% | about 8 to 10 tokens/s on an RTX 3060 (code 9.9, agent work 7.8), about 5 on an RTX 5070 |
| **IQ2_XS** (2.25 bits) | 274 GB | KL 0.107, perplexity 3.37 (+7.3%); code +3.2%, agent work +2.2% | about 11 tokens/s on one Radeon AI PRO R9700 |
| **IQ4_NL** (Engram table, not a third model) | 111 GB, already in all three downloads above | The 4-bit Engram lookup table the model reads from RAM or SSD. All three sets use this one file (`DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`). | n/a |

4x Radeon AI PRO R9700: about 31 tokens/s, 55 to 69 with DSpark.

Start it with `strata launch --model ist-das-2.00bpw` (or `ist-das-1.75bpw`, `ist-das-2.25bpw`). Details, speeds per card and the manual install: [docs/DEEPSEEK41.md](docs/DEEPSEEK41.md).

## How fast is it?

**Standard benchmarks** (context sweep on English and code, the official `strata_bench`, the 46-prompt A/B, frozen prompts and charts): [benchmarks/](benchmarks/README.md).

Based on a 12 GB graphics card (RTX 5070, Ryzen 5 7600, 64 GB RAM). See results from other cards:
[speed of each model](docs/MODELS.md#how-fast-is-each-size), [community results](docs/COMMUNITY_BENCHMARKS.md).

| Model | Answers appear at | Reads your prompt at |
| --- | --- | --- |
| **Q2_0** | `████████████` 94 tokens/s | `████████████` 2,650 tokens/s |
| **IQ2_XS** | `██████████░░` 79 tokens/s | `█████████░░░` 2,090 tokens/s |
| **IQ3_XXS** | `████████░░░░` 62 tokens/s | `████████░░░░` 1,750 tokens/s |
| **IQ3_S** | `███████░░░░░` 53 tokens/s | `███████░░░░░` 1,620 tokens/s |
| **Coder** | `███████░░░░░` 55 tokens/s | `██████████░░` 2,180 tokens/s |

A token is about ¾ of a word, so 60 tokens per second is faster than you can read. "Reads your prompt" is how fast Strata
takes in a long document, code or chat history.

Measured on a 16 GB AMD card (RX 9070 XT, Ryzen 9 3900X, 47 GB RAM):

| Model | Answers appear at | Reads your prompt at |
| --- | --- | --- |
| **Q2_0** | `████████░░░░` 60 tokens/s | `█████░░░░░░░` 1,160 tokens/s |
| **IQ2_XS** | `███████░░░░░` 52 tokens/s | `█████░░░░░░░` 1,110 tokens/s |
| **Coder** | `██████░░░░░░` 44 tokens/s | `██████░░░░░░` 1,420 tokens/s |

The bars use one scale for both tables. A card with more VRAM is faster: an RTX 3090 (24 GB) should write about 100-140
tokens per second. The engine version behind each number is in [DETAILS.md](docs/DETAILS.md#speed-measured).

## Using it

### In the app

The app has a **Chat**, a **Monitor** of the model and your GPU, CPU and RAM, a **Models** page and **Settings**. The chat
can work in a folder on your PC. In **Manual** mode it asks before it changes a file or runs a command. Type
`/loop 10m <what to do>` to repeat a message every 10 minutes while the chat is open.

The chat can search the web with DuckDuckGo (or Bing), with no account. You can add a search key under **Settings, Tools**.
Search is the one feature that sends something off your PC, the search words.

To run two models, turn on **Run multiple models** and give each model its own card of the same make.

<p align="center"><img src="docs/media/app-chat.png" width="900" alt="The Strata app: a chat where the agent built a small voxel pagoda garden, with the page open in the preview on the right"><br>
<sub>A chat in the Strata app: the agent wrote a small voxel pagoda garden as one HTML file, and the page opens in the preview next to the conversation</sub></p>

### In the Terminal

<p align="center"><img src="docs/media/terminal-monitor.png" width="900" alt="The Strata Terminal monitor overview while the model writes a reply"><br>
<sub><code>strata monitor</code> while the model writes a reply: speed, GPU, memory and the recent requests</sub></p>

```sh
strata launch                                  # guided screens: model, context, pictures, access, then serve
strata launch --model q2_0 --yes --no-tui     # no questions: serve, print the address, return
strata launch --plan --model q2_0              # show what would happen; nothing changes
strata launch --status                         # what is being served now
strata launch --stop                           # stop it
strata monitor --url http://127.0.0.1:8080     # watch speed, GPU, memory and requests
strata update --check                          # is there a new engine? (strata update installs it)
strata doctor                                  # check the installed engine files
```

`strata --help` lists everything. Starting and serving never download anything. Only the install, `strata launch` (when
you choose a model) and `strata update` do. To reach Strata from your phone or another PC, use
`strata launch --access lan`. It makes an API key (recommended; add `--no-api-key` to go without, with a warning). No browser opens unless
you add `--open`. Guide: [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md). Whole client: [docs/TERMINAL.md](docs/TERMINAL.md).

### With AI agents

An agent installs Strata with the one-line command in Option B and runs
`strata launch --model NAME --yes --no-tui`. The steps, flags and exit codes are in [docs/AI_SETUP.md](docs/AI_SETUP.md),
and the repository rules are in [AGENTS.md](AGENTS.md).

### Connect your other apps

| App type | Base URL |
| --- | --- |
| OpenAI-compatible (most apps and agents) | `http://127.0.0.1:8080/v1` (any API key, any model name) |
| Anthropic API (Claude Code and others) | `http://127.0.0.1:8080`, without `/v1`. These apps add `/v1/messages` themselves. Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` |
| OpenAI Responses API (Codex CLI) | `http://127.0.0.1:8080/v1/responses` ([setup](docs/DETAILS.md#the-responses-api-and-codex-cli)) |

`strata connect` prints the exact settings for OpenCode, Codex CLI, Claude Code, oh-my-pi, pi, Hermes Agent and OpenClaw.
`strata connect opencode --write` writes the file after asking and keeps a backup.

### Pictures

Pictures are on by default for models that can read them. Attach or paste a picture in the chat, or send it from your app.
The picture reader runs on the processor when your graphics card has less than 24 GB (a few seconds per picture, nothing
taken from the card's memory) and on the graphics card from 24 GB. The rule is the same for NVIDIA and AMD. Turn pictures
off per model, or choose the reader with `--vision off`, `--vision gpu` or `--vision cpu`.

The numbers behind the rule: on a Radeon AI PRO R9700 the card's reader took 57 ms for a 260-token picture and the
processor's took 3.1 s. On 16 GB cards (Tesla P100 and RTX A4000, Linux) the card's reader cost 3-5% of text speed,
because it holds about 1.4 GB that the model would use otherwise. On a Mac the reader runs on the Mac's GPU whatever its memory (0.45 s for a 260-token picture on an M4 with 32 GB, about 1.2 GB of the shared
memory); the processor reader needs about 50 s per picture there, so it runs only when you ask for it with `--vision cpu`.

### Good to know

- Choose the thinking level (**off, low, medium or high**) in the chat menu or in your app's "reasoning effort". Off is fastest.
- Strata answers one request at a time by default. For several at once, use `--parallel N` in `strata launch` or
  `"parallel": 2` in the config ([BATCHING.md](docs/BATCHING.md)). On a 12 GB card this makes each answer slower.
- Strata reads the first message of a chat in full, about 1 minute per 30,000 tokens. Follow-up messages start in seconds.
- Where your chats are stored and the whole API: [docs/INSTALL.md](docs/INSTALL.md#where-things-are-stored), [docs/DETAILS.md](docs/DETAILS.md#using-it).

## Build from source

<details>
<summary>Windows, Linux and Mac from the repository</summary>

[Download Strata](https://github.com/Niko1221/Strata/archive/refs/heads/main.zip) and unzip it, or `git clone` it.
**Windows:** double-click `START-HERE.bat`. **Linux:** run `./setup.sh` in the Strata folder.

**Mac (Apple Silicon, macOS 15 or newer):** install Apple's Command Line Tools once with `xcode-select --install`
(Xcode itself is not needed). Open Terminal in the Strata folder and run `./setup.sh`. It builds the Mac engine on your
Mac (about 7 minutes), asks the same questions, downloads the model and starts it. Next time, `./setup.sh` starts it
right away. Which size fits your Mac: [docs/MAC.md](docs/MAC.md).

The installer finds your card and sets up the right engine. It asks which model and size, how much context (how much text
the model keeps in mind) and whether it should read pictures. Press Enter for the recommended answer. Then it downloads the
model (about 70 GB) and starts it. If the download stops, run it again and it continues. Your browser opens the Strata
page at `http://127.0.0.1:8080`.

> While the model starts, your PC can be slow or stop responding for 1-3 minutes (longest the first time). Strata loads
> 35-55 GB into your RAM and locks part of it for the graphics card. Wait, and don't close the window.

Next time, run `START-HERE.bat` (or `./setup.sh`) again. It starts right away and downloads nothing twice. Close its
window to stop the model. `UPDATE.bat` (`./update.sh`) updates Strata without starting it. Updating, Docker, several cards,
where the files go and every option: [docs/INSTALL.md](docs/INSTALL.md).

To measure your PC, run `BENCH.bat` (`./bench.sh`). It takes 5-10 minutes and writes a report you can share
([how](docs/COMMUNITY_BENCHMARKS.md#run-the-benchmark)).

**Optional: more speed on one card when the whole model fits in RAM.** Two opt-in settings by RubenTorney (#1904, #1905).
They help when you run one graphics card and your RAM holds every expert, for example Q2_0 or IQ3_XXS on a 64 GB PC. Open
`strata-<model>.json` in the Strata data folder ([where](docs/INSTALL.md#where-things-are-stored)) and add:

- `"--adapt-async", "1"` to the `"args"` list. The expert cache then updates on a helper thread instead of pausing the
  answer. Measured on an RTX 5070 (Windows, Q2_0): +4-5% decode, +7-10% on code and long documents. Answers can differ
  slightly from the default and stay the same from run to run.
- `"STRATA_PIN_BY_NEED": "1"` in the `"env"` block (Windows). Windows can lock only about half the RAM for the graphics
  card, and this locks the experts the card needs first. Measured on the RTX 5070: +4.4% prompt reading.

```json
"args": [ ..., "--adapt-async", "1" ],
"env": { "STRATA_PIN_BY_NEED": "1" }
```

Restart Strata after the change. To undo, remove the two entries.

</details>

## How does it work?

Models like this one usually run on servers with hundreds of gigabytes of graphics memory. Your graphics card has
12-24 GB. Strata makes the model fit by sharing the work across your whole PC. Picture a library.

- The model is a team of 24,576 small specialists ("experts"), like 24,576 reference books. Each word needs only 10 of them.
- **Your graphics card is the desk.** It is small and fast. The roughly 4,000 books used most often lie open on it.
- **Your RAM is the shelves in the reading room.** All 24,576 books are there. When a word needs a book that is not on the
  desk, your processor reads it from the shelf at once, while the card keeps working.
- **Your SSD is the archive.** It holds a 29 GB lookup table. The model reads a few rows of it per word, so it does not
  need to sit in RAM.

<p align="center"><img src="docs/media/how-it-works.svg" width="860" alt="The model's 24,576 experts: the busiest on the graphics card, all of them in RAM, a lookup table on the SSD"></p>

A small helper also guesses the next few words. The big model checks all of them at once and keeps the right ones. You get
the same answer, 1.6-1.8x sooner. Long texts are read in big pieces, up to 8,192 tokens at a time, at over 1,000 tokens
per second.

<p align="center"><img src="docs/media/guess-and-check.svg" width="860" alt="A small helper guesses the next words; the big model checks them all at once and keeps the right ones"></p>

The longer explanation: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md). Every part and its numbers:
[the details](docs/DETAILS.md#how-it-works) and the [paper](docs/paper/Strata-Paper.pdf).

## Something went wrong?

- **My PC froze the first time Strata started.** It loads the model into RAM. Wait, and don't close the window. Still
  frozen after 10 minutes? Restart the PC, close other programs and try again, or pick a smaller size.
- **It stopped while downloading or installing.** Start the app or `strata launch` again, or run `START-HERE.bat` (or
  `./setup.sh`) again. It continues where it stopped.
- **It is very slow, the disk light keeps blinking, or it says "the engine stopped unexpectedly".** Your PC does not have
  enough free RAM. Close other programs (browsers use a lot), or pick a smaller size such as Q2_0 or IQ2_XS.
- **It says there is no engine for this PC.** In the app, open **Settings, Engine** and press **Update engine**. In the
  Terminal, run `strata update`. `strata doctor` shows which engine files are installed.
- **It says port 8080 is already in use.** Strata is already running. Look for its window.

More problems and fixes: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). Still stuck? Open an
[issue](https://github.com/Niko1221/Strata/issues). In the app, attach the file from **Settings, Engine, Diagnostics, View
logs, Save logs**. In the Terminal, paste the output of `strata doctor`. From source, attach `strata-<model>.log` from the
Strata folder. For a security problem, report it privately: [SECURITY.md](SECURITY.md).

## Credits and license

The model is [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team. It was compressed by
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), UkisAI (Swift 1.5), agentionai (Gyro)
and Unsloth. Strata uses parts of [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). All credits:
[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#credits). Strata is open source under the [MIT License](LICENSE). A few parts and
every model have their own licenses ([which ones](docs/HOW_IT_WORKS.md#license)).

## Contributing

Found a bug, or want to send a change or a benchmark? Read [CONTRIBUTING.md](CONTRIBUTING.md) first. It says what to
include so that others can check your work.

## Support Strata

Strata is free and MIT-licensed. I build it and test it on whatever hardware I can get. If it runs well on your PC, a coffee helps
me keep testing new cards and fixing what you report. No pressure. Using it and reporting what you find helps just as much.

<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me A Coffee" height="50"></a>

Interested in sponsoring Strata? Contact me via [GitHub](https://github.com/Niko1221).
