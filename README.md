# Strata-rdna3

**This is my personal fun project. The goal: the fastest local AI inference on AMD RDNA3, with a single or dual RX 7900 XTX, and answer quality kept exact. Why RDNA3: there is a vast number of these cards out there, so this work can benefit a large community.**

**这是我的个人兴趣项目，目标是用单张或两张 RX 7900 XTX，在 AMD RDNA3 上做到最快的本地 AI 推理，同时不牺牲回答质量。之所以选 RDNA3，是因为这一代显卡存量非常大，这项工作能让很多人受益。**

> [!IMPORTANT]
> ### 🚀 RDNA3 on AMD Radeon Cloud
>
> AMD has built on **Strata-rdna3** and optimized it further, and provides AI on the **AMD Radeon PRO W7900D (48 GB)** to developers through **AMD Radeon Cloud**.
>
> **👉 Developers are welcome to use AMD Radeon Cloud: [developer.amd.com.cn/radeon](https://developer.amd.com.cn/radeon/)**
>
> AMD 在 **Strata-rdna3** 的基础上继续优化，并在 **AMD Radeon Cloud** 上向开发者开放 AI 服务，由 48 GB 显存的 **AMD Radeon PRO W7900D** 提供算力。
>
> **👉 欢迎开发者使用 AMD Radeon Cloud：[developer.amd.com.cn/radeon](https://developer.amd.com.cn/radeon/)**

> [!NOTE]
> **Thank you, [Niko1221/Strata](https://github.com/Niko1221/Strata).** This fork is built on upstream Strata's work. We will give back by sending our improvements upstream as much as we can.
>
> **Thank you, YF Chen (1343619937@qq.com),** for providing an extra dual RX 7900 XTX workstation, which significantly accelerated the development of concurrent requests (multistream).

Strata-rdna3 is a fork of [Strata](https://github.com/Niko1221/Strata) tuned for RDNA3 (gfx1100). This page describes only what the fork adds and how fast it runs. To learn about the original Strata, see **[UPSTREAM_README.md](UPSTREAM_README.md)**.

## Contents

- [Install](#install)
- [Supported and optimized](#supported-and-optimized)
- [Work in progress](#work-in-progress)
- [Speed](#speed)
  - [Qwen4-35B-A3B](#qwen4-35b-a3b): one request at a time, concurrent requests
  - [Qwen3.8-Flash-Next](#qwen38-flash-next)
- [What makes it fast](#what-makes-it-fast)
- [Details](#details): full numbers, settings, system setup, benchmarks

## Install

> [!TIP]
> **Install with an AI agent.** A coding agent (Claude Code, Codex, Cursor, ...) can build this fork for your PC, pick the config and tune it. Paste this into it:
>
> ```text
> Install and tune Strata-rdna3 on this PC: https://github.com/nicejunjie/Strata-rdna3 . Follow rdna3/README.md from a clean
> Linux install to a working setup. Check my GPUs, RAM and disk and pick the config that fits (docs/RDNA3_SETTINGS.md), set the
> OS settings in docs/SYSTEM_SETUP.md, then measure with rdna3/bench.py against rdna3/reference.json and tune until my numbers
> match. Tell me what you changed and the final speeds.
> ```
>
> By hand: [`rdna3/README.md`](rdna3/README.md). Set the OS settings in [docs/SYSTEM_SETUP.md](docs/SYSTEM_SETUP.md) first; without them the engine can stall 0.4-1.4 s at random.
> Qwen4 build and configs: [docs/rdna3/QWEN4.md](docs/rdna3/QWEN4.md#build-and-tested-setup).

## Supported and optimized

| Model | Quantization | 1 GPU | 2 GPUs | Context | Concurrency |
|---|---|:-:|:-:|---|---|
| **Qwen4-35B-A3B** | UD-Q4_K_M | ✅ | ✅ | 1M | ✅ up to 16 (2 GPUs) |
| | UD-IQ4_XS | ✅ | ✅ | 1M | ✅ up to 16 (2 GPUs) |
| | UD-Q8_K_XL | ✅ | ✅ | 1M | 🔨 next |
| | UD-Q6_K_XL | ✅ | ✅ | 1M | not yet |
| | UD-IQ3_XXS | ✅ | ✅ | 1M | not yet |
| **Qwen3.8-Flash-Next** | IQ3_S | ✅ | ✅ | 256K | not yet |
| | UD-IQ4_XS | ✅ | ✅ | 256K | not yet |
| | UD-Q4_K_XL | ✅ | ✅ | 256K | not yet |

✅ = tuned and measured. [What is tuned for each file](docs/rdna3/SUPPORTED.md) · [Run concurrent requests](docs/rdna3/QWEN4.md#concurrent-requests) · [Concurrency speed](#qwen4-35b-a3b)

**Tested on** Linux, RX 7900 XTX (gfx1100), ROCm 7.10 (the TheRock wheels), rocWMMA headers at `1ab208f4`. Other RDNA3 cards are untested.
**Windows is untested**: I don't have a Windows machine (and honestly, I hate Windows). Windows builds are community-maintained (#25); reports and fixes are welcome.

## Work in progress

Plans, not promises. Wishes and reports are welcome as [issues](https://github.com/nicejunjie/Strata-rdna3/issues).

| Status | What |
|---|---|
| ⏭️ Next | Faster prompt reading with UD-Q8_K_XL |
| ⏭️ Next | Concurrent requests with UD-Q8_K_XL |
| ⏭️ Next | Fast kernels for all common GGUF types (#41) |
| ⏭️ Next | Steadier long conversations on one GPU (#48) |
| 🔭 Later | Over 256K tokens per request with concurrency (#49) |
| 🔭 Later | Faster decode on long prompts |
| 🔭 Later | Automatic balance for two unequal GPUs |
| 🔭 Later | Concurrent requests with Qwen3.8-Flash-Next |

## Speed

### Qwen4-35B-A3B

**One request at a time**, 1K to 1M tokens of input ([numbers and method](docs/rdna3/QWEN4.md#one-request-at-a-time-v200)):

<p align="center"><img src="docs/media/rdna3/qwen4/context-sweep-q4-q8-iq4-iq3.png" width="100%" alt="Qwen4-35B-A3B UD-Q4_K_M, UD-Q8_K_XL, UD-IQ4_XS and UD-IQ3_XXS: prefill, English decode and code decode, 1 and 2 RX 7900 XTX, 1K to 1M input"></p>

**Concurrent requests** on two cards. The chart shows decode speed, all replies together ([with prompt reading, and how to run it](docs/rdna3/QWEN4.md#concurrent-requests)):

<p align="center"><img src="docs/media/rdna3/qwen4/concurrency.png" width="100%" alt="Qwen4-35B-A3B on 2x RX 7900 XTX: decode tokens per second of 1 to 16 concurrent requests, UD-IQ4_XS and UD-Q4_K_M, prompts of 1K, 8K, 32K and 128K"></p>

- With the same settings and the same conversation history, a reply is the same alone and among others. In rare cases a conversation that had to make room and is read again continues differently.
- More requests than fit wait in a queue; none is refused for lack of VRAM.

Both tests are in [`benchmarks/`](benchmarks/README.md): run them on your own cards.

Known: UD-Q8_K_XL reads prompts slower than the previous release on two cards, and short prompts slowly on one. Both are next on the list.

### Qwen3.8-Flash-Next

[Numbers and method](docs/rdna3/FLASH_NEXT.md):

<p align="center"><img src="docs/media/rdna3/flash-next-combined.png" width="100%" alt="Qwen3.8 Flash-Next on 1 and 2 RX 7900 XTX: prefill, English decode and code decode for IQ3_S, UD-IQ4_XS and UD-Q4_K_XL, 1K to 256K input"></p>

## What makes it fast

- **Two cards work as one.** Every layer runs on both: 1.8-1.9× prefill and 1.15-1.3× decode on Qwen4.
- **1M tokens on one card.** The K/V cache grows with the conversation and streams from RAM when VRAM is full.
- **Speculative decoding.** A small model drafts up to 8 tokens and one pass checks them, about 3.5 tokens a pass on code.
- **Kernels written for RDNA3.** Experts run in one launch, and the engine writes its own dispatch packets. Two idle cards draw about 18 W.
- **Exact shortcuts for long prompts.** Blocks that provably cannot matter are skipped: +33 % prefill at ≈1M, same result.

## Details

| Topic | Where |
|---|---|
| Qwen4: full numbers, how they were measured, every optimization, exactness, how to reproduce | [docs/rdna3/QWEN4.md](docs/rdna3/QWEN4.md) |
| Flash-Next: full numbers, two-card paths, VRAM, RTX 4090 comparison, what the fork adds, manual build | [docs/rdna3/FLASH_NEXT.md](docs/rdna3/FLASH_NEXT.md) |
| Command lines, environment and planner tables of each setup | [docs/RDNA3_SETTINGS.md](docs/RDNA3_SETTINGS.md) |
| Recommended OS settings (memlock, compaction, GPU power management) and what not to change | [docs/SYSTEM_SETUP.md](docs/SYSTEM_SETUP.md) |
| The benchmark package (frozen prompts, protocols) | [benchmarks/README.md](benchmarks/README.md) |
| Upstream Strata (install, models, app, agents) | [UPSTREAM_README.md](UPSTREAM_README.md) |

Branches: `main` is the release, `dev` the newest code, not fully tested. License: MIT, as upstream.
