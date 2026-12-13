# Strata-rdna3

**[Strata](https://github.com/Niko1221/Strata) tuned for AMD RDNA3 (RX 7900 XTX, gfx1100), one or two cards.**

This page describes only what the fork adds and how fast it runs. To learn what Strata is and how to install, use the app or use agents, see **[UPSTREAM_README.md](UPSTREAM_README.md)**. That file is the upstream README, unchanged.

> [!TIP]
> **Install with an AI agent, not by hand.** A coding agent (Claude Code, Codex, Cursor, ...) builds this fork for your PC, picks the config that fits it, and measures and tunes the result. Paste this into it:
>
> ```text
> Install and tune Strata-rdna3 on this PC: https://github.com/nicejunjie/Strata-rdna3 . Start with rdna3/README.md:
> it goes from a clean Linux install to a working setup (pinned versions, engine build for gfx1100 with rocWMMA,
> ready configs in rdna3/configs/ launched with rdna3/run.py). Check my GPUs (RX 7900 XTX count), RAM and disk and
> pick the config that fits; the full command lines are in docs/RDNA3_SETTINGS.md, model download and server details
> in docs/AI_SETUP.md. Then measure with rdna3/bench.py against rdna3/reference.json (or the suite in benchmarks/),
> and tune the context window and switches until my numbers match. Tell me what you changed and the final speeds.
> ```
>
> To build by hand, see [`rdna3/README.md`](rdna3/README.md). The Qwen4 build and run configs are in [docs/rdna3/QWEN4.md](docs/rdna3/QWEN4.md#qwen4-35b-a3b-ud-q4_k_m-on-one-or-two-rx-7900-xtx-1k-to-1m-tokens---2026-12-11).

> [!NOTE]
> **Thanks, and giving back.** This fork stands on **[Niko1221/Strata](https://github.com/Niko1221/Strata)**. The engine, the model support, the server, the app and most of the ideas are upstream's work, and we are grateful for it.
>
> We also use:
> - matrix-core prompt kernels from [xyzzing/Strata](https://github.com/xyzzing/Strata);
> - llama.cpp's GGUF tools;
> - the DFlash2 drafter.
>
> **We will send our work upstream as much as we can:**
> - fixes;
> - the RDNA3 kernels;
> - the two-card tensor-parallel path;
> - the exact long-context speedups.
>
> Each one goes upstream as a focused pull request that follows upstream's rules (opt-in, measured, default path unchanged).

> [!WARNING]
> **Known issue.** On a few long one-card runs (prompts over about 500K), the host kernel reported a corrupted free page. It has not been reproduced since and is still being investigated. On one card, prefer prompts under about 500K ([details](docs/rdna3/QWEN4.md)).

> [!IMPORTANT]
> **Goal: the fastest exact inference on one or two RX 7900 XTX.**
> - Run large mixture-of-experts models **as fast as possible on one or two RX 7900 XTX**, from short chats up to a 1M-token context.
> - **Keep answer quality exact.**
>   - Every expert is computed: no expert is skipped or rerouted.
>   - Weights run at the model file's own precision.
>   - The K/V cache is int8, as in upstream.
>   - No step uses a lower-precision shortcut.
> - **Every change must pass before it ships.**
>   - Greedy replies must match the reference token for token on a 46-prompt set.
>   - Long-context needle tests must still pass.
>   - Details are in [Exactness](docs/rdna3/QWEN4.md#exactness).

## Supported and optimized

| Model | Quantization | 1 GPU | 2 GPUs (tensor parallel) | Context | Status |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | **UD-Q4_K_M** | optimized | optimized | 1K - 1M | current focus; [details](docs/rdna3/QWEN4.md) |
| Qwen4-35B-A3B | Q8_0 | - | - | - | in progress (next) |
| **Qwen3.8-Flash-Next** | **IQ3_S** | optimized | optimized | up to 256K | [details](docs/rdna3/FLASH_NEXT.md) |
| Qwen3.8-Flash-Next | **UD-IQ4_XS** | optimized | optimized | up to 256K | [details](docs/rdna3/FLASH_NEXT.md) |
| Qwen3.8-Flash-Next | **UD-Q4_K_XL** | optimized | optimized | up to 256K | [details](docs/rdna3/FLASH_NEXT.md) |

Other upstream models and quantizations still run, but with upstream's untuned kernels.

**Tested setup:**
- Linux with ROCm 7.10 (the TheRock wheels).
- gfx1100 (RX 7900 XTX).
- rocWMMA headers at `1ab208f4`.

Windows builds are community-maintained (issue #25). Other RDNA3 cards are untested.

## Speed

### Qwen4-35B-A3B UD-Q4_K_M (2026-12-11)

<p align="center"><img src="docs/media/rdna3/qwen4/context-sweep-combined.png" width="100%" alt="Qwen4-35B-A3B UD-Q4_K_M: prefill, English decode and code decode, 1 and 2 RX 7900 XTX, 1K to 1M input"></p>

| tokens/s | 1 GPU | 2 GPUs |
|---|---|---|
| Prefill 16K / 256K / ≈1M | 7,107 / 6,269 / 4,015 | 12,791 / 11,128 / 7,718 |
| Decode, Python code, at 4K / 256K / ≈1M | 321 / 241 / 199 | 401 / 310 / 252 |
| Decode, English, at 4K / 256K / ≈1M | 237 / 212 / 180 | 311 / 259 / 206 |
| Time to first token, 4K / ≈1M prompt | 0.64 s / 261 s | 0.40 s / 136 s |

How these were measured:
- Median of 3 trials at every length.
- 256 output tokens, temperature 0, no prompt cache.
- The standard [`benchmarks/`](benchmarks/README.md) context sweep.

There are later gains not yet in these charts. For example, on two GPUs the time to first token at ≈1M is down about 5% (2026-12-13).

### Qwen3.8-Flash-Next (2026-12-01)

<p align="center"><img src="docs/media/rdna3/prefill.png" width="49%" alt="Flash-Next prefill speed, 1 and 2 RX 7900 XTX"> <img src="docs/media/rdna3/decode-acceptance-code.png" width="49%" alt="Python code: decode speed and MTP acceptance"></p>

| tokens/s at 32K | prefill, 1 / 2 GPUs | decode code, 1 / 2 GPUs | decode English, 1 / 2 GPUs |
|---|---|---|---|
| IQ3_S | 3,608 / 6,978 | 143 / 170 | 110 / 143 |
| UD-IQ4_XS | 3,558 / 7,034 | 125 / 169 | 92 / 129 |
| UD-Q4_K_XL | 3,688 / 6,322 | 92 / 151 | 75 / 121 |

## Headlines

- **Two cards work as one.** Every layer runs on both cards: attention is split by head and the routed experts by expert id. Prompts are read across both cards too.
  - On Qwen4, two cards give 1.8-1.9× prefill.
  - On Qwen4, two cards give 1.15-1.3× decode.
- **1M-token context on one card.** The K/V cache grows with the conversation. When it no longer fits in VRAM, it streams from host RAM. One config covers every length.
- **Fast speculative decoding.** A DFlash2 block drafter drafts 8 tokens, and one verify window checks them. This gives about 3.5 tokens per window on code.
- **Fused decode kernels for the RDNA3 decode path.**
  - Routed experts run in one launch, and the shared expert runs inside the router launch.
  - Hyper-connections run with int8 activations and a grid barrier.
  - The engine writes the verify window's dispatch packets itself.
  - Two idle cards draw about 18 W instead of about 190 W.
- **Exact long-prompt attention selection.** A cheap filter with a proven error bound skips blocks that cannot win, and the selected blocks stay bit-identical. Prefill at ≈1M is +33% from this.
- **Against an RTX 4090.** On Flash-Next IQ3_S at 32K decode, one XTX is within 16% of a 24 GB RTX 4090 (replayed public requests, estimated for its newer runtime), and two XTX are 8% ahead ([details](docs/rdna3/FLASH_NEXT.md)).

## Details

| Topic | Where |
|---|---|
| Qwen4: full numbers, how they were measured, every optimization, exactness, how to reproduce | [docs/rdna3/QWEN4.md](docs/rdna3/QWEN4.md) |
| Flash-Next: full numbers, two-card paths, VRAM, RTX 4090 comparison, what the fork adds, manual build | [docs/rdna3/FLASH_NEXT.md](docs/rdna3/FLASH_NEXT.md) |
| Command lines, environment and planner tables of each setup | [docs/RDNA3_SETTINGS.md](docs/RDNA3_SETTINGS.md) |
| The benchmark package (frozen prompts, protocols) | [benchmarks/README.md](benchmarks/README.md) |
| Upstream Strata (install, models, app, agents) | [UPSTREAM_README.md](UPSTREAM_README.md) |

Branch: `main` is the only branch, and it is what the numbers were measured on. License: MIT, as upstream.
