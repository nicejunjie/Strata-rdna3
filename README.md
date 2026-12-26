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

Strata-rdna3 is a fork of [Strata](https://github.com/Niko1221/Strata) tuned for RDNA3 (gfx1100). This page describes only what the fork adds and how fast it runs. To learn about the original Strata, see **[UPSTREAM_README.md](UPSTREAM_README.md)**.

> [!NOTE]
> **Thank you, [Niko1221/Strata](https://github.com/Niko1221/Strata).** This fork is built on upstream Strata's work. We will give back by sending our improvements upstream as much as we can.

> [!TIP]
> **Install with an AI agent, not by hand.** A coding agent (Claude Code, Codex, Cursor, ...) builds this fork for your PC, picks the config that fits it, and measures and tunes the result. Paste this into it:
>
> ```text
> Install and tune Strata-rdna3 on this PC: https://github.com/nicejunjie/Strata-rdna3 . Start with rdna3/README.md:
> it goes from a clean Linux install to a working setup (pinned versions, engine build for gfx1100 with rocWMMA,
> ready configs in rdna3/configs/ launched with rdna3/run.py). Check my GPUs (RX 7900 XTX count), RAM and disk and
> pick the config that fits; the full command lines are in docs/RDNA3_SETTINGS.md, model download and server details
> in docs/AI_SETUP.md, the recommended OS settings (memlock limit, compaction sysctls) in docs/SYSTEM_SETUP.md. Then measure with rdna3/bench.py against rdna3/reference.json (or the suite in benchmarks/),
> and tune the context window and switches until my numbers match. Tell me what you changed and the final speeds.
> ```
>
> To build by hand, see [`rdna3/README.md`](rdna3/README.md). **System setup:** set the OS settings in
> [docs/SYSTEM_SETUP.md](docs/SYSTEM_SETUP.md) first (memlock limit + two compaction sysctls: without them the engine can
> stall 0.4-1.4 s at random while the kernel moves its expert memory). The Qwen4 build and run configs are in [docs/rdna3/QWEN4.md](docs/rdna3/QWEN4.md#qwen4-35b-a3b-ud-q4_k_m-on-one-or-two-rx-7900-xtx-1k-to-1m-tokens---2026-12-11).

> [!WARNING]
> **Known issue.** On a few long one-card runs (prompts over about 500K), the host kernel reported a corrupted free page. It has not been reproduced since and is still being investigated. On one card, prefer prompts under about 500K ([details](docs/rdna3/QWEN4.md)).

## Supported and optimized

| Model | Quantization | 1 GPU | 2 GPUs (tensor parallel) | Context | Status |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | **UD-Q4_K_M** | optimized | optimized | 1K - 1M | current focus; [details](docs/rdna3/QWEN4.md) |
| Qwen4-35B-A3B | **UD-Q8_K_XL** | BF16 projections exact, small-window BF16 kernel | same, BF16 tensor-parallel slices | 1K - 1M | new 12-14; closest to BF16 (first-token KL median 0.037 vs Q8_0 0.054) |
| Qwen4-35B-A3B | **UD-Q6_K_XL** | Q6_K experts on the fused prefill kernels | same | 1K - 1M | new 12-15; 30 GB, KLD vs BF16 0.032 / 0.022 (wiki / code), about Q8_0 (0.030 / 0.021) |
| Qwen4-35B-A3B | **UD-IQ4_XS** | fused FP16 prefill experts (incl. its Q4_K downs) | same + tensor-parallel prompt path | 1K - 1M | new 12-19; prefill 8K 6.8K tok/s (1 GPU), 11.4K (2 GPUs); decode 365 tok/s (1 GPU), 528 (2 GPUs) |
| Qwen4-35B-A3B | **UD-IQ3_XXS** | fused FP16 prefill experts (IQ3 / IQ4 / Q4_K mix) | same + tensor-parallel prompt path | 1K - 1M | new 12-19; prefill 8K 6.5K (1 GPU), 11.2K (2 GPUs); decode 323 (1 GPU), 430 (2 GPUs) |
| Qwen4-35B-A3B | Q8_0 | decode + prefill experts tuned | decode + prefill experts tuned | 1K - 1M | in progress; [details](docs/rdna3/QWEN4.md#q8_0) |
| **Qwen3.8-Flash-Next** | **IQ3_S** | optimized | optimized | 1K - 256K (the model's limit) | [details](docs/rdna3/FLASH_NEXT.md) |
| Qwen3.8-Flash-Next | **UD-IQ4_XS** | optimized | optimized | 1K - 256K (the model's limit) | [details](docs/rdna3/FLASH_NEXT.md) |
| Qwen3.8-Flash-Next | **UD-Q4_K_XL** | optimized | optimized | 1K - 256K (the model's limit) | [details](docs/rdna3/FLASH_NEXT.md) |

Other upstream models and quantizations still run, but with upstream's untuned kernels.

> **New: up to 16 requests at once on two cards**, for Qwen4 UD-Q4_K_M and UD-IQ4_XS ([speed](#several-requests-at-once-2026-12-26),
> [how to run it](docs/rdna3/QWEN4.md#several-requests-at-once)). UD-Q8_K_XL follows in a later release. On one card, and with Flash-Next, requests are answered one after another.

**Tested setup:**
- Linux with ROCm 7.10 (the TheRock wheels).
- gfx1100 (RX 7900 XTX).
- rocWMMA headers at `1ab208f4`.

> [!CAUTION]
> **Windows is untested.** I don't have a Windows machine (and honestly, I hate Windows), so nothing here is built or
> measured on it. Windows builds are community-maintained (issue #25); reports and fixes are welcome.
> Other RDNA3 cards are untested too.

## Work in progress

Plans, not promises: the order can change, and nothing here has a date. Wishes and reports are welcome as [issues](https://github.com/nicejunjie/Strata-rdna3/issues).

| | What | What it brings |
|---|---|---|
| 🔨 **Being tested now** | Faster expert kernel for IQ3 / IQ2 files (from #53) | faster decode with UD-IQ3_XXS |
| | Batched expert loading on one card (#57, opt-in) | shorter engine start |
| ⏭️ **Next** | Several requests at once with UD-Q8_K_XL | today this works well with UD-Q4_K_M and UD-IQ4_XS only |
| | One set of fast kernels for all common GGUF types and mixes | other quantizations (#41) at full speed without tuning each file |
| | No engine restart when a parked conversation finds no VRAM (#48) | steadier long conversations on one card |
| 🔭 **Later** | Conversations over 256K tokens with several requests at once (#49) | 2 x 1M or 4 x 512K on two cards |
| | A drafter trained for long context | faster decode on long prompts, if it proves better |
| | Work split tuned by itself for two unequal cards | full speed when the cards differ in power limit or clock |
| | Several requests at once with Qwen3.8-Flash-Next | under study: its experts do not all fit in VRAM |

## Speed

### Qwen4-35B-A3B UD-Q4_K_M, UD-Q8_K_XL, UD-IQ4_XS and UD-IQ3_XXS (2026-12-21 / 12-22)

<p align="center"><img src="docs/media/rdna3/qwen4/context-sweep-q4-q8-iq4-iq3.png" width="100%" alt="Qwen4-35B-A3B UD-Q4_K_M, UD-Q8_K_XL, UD-IQ4_XS and UD-IQ3_XXS: prefill, English decode and code decode, 1 and 2 RX 7900 XTX, 1K to 1M input"></p>

| tokens/s | UD-Q4_K_M 1 GPU | UD-Q4_K_M 2 GPUs | UD-Q8_K_XL 1 GPU | UD-Q8_K_XL 2 GPUs | UD-IQ4_XS 1 GPU | UD-IQ4_XS 2 GPUs | UD-IQ3_XXS 1 GPU | UD-IQ3_XXS 2 GPUs |
|---|---|---|---|---|---|---|---|---|
| Prefill 16K / 256K / ≈1M | 7,053 / 6,298 / 4,068 | 11,945 / 11,106 / 8,097 | 5,439 / 4,385 / 3,049 | 9,708 / 9,232 / 6,802 | 7,066 / 6,217 / 4,011 | 11,971 / 11,116 / 8,088 | 6,804 / 5,971 / 3,890 | 11,836 / 10,935 / 8,029 |
| Decode, Python code, at 4K / 256K / ≈1M | 333 / 268 / 253 | 423 / 347 / 354 | 200 / 172 / 174 | 322 / 244 / 243 | 370 / 278 / 260 | 433 / 368 / 319 | 316 / 268 / 246 | 422 / 346 / 309 |
| Decode, English, at 4K / 256K / ≈1M | 243 / 209 / 193 | 307 / 280 / 256 | 146 / 128 / 130 | 230 / 183 / 182 | 253 / 214 / 203 | 324 / 270 / 264 | 255 / 195 / 193 | 310 / 255 / 252 |
| Time to first token, 4K / ≈1M prompt | 0.64 s / 258 s | 0.43 s / 130 s | 1.37 s / 344 s | 0.60 s / 154 s | 0.64 s / 262 s | 0.43 s / 130 s | 0.68 s / 270 s | 0.44 s / 131 s |

How these were measured:
- Release claude-20261221d-main, the same build the single-user profiles run. UD-IQ3_XXS was measured on 2026-12-22 on the same release.
- Median of 3 trials at every length.
- 256 output tokens, temperature 0, no prompt cache.
- Speculative drafting with DFlash2 (8 draft tokens) on 1 and 2 GPUs.
- The standard [`benchmarks/`](benchmarks/README.md) context sweep, prompt set v2. All 672 trials return the 3 audit numbers.

Changes since the 2026-12-14 chart:
- **Q8 is now UD-Q8_K_XL.** The earlier chart showed Q8_0. UD-Q8_K_XL (unsloth) keeps 250 dense projections in BF16. They run as BF16
  weights times FP32 activations (exact), so its dense layers read about twice the bytes of Q8_0's: decode is about 20% slower.
- **UD-IQ4_XS is new.** On one card it is the fastest quant for code.
- **UD-IQ3_XXS is new, measured to ≈1M.** It is the smallest file, but its IQ3 weights take more work to unpack,
  so it decodes a little below UD-IQ4_XS.
- **Decode is faster on most cells.** The main gains came from 8-column GEMV kernels that the compiler had slowed down (release 21d) and from
  experts that never fit getting a GPU path on one card (release 20f). Every reply is bitwise the same as before those changes.
- **2-GPU Q4 prefill at 16K reads 11,945 instead of 12,766.** The engine is not slower. The earlier figure came from a fast load; over many
  loads of the 12-14 build the median is about 11,950. 2-GPU UD-Q8_K_XL prefill also varies by up to 10% from load to load.

On 2 GPUs, UD-Q8_K_XL steps down between 128K and 192K. Above 128K its K/V no longer fits next to the BF16 weights and the experts, so some
experts are read from RAM.

On one GPU, UD-Q8_K_XL reads short prompts slowly: 822 tokens/s at 1K, rising to about 5,400 from 8K. The fix is planned.

### Qwen4-35B-A3B UD-Q6_K_XL (2026-12-15)

UD-Q6_K_XL (unsloth, 30 GB) keeps Q6_K experts and Q8_0 dense layers. Its quality is close to Q8_0's at 18% less size.
Measured 2026-12-15, same sweep: 1 GPU on release claude-20261215a-main, 2 GPUs on claude-20261214d-main.
Since 15a, one card computes its expert-cache misses exactly on the CPU (Q6_K weights x the same Q8_0 activation rows the GPU
rounds to) instead of reading them over PCIe: 1-GPU decode +9% to +17% (`STRATA_Q6_CPU_Q80=0` restores the GPU-only path).

| tokens/s | UD-Q6_K_XL 1 GPU | UD-Q6_K_XL 2 GPUs |
|---|---|---|
| Prefill 16K / 256K / ≈1M | 6,904 / 5,556 / 3,847 | 12,612 / 11,040 / 7,478 |
| Decode, Python code, at 4K / 256K / ≈1M | 261 / 206 / 218 | 351 / 312 / 250 |
| Decode, English, at 4K / 256K / ≈1M | 193 / 168 / 160 | 281 / 248 / 188 |
| Time to first token, 4K / ≈1M prompt | 0.71 s / 273 s | 0.41 s / 141 s |

Q8_0 on one GPU fits only about 6K of its 10K experts, so the expert cache warms up over the first requests. The first-request
numbers are included in the medians.

**Reproducible Q8 on one GPU (since release claude-20261216b-main).** On one card, expert-cache misses are computed by the CPU,
and which experts miss depends on timing. The CPU now computes those rows bitwise equal to the GPU's: the same summation order,
the same Q8_1 rounding, and the GPU's own `v_exp_f32`. That instruction is not correctly rounded; it differs from the exact
result by 1 ulp on 31,877,362 inputs. A table of those inputs is checked exhaustively against the card over all 2^32 values.
So one-card Q8_0 / UD-Q8_K_XL replies are the same on every run and with any draft setting. Decode speed is unchanged.

The table (159 MB) is made once per GPU architecture by [`tools/exp2tab`](tools/exp2tab/exp2tab.cpp), in 1-2 minutes on the card.
It is written to `$XDG_CACHE_HOME/strata/exp2-<arch>.bin`, or `~/.cache/strata/...`; `STRATA_EXP2_TABLE` names another path.
On first use the engine validates the table against every card and writes a stamp, so later starts check it in under 1 ms.
Without the table the engine prints a warning and keeps the earlier, non-reproducible rows. `STRATA_Q8_GPU_ORDER=0` turns the
feature off.

Two cases are not reproducible yet:
- 2-GPU Q8 above about 192K, where experts leave both cards; the fix is in progress.
- 1-GPU UD-Q6_K_XL beyond short contexts.

### Qwen3.8-Flash-Next (2026-12-01)

<p align="center"><img src="docs/media/rdna3/flash-next-combined.png" width="100%" alt="Qwen3.8 Flash-Next on 1 and 2 RX 7900 XTX: prefill, English decode and code decode for IQ3_S, UD-IQ4_XS and UD-Q4_K_XL, 1K to 256K input"></p>

| tokens/s at 32K | prefill, 1 / 2 GPUs | decode code, 1 / 2 GPUs | decode English, 1 / 2 GPUs |
|---|---|---|---|
| IQ3_S | 3,608 / 6,978 | 143 / 170 | 110 / 143 |
| UD-IQ4_XS | 3,558 / 7,034 | 125 / 169 | 92 / 129 |
| UD-Q4_K_XL | 3,688 / 6,322 | 92 / 151 | 75 / 121 |

### Several requests at once (2026-12-26)

Qwen4-35B-A3B on two cards.

<p align="center"><img src="docs/media/rdna3/qwen4/concurrency.png" width="100%" alt="Qwen4-35B-A3B on 2x RX 7900 XTX: decode tokens per second of 1 to 16 requests at once, UD-IQ4_XS and UD-Q4_K_M, prompts of 1K, 8K, 32K and 128K"></p>

| tokens/s, decode (with prompt reading) | 1 request | 4 at once | 8 at once | 16 at once |
|---|---|---|---|---|
| UD-IQ4_XS, 1K prompts | 381 (349) | 840 (721) | 1,167 (967) | 1,497 (1,200) |
| UD-IQ4_XS, 8K prompts | 370 (282) | 796 (474) | 1,117 (572) | 1,398 (644) |
| UD-Q4_K_M, 1K prompts | 356 (328) | 752 (655) | 1,066 (895) | 1,388 (1,126) |
| UD-Q4_K_M, 8K prompts | 338 (261) | 697 (432) | 986 (528) | 1,265 (606) |

- **The first number is decode speed**, all replies together. The number in brackets also counts the time spent reading the prompts. [All lengths](docs/rdna3/QWEN4.md#several-requests-at-once).
- **The same reply as alone.** With the same settings and the same conversation history, what else is running does not change a reply. In rare cases a conversation that had to
  make room and is read again later can continue differently.
- **More than fits waits in the queue.** Nothing is refused for lack of VRAM, but with many very long prompts the wait is long: of 16 requests with 128K prompts sent at once,
  the last one waits about 3.5 minutes for its first token (UD-IQ4_XS).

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
| Recommended OS settings (memlock, compaction, GPU power management) and what not to change | [docs/SYSTEM_SETUP.md](docs/SYSTEM_SETUP.md) |
| The benchmark package (frozen prompts, protocols) | [benchmarks/README.md](benchmarks/README.md) |
| Upstream Strata (install, models, app, agents) | [UPSTREAM_README.md](UPSTREAM_README.md) |

Branches: `main` is the release, `dev` the newest code, not fully tested. License: MIT, as upstream.
