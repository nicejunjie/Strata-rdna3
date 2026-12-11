# Strata-rdna3

**[Strata](https://github.com/Niko1221/Strata) tuned for AMD RDNA3 (RX 7900 XTX, gfx1100), one or two cards.**

Upstream documentation - what Strata is, install, models, the app, agents, troubleshooting: **[UPSTREAM_README.md](UPSTREAM_README.md)** (unchanged from upstream, with its translations).

> [!NOTE]
> **This is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) tuned for AMD RDNA3 (RX 7900 XTX, gfx1100).**
> This page describes what the fork adds and how fast it runs. **The upstream Strata README (install, models, app, agents) is unchanged in [UPSTREAM_README.md](UPSTREAM_README.md).**
>
> **Benchmarks:** every number this fork publishes comes from the standard benchmark package in [`benchmarks/`](benchmarks/README.md) (English and code context sweep, the official `strata_bench` with a pinned workload, the 46-prompt A/B; frozen prompts, results carry the protocol id and engine hash).

> [!IMPORTANT]
> **Exact by design: no speed bought with answer quality (Qwen4-35B-A3B).** Every expert is computed (no expert
> skipping or rerouting), weights run at the GGUF's own precision, the K/V cache stays int8 as in upstream, and no
> step takes a lower-precision shortcut (no int8 attention, no 4-bit V cache, no CPU re-quantization of experts).
> Before an engine change ships it must reproduce the reference replies token for token on a 46-prompt set plus
> long-context needle tests. Several fast engines for these cards gain part of their speed from such shortcuts; this
> fork does not. The int8 hyper-connection switches `STRATA_GR_RDNA_Q8` / `STRATA_GR_RDNA_A8` are on by default on
> gfx1100: on Qwen4 `Q8` reads the GGUF's own Q8_0 hyper-connection weights as stored (off: BF16 copies of them), and
> `A8` gives those products q8_1 int8 activations, as the decode's other quantized matrices get (off: FP32 activations). Off,
> 11 of 46 replies differ in wording (`A8=0` alone: 9 of 46). For a
> Flash-Next pack whose hyper-connection tensors are not Q8_0 they re-quantize - set both to `0` there. The Qwen4
> charts below (2026-12-10) are exact on one and two cards at every length, including one card above 64K.

> [!TIP]
> **Install with an AI agent, not by hand.** This fork is built from source (ROCm, rocWMMA headers, gfx1100 build flags)
> and its speed depends on per-setup environment switches, the model/quant, context window and one- vs two-card
> layout. A coding agent (Claude Code, Codex, Cursor, ...) does this faster and more reliably than following the steps
> manually, and it can measure and tune the result on your own PC. Paste this into it:
>
> ```text
> Install and tune Strata-rdna3 on this PC: https://github.com/nicejunjie/Strata-rdna3 . Start with rdna3/README.md:
> it goes from a clean Linux install to a working setup (pinned versions, engine build for gfx1100 with rocWMMA,
> ready configs in rdna3/configs/ launched with rdna3/run.py). Check my GPUs (RX 7900 XTX count), RAM and disk and
> pick the config that fits; the full command lines are in docs/RDNA3_SETTINGS.md, model download and server details
> in docs/AI_SETUP.md. Then measure with rdna3/bench.py against rdna3/reference.json (or the suite in benchmarks/),
> and tune the context window and switches until my numbers match. Tell me what you changed and the final speeds.
> ```

## RDNA3 / RX 7900 XTX fork

Branch: `main` is the only branch and is what the numbers were measured on. Tested build: Linux, ROCm 7.10 (TheRock
wheels `7.10.0a20251120` in the `.venv`), gfx1100 (RX 7900 XTX), rocWMMA headers at `1ab208f4`, AVX2 or AVX-512 CPUs.
Windows builds are community-maintained (issue #25); other RDNA3 cards and ROCm versions are untested here.

### Qwen4-35B-A3B (UD-Q4_K_M) on one or two RX 7900 XTX, 1K to 1M tokens - 2026-12-10

> [!NOTE]
> **The long-context path is exact on one and two cards (`main`, 2026-12-10).** Replies are identical to the all-resident
> path on the 46-prompt set (1 GPU and 2 GPUs, each also forced onto the streamed K/V path), needles 4/4 and long-document
> QA 8/8. Known open issue: on a few long one-card runs (>~500K prompts) the host kernel reported a corrupted free page
> (`Bad page state`); not reproduced since and still under investigation - on one card, prefer prompts under ~500K until
> it is closed.

<!-- Every number in this section comes from these files (localLLM production/results/):
     qwen4-social-20261210/sweeps-max/{1gpu,tp}-{english,code}/n*-r*.json (symlinks, see merge_max.sh and NOTES.md: sources per cell in
       q4reg-20261210/sweeps/new-* and the single-cell runs q4reg-20261210/p/*, vh/ab2-1gpu-gtt), ONE engine: main 0bf43c34e, build-q4lite
       strata sha256 cdd0fd2b, configs q4ctx/cfg/{1gpu,tp}-1m-grow.json; protocol ctxsweep-v1; charts/summary.md + source-data.csv (the
       chart's medians), numbers.md (per-length table), audit.txt (curve audit);
     qwen4-social-20261208/ (the 2026-12-08 data, comparison baseline of charts/before-after.png).
     2026-12-11 prefill 256K/512K/1M + long TTFT row: qsa-wmma-20261210/sweeps/rb-{1gpu,tp}-{code,english}-262144 (rebased build),
       sweeps/sw-pf-{1gpu,tp}-{code,english}-{524288,1048064} (mean of code+english; the rebased gate rb-1gpu-code-524288 5,359 and
       rb-tp-code-1048064 7,747 agree within 0.2 %); configs q4ctx/cfg/{1gpu,tp}-1m-grow-cc0.json. -->

| Qwen4-35B-A3B UD-Q4_K_M, tokens/s | 1 GPU | 2 GPUs (tensor parallel) |
|---|---|---|
| Prefill 16K / ≈64K / 256K / 512K / ≈1M | 7,059 / 6,978 / 6,130 / 5,376 / 3,983 | 12,705 / 12,282 / 11,111 / 10,124 / 7,741 |
| Time to first token, 1K / 2K / 4K prompt | 0.24 / 0.38 / 0.65 s | 0.19 / 0.26 / 0.41 s |
| Time to first token, 256K / ≈1M prompt | 43 s / 263 s | 24 s / 135 s |
| Decode, English prose, at 4K / ≈64K / 256K / ≈1M context | 243.4 / 227.2 / 200.6 / 165.6 | 303.2 / 300.2 / 263.2 / 214.7 |
| Decode, Python code, at 4K / ≈64K / 256K / ≈1M context | 345.3 / 271.6 / 255.1 / 164.3 | 410.6 / 352.7 / 301.3 / 229.8 |

Medians; prefill and time to first token are the mean of the English and code prompts. Up to ≈196K every number is a median of
3 trials; 256K and above is 1 trial (two cards, code at 256K: 3). 2026-12-10 `main`; charts: `docs/media/rdna3/qwen4/`.
The prefill values at 256K / 512K / ≈1M and the long time-to-first-token row are newer than the charts (2026-12-11, `main` with the
exact QSA pre-filter, 1 trial each; time to first token = prompt / prefill rate); the charts still show the 2026-12-10 build.

<p align="center"><img src="docs/media/rdna3/qwen4/context-sweep-combined.png" width="100%" alt="Qwen4-35B-A3B UD-Q4_K_M: prefill, English decode and code decode, 1 and 2 RX 7900 XTX, 1K to 1M input"></p>

**Long context: one config for every length.** Qwen4 runs up to its 1,048,576-token window on one card and on two (a real
1,048,064-token prompt, the three hidden codes returned). The configs use `--max-context 1048576 --kv-grow`: the K/V cache
grows with the conversation instead of being allocated for the whole window at load, so short prompts keep every expert
resident and there is no per-length setting to tune. Once the K/V no longer fits in VRAM (above ≈64K on one card) the
full K/V lives in host RAM and each layer's part is streamed to the GPU as it is needed; the replies are identical to the
all-resident path. Host RAM measured on 2026-12-10 (the machine has 128 GB): about 12 GiB at the peak on one card, about 57 GiB
with two cards at 1M (each card keeps its own K/V copy), so plan RAM for two cards at long windows. The cost is decode speed: on two cards 353 tok/s at 64K ->
230 at 1M (code), 300 -> 215 (English); on one card 272 -> 164 and 227 -> 166.

**How it was measured.** 2026-12-10, one engine for every cell: Strata-rdna3 `main` 0bf43c34e (`build-q4lite/strata`,
sha256 cdd0fd2bb626, built from engine commit 2acf84981), served by `serve/` of `main`, with the run configs
[`docs/qwen4/strata-qwen4-best-1gpu.json`](docs/qwen4/strata-qwen4-best-1gpu.json) and
[`docs/qwen4/strata-qwen4-best-tp.json`](docs/qwen4/strata-qwen4-best-tp.json) (flags the same as the measured q4ctx configs
`1gpu-1m-grow.json` / `tp-1m-grow.json`: `--max-context 1048576 --kv-grow`). Both cards were reserved for every run, the
1-GPU runs included. Context sweep: the standard [`benchmarks/`](benchmarks/README.md) package (protocol `ctxsweep-v1`),
English and code prompts at 1K - 1,048,064 tokens, 3 trials per length up to ≈196K (and 2-card code at 256K), 1 trial
otherwise (median shown, band = trial range), 256 output tokens, temperature 0, thinking off, **no prompt cache**, INT8 K/V.
All 146 requests had the exact input length; 4 replies ended early (three English refusals at 96K, 79 / 95 / 223 tokens, and
one 1-GPU code reply at 1M, 239 tokens; kept and flagged); 135/146 returned all three hidden codes, the other 11 were
refusals (the model declining to repeat the codes; no retrieval errors). The 96K English dip is those refusals (the
2026-12-08 chart has the same dip). The 2-card/1-card decode ratio is 1.2-1.5x at every length. Compared with the
2026-12-08 release (the `before-after.png` chart, median change over all lengths): prefill +0.9 % / +1.6 % (1 / 2 GPUs),
English decode +0.2 / +2.1 %, code decode +0.7 / +1.3 %; 1 GPU above 64K is now exact (the 12-08 cells were not and are
drawn dotted and left out of the median). Open item, left as is: two-card decode at 131K-262K reads 4-6 % below 2026-12-08
(code 131K -4 %, 262K -4 %; English 262K -6 %).

**What makes it fast** (each change was measured on its own, A/B against the build before it):
- **DFlash2 speculative decoding:** a 5-layer Q8_0 block drafter drafts 8 tokens from the target's block-input taps; the
  block is cut where the draft confidence falls below 0.35, and one verify window checks it.
- **Tensor parallel on two cards:** every layer runs on both cards (attention by head, routed experts by expert id); the
  two all-reduces of a layer are done by the kernels that produce the data; prompts are read tensor parallel too, on
  resident K/V.
- **Fused decode kernels for the q4_lite shape:** a persistent routed-expert kernel (gate/up, SwiGLU and down in one
  launch), fused GDN and QSA graph nodes, a fused drafter, top-k + expert plan in one launch, split-load Q8_0 GEMVs that
  issue every weight load before the first dot product.
- **Own-packet dispatch:** the verify window and the drafter round are replayed from AQL packets the engine writes into
  the stream's own queue instead of `hipGraphLaunch`; the few kernels that need it take the memory acquire themselves.
- **Exact pre-filter for QSA block selection (long prompts):** a cheap FP16 one-product WMMA score with a proven error
  bound discards blocks that cannot reach the top-k; only the remaining candidates are rescored with the production
  scorer's arithmetic and the same top-k rule, so the selected blocks are unchanged (verified bit-identical: recorded
  batches, 46-prompt set, needles and 16 long-context replies on 1 and 2 cards). Prefill +4 % at 196K, +19 % at 512K,
  +33 % at 1M (calls of 20,480+ indexer blocks; `STRATA_QSA_PREFILTER=0` turns it off).
- **Prompt path:** thin GEMMs moved from hipBLASLt to WMMA kernels, paired prompt attention, io_uring reads of the PLE
  table for new prompts, a fixed HIP queue order, two cards read every prompt of 2,048+ tokens tensor parallel, and on
  one card every prompt chunk streams (no CPU share).

**Exactness.** Every decode optimization is bit-exact: each has an off switch, and greedy replies are identical with it
on and off (46-prompt set, thinking on and off, long-context needles); against the previous release the 46 replies are
identical on 1 and 2 GPUs. No expert is skipped and no weight or activation is quantized further than the model file
and INT8 KV. One prompt-path change is not bit-identical to the path it replaced: on one card a short prompt chunk now
reads through the FP16 prompt path instead of the int8-activation path (the finer of the two); 2 of 8 long-document
replies changed wording (equivalent). Two cards add up partial results in a different order than one, so 1-GPU and
2-GPU replies can differ in the last bits, as with any change of summation order; the same holds when a prompt switches
between the layer-split and the tensor-parallel prompt path (2K and 4K prompts on two cards since this release).

**Reproduce it.**
- Build (`main`; ROCm and rocWMMA as in the manual build below), with the Qwen4 shape compiled in:
  `cmake -S . -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON
  -DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 ...`
  (the rest of the flags as below), then `cmake --build build-q4lite --target strata`.
- Run configs: [`docs/qwen4/strata-qwen4-best-1gpu.json`](docs/qwen4/strata-qwen4-best-1gpu.json) (`--prefill 8192`, `--max-context 1048576 --kv-grow`) and
  [`docs/qwen4/strata-qwen4-best-tp.json`](docs/qwen4/strata-qwen4-best-tp.json) (`--tensor-parallel 2`,
  `--prefill 16384`, `--max-context 1048576 --kv-grow`, `GPU_MAX_HW_QUEUES=8`); both draft with DFlash2 (`--spec 8 --draft-conf 0.35`, block-input taps).
  Paths are the maintainer's (models under `/models/qwen4-35b-a3b`). The published GGUF is llama.cpp's layout (merged
  `attn_qkv_gate` / `ssm_beta_alpha` / `hc_*_down_inject`, the MTP block in the trunk); make the trunk GGUF once with
  `python tools/qwen4_split_gguf.py --gguf Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --out qwen4-35b-a3b-trunk40.gguf`
  (byte-exact row slices, no re-quantization; `--ple-gguf` stays on the original shard), then the expert pack and
  profile with `tools/iq_pack.py` and `tools/make_profile.py`; the drafter packed from the
  Qwen4-35B-A3B DFlash2 checkpoint with `tools/dflash2_pack.py`, and `draft_vocab_full.bin` = the identity map of all
  248,320 token ids (int32).
- Long context: the same configs cover every length (`--max-context 1048576 --kv-grow`); sweep the long lengths with
  `--lengths 98304,131072,196608,262144` (3 trials) or `--lengths 524288,1048064 --repeats 1 --rotate-repeats` (the frozen
  prompts are in `benchmarks/prompts/Qwen4`).
- Slower than the charts? `python3 rdna3/doctor.py --config <your config> --log <engine log>` checks the usual causes
  (experts not all in VRAM, model files larger than RAM, a hipBLASLt table rejected for its version, PCIe link and probe,
  the VRAM reserve) without starting anything. On one card the engine also warns at startup when the expert cache holds
  fewer than all 10,240 experts.
- Benchmarks (from the repo root, `benchmarks/` on `PYTHONPATH`):

```bash
python -m strata_benchmarks context-sweep --family Qwen4 --text english --config docs/qwen4/strata-qwen4-best-tp.json \
  --exe build-q4lite/strata --quant UD-Q4_K_M --model-label "Qwen4-35B-A3B UD-Q4_K_M" --out results/tp-english   # also --text code, and the 1gpu config
python -m strata_benchmarks chart --dir results --out results/charts --release <name> --panel-label "Qwen4-35B-A3B UD-Q4_K_M"
python -m strata_benchmarks strata-bench --config docs/qwen4/strata-qwen4-best-tp.json --long --out results/bench-tp
```

### Qwen3.8-Flash-Next (2026-12-01)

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

