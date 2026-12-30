# Qwen4-35B-A3B on RX 7900 XTX: details

<!-- [claude 12-13] moved from README.md unchanged (owner 12-13: front page = headlines only) -->

Back to the [front page](../../README.md).

## Exactness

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
> charts below (2026-12-11) are exact on one and two cards at every length, including one card above 64K.

## Build and tested setup

Branches: `main` is the release, `dev` the newest code, not fully tested. Tested build: Linux, ROCm 7.10 (TheRock
wheels `7.10.0a20251120` in the `.venv`), gfx1100 (RX 7900 XTX), rocWMMA headers at `1ab208f4`, AVX2 or AVX-512 CPUs.
Windows builds are community-maintained (issue #25); other RDNA3 cards and ROCm versions are untested here.

## One request at a time (v2.0.0)

The numbers behind the chart in the [README](../../README.md#qwen4-35b-a3b), measured 2026-12-26.

| tokens/s | UD-Q4_K_M 1 GPU | UD-Q4_K_M 2 GPUs | UD-Q8_K_XL 1 GPU | UD-Q8_K_XL 2 GPUs | UD-IQ4_XS 1 GPU | UD-IQ4_XS 2 GPUs | UD-IQ3_XXS 1 GPU | UD-IQ3_XXS 2 GPUs |
|---|---|---|---|---|---|---|---|---|
| Prefill 16K / 256K / ≈1M | 7,149 / 6,320 / 4,333 | 12,721 / 11,195 / 8,190 | 5,434 / 4,438 / 3,146 | 10,494 / 8,964 / 6,621 | 7,146 / 6,309 / 4,298 | 12,737 / 11,182 / 8,175 | 6,861 / 6,073 / 4,164 | 12,509 / 11,022 / 8,130 |
| Decode, Python code, at 4K / 256K / ≈1M | 349 / 270 / 253 | 484 / 440 / 342 | 202 / 171 / 171 | 324 / 249 / 234 | 348 / 298 / 266 | 468 / 458 / 356 | 398 / 322 / 280 | 506 / 385 / 363 |
| Decode, English, at 4K / 256K / ≈1M | 243 / 206 / 200 | 315 / 280 / 249 | 146 / 129 / 129 | 230 / 176 / 169 | 262 / 234 / 204 | 324 / 298 / 272 | 272 / 219 / 200 | 327 / 275 / 252 |
| Time to first token, 4K / ≈1M prompt | 0.63 s / 242 s | 0.41 s / 128 s | 1.38 s / 334 s | 0.53 s / 159 s | 0.63 s / 244 s | 0.41 s / 129 s | 0.68 s / 252 s | 0.42 s / 129 s |

How these were measured:
- Release v2.0.0, one request at a time.
- Median of 3 trials at every length.
- 256 output tokens, temperature 0, no prompt cache.
- Speculative drafting with DFlash2 (8 draft tokens) on 1 and 2 GPUs.
- The standard [`benchmarks/`](../../benchmarks/README.md) context sweep, prompt set v2. All 672 trials return the 3 audit numbers.

On 2 GPUs, UD-Q8_K_XL steps down between 128K and 192K. Above 128K its K/V no longer fits next to the BF16 weights and the experts, so some
experts are read from RAM.

On one GPU, v2.0.0 reads short prompts of UD-Q8_K_XL slowly (821 tokens/s at 1K): it copied every expert that is not in VRAM, about 1.2 s for any prompt.
Since v2.0.1 a prompt below about 4,000 tokens copies only the experts it uses. First token: 210 tokens 1,220 -> 395 ms, 970 tokens 1,247 -> 655 ms, 1,930 tokens
1,290 -> 845 ms, 3,700 tokens 1,353 -> 1,117 ms. The first prompt of a length after a start takes longer (970 tokens: 872 ms). The chart still shows v2.0.0.

## Qwen4-35B-A3B (UD-Q4_K_M) on one or two RX 7900 XTX, 1K to 1M tokens - 2026-12-11

> [!NOTE]
> **The long-context path is exact on one and two cards (`main`, 2026-12-10).** Replies are identical to the all-resident
> path on the 46-prompt set (1 GPU and 2 GPUs, each also forced onto the streamed K/V path), needles 4/4 and long-document
> QA 8/8. On 2026-12-10 and 12-11 the host
> kernel reported corrupted memory pages (`Bad page state`) around long one-card runs (prompts over ~500K). The cause was
> never proven. It has not come back in more than 120 measured one-card runs of 512K and ≈1M since 12-14. If you see
> `Bad page` in `dmesg`, please open an issue.

<!-- Every number in this section comes from these files (localLLM production/results/):
     perf-20261211/sweeps-final/{1gpu,tp}-{english,code}/n*-r*.json (symlinks, see merge_final.sh and charts/NOTES.md): 1 GPU =
       sweeps/sw-1gpu-* run with main c3869ba76 (build-q4lite md5 72f89eeb), 2 GPUs = sweeps/sw2-tp-* run with main be014fe3a
       (md5 60c284fc: the decode-start TP hand-over counted as prompt time); configs q4ctx/cfg/{1gpu,tp}-1m-grow.json; protocol
       ctxsweep-v1, runner of c3869ba76 (--conversation-cache-mib 0 --prompt-cache 0), 3 trials at every length;
       tables-final.md (per-length medians with the 12-10 and 12-07 deltas), charts/summary.md + source-data.csv;
     qwen4-social-20261210/sweeps-max (the 2026-12-10 data, baseline of charts/before-after.png). -->

| Qwen4-35B-A3B UD-Q4_K_M, tokens/s | 1 GPU | 2 GPUs (tensor parallel) |
|---|---|---|
| Prefill 16K / ≈64K / 256K / 512K / ≈1M | 7,107 / 7,017 / 6,269 / 5,421 / 4,015 | 12,791 / 12,320 / 11,128 / 10,153 / 7,718 |
| Time to first token, 1K / 2K / 4K prompt | 0.23 / 0.36 / 0.64 s | 0.18 / 0.25 / 0.40 s |
| Time to first token, 256K / ≈1M prompt | 42 s / 261 s | 24 s / 136 s |
| Decode, English prose, at 4K / ≈64K / 256K / ≈1M context | 237.3 / 225.4 / 211.6 / 180.1 | 311.1 / 303.1 / 259.3 / 206.2 |
| Decode, Python code, at 4K / ≈64K / 256K / ≈1M context | 320.8 / 267.5 / 241.1 / 198.8 | 400.8 / 357.1 / 309.5 / 251.8 |

Medians of 3 trials at every length (1K to ≈1M); prefill and time to first token are the mean of the English and code prompts
(time to first token at 256K / ≈1M = prompt / prefill rate). 2026-12-11 `main`; charts: `docs/media/rdna3/qwen4/`.

<p align="center"><img src="../media/rdna3/qwen4/context-sweep-combined.png" width="100%" alt="Qwen4-35B-A3B UD-Q4_K_M: prefill, English decode and code decode, 1 and 2 RX 7900 XTX, 1K to 1M input"></p>

**Long context: one config for every length.** Qwen4 runs up to its 1,048,576-token window on one card and on two (a real
1,048,064-token prompt, the three hidden codes returned). The configs use `--max-context 1048576 --kv-grow`: the K/V cache
grows with the conversation instead of being allocated for the whole window at load, so short prompts keep every expert
resident and there is no per-length setting to tune. Once the K/V no longer fits in VRAM (above ≈64K on one card) the
full K/V lives in host RAM and each layer's part is streamed to the GPU as it is needed; the replies are identical to the
all-resident path. Host RAM measured on 2026-12-10 (the machine has 128 GB): about 12 GiB at the peak on one card, about 57 GiB
with two cards at 1M (each card keeps its own K/V copy), so plan RAM for two cards at long windows. The cost is decode speed: on two cards 357 tok/s at 64K ->
252 at 1M (code), 303 -> 206 (English); on one card 268 -> 199 and 225 -> 180.

**How it was measured.** 2026-12-11. 2 GPUs: Strata-rdna3 `main` be014fe3a (`build-q4lite/strata`); 1 GPU: `main`
c3869ba76 (be014fe3a changes only how the two-card hand-over is timed, below). Served by `serve/` of `main`, with the run configs
[`docs/qwen4/strata-qwen4-best-1gpu.json`](../qwen4/strata-qwen4-best-1gpu.json) and
[`docs/qwen4/strata-qwen4-best-tp.json`](../qwen4/strata-qwen4-best-tp.json) (flags the same as the measured q4ctx configs
`1gpu-1m-grow.json` / `tp-1m-grow.json`: `--max-context 1048576 --kv-grow`). Both cards were reserved for every run, the
1-GPU runs included. Context sweep: the standard [`benchmarks/`](../../benchmarks/README.md) package (protocol `ctxsweep-v1`),
English and code prompts at 1K - 1,048,064 tokens, 3 trials at every length (median shown, band = trial range), 256 output
tokens, temperature 0, thinking off, **no prompt cache of any kind** (`--conversation-cache-mib 0 --prompt-cache 0`), INT8 K/V.
All 168 requests had the exact input length; one reply ended early (a 2-card English refusal at 96K, 194 tokens; kept);
154/168 returned all three hidden codes, the other 14 were refusals (the model declining to repeat the codes; one of them,
1-GPU English at 96K, is counted as a retrieval error by the classifier). The 96K English dip is those refusals.

Compared with 2026-12-10 (the `before-after.png` chart, median change over all lengths): prefill +2.5 % / +2.5 % (1 / 2 GPUs,
+19 % at 512K and +33 % at ≈1M from the exact QSA pre-filter), English decode +0.4 / +0.3 %, code decode -0.8 / +1.2 %.
The runner changed in between: the 2026-12-10 sweep left the prompt cache on, which reads every prompt in two parts (split
at its last turn); now a prompt is read in one piece. The arithmetic order of the prompt read differs, so some greedy replies
differ from the 12-10 ones (both exact), and with them the draft acceptance; decode tok/s at a single length moves by up to
±10 % with the reply (e.g. 1 GPU code at 4K 345 -> 321, 2 GPUs code at 512K 280 -> 301), while the time per verify window stays
within a few percent (it follows the window lengths the drafter proposes). A/B of the same build with both protocols: 1 GPU code 4K, prompt cache on: reply as on
12-10, 338 tok/s; off: 301-311 tok/s, a different reply. With the prompt read in one piece, two cards moved the prompt's K/V
to the tensor-parallel sessions at decode start and the engine counted it as decode (at ≈1M: 1.6 s, decode 98 instead of
252 tok/s); since be014fe3a it counts as prompt time, as it always did with the prompt cache on (it comes before the first
token either way): the time to the first token the client measures is unchanged (≈1M: 136.3 / 135.7 s
before, 136.1 / 136.2 s after, English / code) and the prefill rate at 192K and above now includes the move (≈1M: about
-1 %). This changes how the time is counted, not how fast anything runs.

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
  batches, 46-prompt set, needles and 16 long-context replies on 1 and 2 cards). Prefill +4 % at 192K, +19 % at 512K,
  +33 % at 1M (calls of 20,480+ indexer blocks; `STRATA_QSA_PREFILTER=0` turns it off).
- **QSA decode scorer, four lanes per key block (long contexts):** at decode every QSA layer scores all indexer blocks of
  the context for each row of the verify window. A wave now scores 8 blocks with 4 lanes each, in the same reduction
  order as the one-block-per-wave kernel it replaces, so the scores are bit-identical (1,776 harness cases, the window
  logits of a whole ≈1M run, 46-prompt set, needles and long-context replies on 1 and 2 cards). Scorer at ≈1M, 5 rows:
  457 -> 217 µs per layer; decode A/B: code at ≈1M +9 to +11 % on one and two cards, English at ≈1M +2 / +4 %, 256K +2 to
  +3 %, 32K and below unchanged (`STRATA_QSA_QUAD=0` turns it off). Added after the 2026-12-11 sweep above.
- **QSA decode selection through an int8 copy of the indexer keys (long contexts):** past 96K cells each QSA layer also
  keeps an int8 copy of its indexer keys (144 B per key block, ~36 MiB a layer at ≈1M, grown with the K/V). A window
  bounds every block's score from that copy, with a proven error bound, against a lower bound of the top-k threshold
  taken from the previous window's candidates; only the blocks that can still reach the top-k are scored again with the
  scorer's own arithmetic, and the top-k rule runs on those. So the selected blocks are the same (harness: every window
  identical on synthetic 1M contexts and on recorded keys; 46-prompt set, needles and long-context replies on 1 and 2
  cards). Selection at ≈1M: 2.9 -> 1.9 ms per window (all QSA layers, profiled). Decode A/B at ≈1M, two cards: code
  +9.5 %, English +10.4 % (3 pairs each); one card: code +2 %, English +5 % (the copy takes ~180 expert slots there);
  256K: two cards +1.5 %, one card unchanged (`STRATA_QSA_DPF=0` turns it off and frees the copy). Added after the
  2026-12-11 sweep above.
- **Two cards: K/V hand-over beside the prompt read (long prompts):** after a two-card prompt read, decode starts on
  the tensor-parallel sessions, which first took over every page of the prompt's host K/V (≈10.5 GiB at ≈1M). Now the
  read reports each chunk that is finished on both cards, and CPU threads copy those pages while the read goes on, so
  decode start copies only the last chunk's pages. Time to first token at ≈1M: code 144.2 -> 142.3 s (3 pairs), English
  143.6 -> 142.6 s (5 pairs); decode unchanged; replies identical (`STRATA_TP_PRECOPY_TP=0` turns it off).
- **Fix, two cards: decode exchange inbox race (2026-12-12):** the cards exchanged partial sums through two inbox
  slots used in turn. A send-only exchange does not wait for the peer, so after two of them a card could write the slot
  the peer was still reading. It showed as rare greedy-reply changes on two cards when one card ran late (host memory
  under load); with a delay injected before card 1's reads (test build), 2 slots changed every reply and 4 slots
  changed none. The exchange now rotates through 4 slots, and building a decode window aborts if a run of send-only
  exchanges could ever reach a slot still being read. No speed change; one-card runs and Qwen3.8-Flash-Next builds are
  unchanged.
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
- Build (`main`; ROCm and rocWMMA as in the [manual build](FLASH_NEXT.md)), with the Qwen4 shape compiled in:
  `cmake -S . -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON
  -DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 ...`
  (the rest of the flags as in that manual build), then `cmake --build build-q4lite --target strata`.
- Run configs: [`docs/qwen4/strata-qwen4-best-1gpu.json`](../qwen4/strata-qwen4-best-1gpu.json) (`--prefill 8192`, `--max-context 1048576 --kv-grow`) and
  [`docs/qwen4/strata-qwen4-best-tp.json`](../qwen4/strata-qwen4-best-tp.json) (`--tensor-parallel 2`,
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

## Q8_0

The `Q8_0` GGUF (unsloth, experts Q8_0 gate/up and down; 34 GB of experts against 20 GB for UD-Q4_K_M) runs on the same
engine. On one XTX about 6,000 of the 10,240 experts fit in VRAM, so 1-GPU decode is bound by PCIe misses.

| Change (12-13) | Result |
|---|---|
| Decode experts on the fused q4f kernel (`STRATA_Q4F_Q8`, default on; the q4lat tile bodies) | bitwise the generic Q8_0 kernels (replies identical 4K - 512K); TP ms/window -2.5 .. -7.6 % at 4K - 128K; 1 GPU unchanged |
| Prompt experts on the FP16 pair kernels (`STRATA_PF_Q8_PAIRS`, default on; was dequant + GEMM) | TP prefill 32K 4.6K -> 10.3K tok/s, 128K 5.5K -> 10.4K, 512K 4.7K -> 8.1K; 1 GPU 32K 3.6K -> 5.8K, 128K 3.55K -> 4.92K. FP16 activations (no int8 step); `tests/hip/pf_q8_parity.cpp` rel err 1.2e-3 against FP64 |
| One card: decode-time cache misses computed by the CPU pool (`STRATA_Q8_CPU_MISS`, default on for an all-Q8_0 pack; the CPU gets Q8_0 activation rows, the GPU kernel's rounding) | 1 GPU decode 86.7 -> ~125 tok/s (6 cells 4K - 128K, +40 - 47 %, every cell faster); 2 GPUs unchanged |
| Two cards, past 225K: the streamed K/V's tables take expert slots (480 / 684 a card at 1M); a card that lost more than 64 (`STRATA_Q8_VIRT_MAX`) reads them through the host rings instead of over PCIe at their virtual slots | 2 GPU decode 512K code 155 -> 242, English 133 -> 190; 1M code 82 -> 236, English 84 -> 190 tok/s; 256K and below the same replies and speed |

Q8_0 on one GPU fits only about 6K of its 10K experts, so the expert cache warms up over the first requests. The first-request
numbers are included in the medians.

**Reproducible Q8 on one GPU (since release claude-20261216b-main).** On one card, expert-cache misses are computed by the CPU,
and which experts miss depends on timing. The CPU now computes those rows bitwise equal to the GPU's: the same summation order,
the same Q8_1 rounding, and the GPU's own `v_exp_f32`. That instruction is not correctly rounded; it differs from the exact
result by 1 ulp on 31,877,362 inputs. A table of those inputs is checked exhaustively against the card over all 2^32 values.
So one-card Q8_0 / UD-Q8_K_XL replies are the same on every run and with any draft setting. Decode speed is unchanged.

The table (159 MB) is made once per GPU architecture by [`tools/exp2tab`](../../tools/exp2tab/exp2tab.cpp), in 1-2 minutes on the card.
It is written to `$XDG_CACHE_HOME/strata/exp2-<arch>.bin`, or `~/.cache/strata/...`; `STRATA_EXP2_TABLE` names another path.
On first use the engine validates the table against every card and writes a stamp, so later starts check it in under 1 ms.
Without the table the engine prints a warning and keeps the earlier, non-reproducible rows. `STRATA_Q8_GPU_ORDER=0` turns the
feature off.

One case is not reproducible yet: 1-GPU UD-Q6_K_XL beyond short contexts. (2-GPU Q8, where a reply could depend on when the experts a prompt
read had moved out were back, is fixed in v2.0.1: the same replies over 5 starts, and over 3 starts with 340K-token prompts.)

## UD-Q8_K_XL (2026-12-14)

unsloth's `UD-Q8_K_XL` (Q8_0 experts, BF16 dense and attention weights) replaced `Q8_0` as the 8-bit build here. The BF16 dense
weights leave less VRAM for the K/V and the expert cache than `Q8_0`. Numbers are in [One request at a time](#one-request-at-a-time-v200).

| Change | Result |
|---|---|
| Two cards: the K/V stays resident through 128K (`STRATA_Q4_TP_RESIDENT`, default 139264 cells), borrowing expert-cache slots; before, UD-Q8 streamed it from RAM past 84K | 96K / 128K prefill +11 %, code decode +14 % to +21 %; `Q8_0` and UD-Q4_K_M were already resident there (unchanged) |
| The lost-expert ring limit (`STRATA_Q8_VIRT_MAX`) applies to every tensor-parallel pair, not only all-Q8_0 packs | Q4 TP 1M the same replies and speed; Q6 TP 1M code 129 -> 238, English 102 -> 191 tok/s |
| Two cards: the prompt path's streamed ring is 96 slots when the pair holds every expert (it kept the TP default of 384; UD-Q8 is the one pack whose TP read borrows expert slots, 732 -> 503 per card at 8K). Once a request's K/V streams from RAM (past `STRATA_Q4_STREAM_AT`) the ring goes back to 384: that stream shares the PCIe link and the deeper ring is faster there. The start-up loan region stays sized for the default ring, and a loan can no longer start below the K/V's region (the first version did at 256K: non-finite logits, fixed the same day) | prefill 8K +8.5..9.5 %, 16K +2.6..5 %, 32K..64K +1.6 %, 1M unchanged; other quants unchanged; same replies (2026-12-20) |
| Experts that a prompt read moved out and that are on their way back are read at their virtual slots; only experts that stay out count for `STRATA_Q8_VIRT_MAX` (v2.0.1) | replies no longer depend on the copies' timing; first token at 256K / 512K +0.2 to 0.4 %, decode unchanged |
| The hyper-connection read in one launch also with a BF16 up matrix (`STRATA_GR_ONCE_UF`, from 4 rows on; 0: off), and BF16 products read their weights once for 9 to 16 rows (`STRATA_BF16_MAP_WIDE`) (v2.0.1) | two cards, 4 concurrent requests, decode only / with prompt reading: 8K 421 -> 474 / 277 -> 299 tok/s, 32K 412 -> 462 / 149 -> 157 tok/s; one request at a time unchanged. The sums are added in the order the other quants use, so single replies can differ from v2.0.0's by rounding |
| One card: a prompt part below a length set at start-up (4,096 tokens here; `STRATA_PREFILL_COLD_MIN`, 0: never) copies only the experts its tokens route to (v2.0.1). The length follows from how many experts do not fit; packs that fit (nearly) all keep the old way | numbers in [One request at a time](#one-request-at-a-time-v200); the same replies over 3 starts |

**Concurrent requests with UD-Q8_K_XL (v2.0.1).** Two cards hold 4 requests at once at 64K tokens a request; more requests queue. With 128K or 256K a request
they run one at a time, because the K/V would push experts out of VRAM. The start-up self-test finds this by itself.

## UD-Q6_K_XL (2026-12-15)

unsloth's `UD-Q6_K_XL` (Q6_K experts, Q8_0 dense, 30 GB). KL divergence against BF16: 0.032 (wiki) / 0.022 (code), about
`Q8_0`'s (0.030 / 0.021) at 18 % less size.

Measured 2026-12-15, same sweep: 1 GPU on release claude-20261215a-main, 2 GPUs on claude-20261214d-main.

| tokens/s | UD-Q6_K_XL 1 GPU | UD-Q6_K_XL 2 GPUs |
|---|---|---|
| Prefill 16K / 256K / ≈1M | 6,904 / 5,556 / 3,847 | 12,612 / 11,040 / 7,478 |
| Decode, Python code, at 4K / 256K / ≈1M | 261 / 206 / 218 | 351 / 312 / 250 |
| Decode, English, at 4K / 256K / ≈1M | 193 / 168 / 160 | 281 / 248 / 188 |
| Time to first token, 4K / ≈1M prompt | 0.71 s / 273 s | 0.41 s / 141 s |

| Change | Result |
|---|---|
| Q6_K on the gate/up side of the fused FP16 prompt pair kernels (before: Q6 prefill fell back to the pipe path) | TP prefill 4K 3.6K -> 10.0K, 16K 6.4K -> 12.7K, 64K 8.1K -> 12.3K tok/s; 1 GPU 4K 4.2K -> 5.7K, 16K 5.1K -> 6.9K |
| One card: decode-time cache misses computed by the CPU pool (`STRATA_Q6_CPU_Q80`, default on for an all-Q6_K pack). The CPU kernel multiplies the Q6_K weights by the same Q8_0 activation rows the GPU kernel rounds to (rel. err 5.8e-6 against ggml's dequantized dot) | 1 GPU decode code 230 / 179 / 190 -> 261 / 206 / 218, English 177 / 147 / 153 -> 193 / 168 / 160 at 4K / 256K / 1M; prefill unchanged |
| Two GPUs, prompts of ~800 - 2,000 tokens: the TP prompt read takes parts from 512 tokens, and the Q6 config sets `STRATA_TP_PREFILL_MIN=769` (2026-12-20). A 1,024-token prompt is a 1,023-token part, which the TP read declined; it fell back to the layer pipe, which on this pack streams the experts the two cards do not hold from RAM | 2 GPUs 1K prefill 1.4K -> 5.6K tok/s; replies identical, decode unchanged. Q4 / Q8 keep their paths (TP at 1K is 4% slower there) |
| Two GPUs, prompts of 256 - 1,023 tokens (2026-12-20, e263484db): the plan sent such a part to the TP read with a chunk below 1,024 tokens, which the TP read declined - the part ran on the layer pipe, whose ~550 ms of expert copies from RAM (about 2,900 per prompt on this pack; UD-Q4_K_M: 28) set a floor under every short Q6 prompt.  A one-chunk part now keeps a 1,024-token chunk, TP parts start at 256 tokens, and the Q6 config sets `STRATA_TP_PREFILL_MIN=256` | 2 GPUs ~344 / ~658 / ~1,041-token prompts 650 / 678 / 225 -> 185 / 199 / 225 ms.  Replies of 256 - 1,023-token prompts change once (the TP read's summation order; the 1K row above said "replies identical": that gate compared sampled replies - corrected).  Q8 keeps its pipe there (TP 265 / 285 vs 200 / 241 ms) |

As with `Q8_0` on one card, which expert runs on the CPU depends on the cache's history, so replies are exact but not
bit-identical from run to run; `STRATA_Q6_CPU_Q80=0` gives the GPU-only path.

## Two cards: hardware queues (2026-12-20)

A tensor-parallel pair needs 7 or more HIP hardware queues a card. With HIP's default of 4 (`GPU_MAX_HW_QUEUES` unset) the
first decode window hung; the engine now raises a TP launch below 7 to 8 before HIP starts (the shipped configs set 8).

## Reproducible replies: frozen draft-policy costs (2026-12-20)

The logits of a verify window depend on its size (its kernels' column paths), so which windows are verified decides the reply.
The server's draft policy chose suffix / lookup windows from measured round times, so CPU load or a slow load state changed the
reply of the same request (UD-Q8 two cards, 256K: three runs under load, three replies).  Its window costs are now a fixed shape -
this card's measured round cost by window size, +11..12 % a row on one card and two, code, English and copying
(`{1, 1.11, 1.23, 1.34, 1.48, 1.62, 1.68, 1.85}`) - and every choice follows the token stream alone: the same requests in the same
order give the same replies under any load.  Suffix drafts stay (copying a 4K-token file: 500 vs 395 tok/s without them).

| Switch | Default | Meaning |
|---|---|---|
| `STRATA_SPEC_FROZEN` | on | `0`: the measured costs (before 2026-12-20) |
| `STRATA_SPEC_SHAPE` | the shape above | relative round cost of windows of 1..8 rows, comma-separated |
| `STRATA_SPEC_COST_LOG` | off | `1`: print the measured round ms per window size after each request (data for the shape) |

`benchmarks/` context-sweep: `--warmups N` sends exactly N warm-up requests.  Without it the count follows the measured speed (until
two agree within 5 %), and the engine learns across requests, so replies of two runs compare only with a fixed count.

## Optional shared-expert WMMA on one RX 7900 XTX

Set `STRATA_Q4_RSHARED_WMMA=1` before starting the engine to try 16-row integer WMMA tiles in
the fused resident router and shared expert. The switch is off by default. It applies to 5–8
verification columns, 2048 input and output features, 512 hidden features and exactly one visible
HIP device (gfx1100). Partial and peer-send plans keep the existing path. `STRATA_Q80_WMMA=0`
also disables these tiles. A column here is a token in a launch. The number of simultaneous
requests can be different.

To check a HIP `q4_lite` build, replace `build` with its build directory. The test uses synthetic
inputs and needs no model. It checks which grid HIP captured, routing, and bitwise agreement
with the separate shared-expert kernels for widths 1–8. Set `Q4S_BENCH=1` to time the fused
launch in isolation.

```sh
cmake --build build --target hip_q4_shared_test
STRATA_Q4_SHEXP_ROWS=8 STRATA_Q4_RSHARED_WMMA=0 build/hip_q4_shared_test --scalar
STRATA_Q4_SHEXP_ROWS=8 STRATA_Q4_RSHARED_WMMA=1 build/hip_q4_shared_test --wmma
```

## Concurrent requests

Two cards, UD-Q4_K_M and UD-IQ4_XS, up to 16 concurrent requests, each with up to 256K tokens. (UD-Q8_K_XL: see [its section](#ud-q8_k_xl-2026-12-14).)

**Run it.** [`docs/qwen4/strata-qwen4-parallel-tp.json`](../qwen4/strata-qwen4-parallel-tp.json) is the two-card config plus:

| Option | What it does |
|---|---|
| `--batch 16` | up to 16 concurrent replies; more requests wait in the queue, none is refused |
| `--batch-context 262144` | the longest conversation of one request |
| `--batch-draft DIR` | a small draft layer for each reply when more than 4 run. Without it everything works, but 5 and more replies are slower |
| `--schedule NAME` | who goes first; `balanced` is the default here ([BATCHING.md](../BATCHING.md#who-goes-first---schedule)) |

The draft layer is made once, about 0.5 GB:

```bash
python tools/mtp_fetch.py fetch --model qwen4 --out mtp-fetch
python tools/mtp_pack.py --src mtp-fetch --experts q4_0 --out mtp-q4_0.gguf
python tools/mtp_rt.py --gguf mtp-q4_0.gguf --out /models/qwen4-35b-a3b/mtp-batch
```

**How fast.**

| tokens/s, decode (with prompt reading) | 1 request | 2 concurrent | 3 concurrent | 4 concurrent | 8 concurrent | 16 concurrent |
|---|---|---|---|---|---|---|
| UD-IQ4_XS, 1K prompts | 381 (349) | 548 (487) | 726 (630) | 840 (721) | 1,167 (967) | 1,497 (1,200) |
| UD-IQ4_XS, 8K prompts | 370 (282) | 528 (365) | 706 (441) | 796 (474) | 1,117 (572) | 1,398 (644) |
| UD-IQ4_XS, 32K prompts | 372 (170) | 505 (191) | 668 (210) | 759 (217) | 1,018 (234) | 1,228 (247) |
| UD-IQ4_XS, 128K prompts | 364 (60) | 456 (61) | 531 (62) | 598 (62) | 749 (57) | 794 (56) |
| UD-Q4_K_M, 1K prompts | 356 (328) | 508 (454) | 691 (603) | 752 (655) | 1,066 (895) | 1,388 (1,126) |
| UD-Q4_K_M, 8K prompts | 338 (261) | 463 (330) | 618 (400) | 697 (432) | 986 (528) | 1,265 (606) |
| UD-Q4_K_M, 32K prompts | 361 (163) | 485 (182) | 643 (199) | 686 (202) | 934 (219) | 1,171 (227) |
| UD-Q4_K_M, 128K prompts | 356 (59) | 456 (57) | 532 (56) | 593 (56) | 617 (52) | 664 (50) |

The same 16 different prompts at every point (15 with 3 concurrent; 8 code, 8 prose), up to 768 output tokens each, temperature 0, no prompt cache. Mean of 2 runs
(3 for UD-Q4_K_M at 128K with 2 to 4 concurrent: decode there varies by up to 15 % from run to run). The prompts are 1.0K, 7.5K, 30K and 122K tokens long. Measured 2026-12-25/26, 2x RX 7900 XTX.
Run the same test on your cards ([what it does](../../benchmarks/README.md#concurrency-concurrency-v1); `--lengths 1K --streams 1,4,16` is a short run):

```bash
PYTHONPATH=benchmarks python -m strata_benchmarks concurrency --config docs/qwen4/strata-qwen4-parallel-tp.json --out results/concurrency
```

It sends the same prompts as the runs above and computes the speeds the same way.
To run replies to a fixed length yourself, start the engine with `--eos-ids 999999999` and the server with `STRATA_BENCH_NO_EOS=1`. A request's own `ignore_eos: true` works too, but it bans the end tokens in every step and costs about 10 % of the decode speed at 16 concurrent (UD-Q4_K_M, 1K). Ordinary requests do not pay that.
Prompts are read one after another, not together. With long prompts most of the time is reading, so the number in brackets does not grow with more requests; at 128K it falls a little.

**Against Radiance 2.13.0**, on one and the same second machine (2x RX 7900 XTX): our UD-IQ4_XS, its IQ4R-V4 with MTP. Mean of 6 alternating rounds, ours ahead in every round.
The two are different 4-bit formats; answer quality was not compared.

| tokens/s, decode (with prompt reading) | Strata-rdna3 | Radiance |
|---|---|---|
| 1K prompts, 4 concurrent | 752 (621) | 656 (568) |
| 1K prompts, 8 concurrent | 1,062 (836) | 969 (798) |
| 1K prompts, 16 concurrent | 1,333 (1,008) | 1,248 (976) |
| 8K prompts, 4 concurrent | 733 (417) | 587 (296) |
| 8K prompts, 16 concurrent | 1,247 (524) | 990 (386) |

**How it behaves.**
- **One K/V pool for all requests.** Nothing is reserved per request: one 256K conversation or sixteen short ones use the same memory. When it is full, conversations
  take turns; those that wait are kept in host RAM. It gets slower then, but no request fails.
- **Same reply as alone.** With the same settings and the same conversation history a request gets, bit for bit, the reply it would get alone, also with sampling and a
  seed (1 or higher; a seed of 0 counts as none). One exception: when an idle conversation had to make room and is read again later, its next reply can differ in rare cases.
- **Waiting under heavy load.** With the cards busy all the time, the first token of a new request can take 2 to 3 minutes, more under overload. Short requests go first;
  a long prompt cannot be passed for ever.
- **JSON mode checks, it does not force.** `response_format` replies are checked; a reply that is not valid JSON ends with the error `structured_output_failed`.

## Vision (2026-12-14)

Image input uses upstream's own vision tower (`strata-vision` with the model's mmproj, resident on the CPU), on every Qwen4
quant. Real-use tests read bar-chart values and error screenshots on 1 and 2 GPUs.
