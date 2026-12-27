# Strata standard benchmarks

One place for the measurements we publish and decide with. A few suites, one set of frozen inputs, one metadata block in every result file.
Everything here is Python and data: no engine change, no dependency on a router. It runs against a **Strata run config** (the suite starts its own
server from this repo's `serve/server.py`) or, for the context sweep, any **OpenAI-compatible endpoint** that is already running.

```
python -m strata_benchmarks <suite> ...        (run from this folder, or put benchmarks/ on PYTHONPATH)
```

| suite | what it measures | use it for |
|---|---|---|
| `context-sweep` | prefill tok/s, TTFT, decode tok/s on **English prose** and on **Python code**, draft tokens offered / accepted, tokens per window, for 8-9 input lengths | **published numbers**, charts, release-to-release tables |
| `concurrency` | total decode tok/s, with and without prompt reading, at 1 to 16 concurrent requests and 4 prompt lengths; replies compared with the same prompt alone | **published concurrency numbers** |
| `strata-bench` | `tools/strata_bench.py` (chat, 4K / 16K prompt, coding-agent session, `--long`, `--clients`) with a pinned nonce and corpus | the number a user gets from `BENCH.bat`; agent-session decode |
| `ab-window` | 46 fixed prompts, greedy, **ms per verify window**, replies identical?, drafts | **change-by-change A/B decisions** (keep / drop a kernel or setting) |

Decision rule of thumb: an engine change is judged on `ab-window` (ms/window, same exe noise about 1 %, replies must stay identical unless the change is meant
to alter them); it is *reported* with `context-sweep` (and `strata-bench` for agent sessions). Never publish an `ab-window` number as a speed claim: its
prompts are short.

## Result metadata (every JSON)

`meta` (also written as `meta.json` next to the cells): `protocol` (`ctxsweep-v1`, `stdbench-v1`, `abwindow-v1`), `suite`, `family`, `tool_git_sha` (HEAD of the repo
holding this package, `+modified-tool-files` when `benchmarks/` is dirty), `tool_pinned_source` (a vendored copy names its Strata-rdna3 commit in
`benchmarks/PINNED.txt`), `inputs_sha256` (prompt texts, or the corpus folder), `engine` + `engine_sha256`, `config` (the run config as started).
A result without a matching `protocol` and `inputs_sha256` is not comparable with another one.

## context-sweep (`ctxsweep-v1`)

```
python -m strata_benchmarks context-sweep --family Qwen4 --text english|code --config strata-qwen4-best-tp.json \
       --exe /path/to/strata-q4lite --out results/<date>-context-sweep-<model>-<gpus>/ --model-label "Qwen4-35B-A3B UD-Q4_K_M" --quant UD-Q4_K_M
python -m strata_benchmarks context-sweep --family FlashNext --text code --url http://127.0.0.1:8080 --model qwen-flash-q4 --out ...   # endpoint mode
```

Protocol: per length 3 trials of an exact-length prompt from the frozen set `benchmarks/prompts/<family>/<english|code>/<tokens>-r<k>.json` (synthetic warehouse
records + 3 hidden codes + a task: an inventory-auditing guide in English, or a Python module with tests), 256 output tokens, temperature 0, seed 42, thinking off,
**no prompt cache** (the config mode appends `--conversation-cache-mib 0 --prompt-cache 0`: the parked conversations AND the live session's prompt checkpoints, which a 1-GPU engine otherwise resumes a longer frozen prompt from; in endpoint mode switch both off yourself), warm-ups until two consecutive decode speeds
agree within 5 % (at most 6), then one **discarded** first request at the first length (variant `r9`, 32 tokens) so the first cell is not a cold start.
Every request checks: prompt tokens == target and nothing read from a cache, 256 tokens generated, all three codes in the reply (a failed exact-length / length check stops
the run). Each reply is classified `pass` (all codes), `refusal` (no code and a refusal phrase such as "I cannot" / "I can't" / "I'm unable" in the first 200 characters)
or `retrieval_error` (some codes missing or wrong), stored as `retrieval_status` in the cell JSON. Run one sweep for English and one for code: decode speed differs because draft acceptance depends on the text.

Per cell: `prefill_tps`, `decode_tps`, `ttft_s`, `draft_offered`, `draft_accepted`, `tokens_per_window = predicted_n / (predicted_n - draft_accepted)`, `ms_per_window`.
Lengths: Flash Next 1K ... 128K and 261,632; Qwen4 1K ... 32K, 48K and 65,024 (context 65,536 minus 512). Different lengths for a new family: `--lengths`.
Frozen sets are named by family because the text is identical for every quant of it; a new family: `python -m strata_benchmarks freeze-prompts --family X --tokenizer DIR --lengths ...`
(the new set is part of the protocol: commit it and do not edit it).
Prompt sets: `v1` (default; `prompts/<family>/`) plants each code as "Secret code: ..." and asks for "the three secret codes"; Qwen4 refuses some of those
(7 of 12 Q4 2-GPU English requests at 64K-192K, 12-11 sweep), and a refusal's text drafts worse, so decode dips at those lengths. `v2`
(`--prompt-set v2`, `prompts/<family>-v2/`, Qwen4 since 2026-12-13) is the same records and task with the codes called "audit reference numbers": 0 of 12 refused.
Each result's meta records `prompt_set`; compare only sweeps of the same set.

Run the GPU ones under your GPU lock, 1 GPU and 2 GPU config each (Qwen4: `strata-qwen4-best-1gpu.json`, `strata-qwen4-best-tp.json`). Expected time: 5-10 min per sweep.

Charts (one image: prefill | English decode | code decode, 1 GPU and 2 GPUs as two lines, quant name above every panel, draft acceptance pooled and shown once per decode panel):

```
python -m strata_benchmarks chart --dir <folder with 1gpu-english 1gpu-code tp-english tp-code> --out <folder>/charts --release <release name> [--panel-label "Qwen4-35B-A3B UD-Q4_K_M"]
```
writes `context-sweep-combined.png/.svg`, `source-data.csv`, `summary.md`. Needs matplotlib. Model, quant, lengths come from the results' `meta.json`.

Several quants in one image (a row per sweep folder; the drafter in the footer is read from each folder's `engine.log` start line):

```
python -m strata_benchmarks chart-multi --row <sweeps>=<label>=<release> [--row ...] --out <folder> --title "..." [--date YYYY-MM-DD]
```

Several conversations at once (total tok/s and speedup against the same requests run one at a time; exits 1 if any concurrent reply differs):

```
python -m strata_benchmarks chart-multistream --run <ms result .json>=<label> [--run ...] --out <folder> --title "..." [--date YYYY-MM-DD] [--no-speedup]
```

## concurrency (`concurrency-v1`)

```
python -m strata_benchmarks concurrency --config docs/qwen4/strata-qwen4-parallel-tp.json --out results/<date>-concurrency/ --quant UD-Q4_K_M
python -m strata_benchmarks concurrency --url http://127.0.0.1:8080 --model NAME --out ...                                  # endpoint mode
python -m strata_benchmarks concurrency --config ... --out ... --lengths 1K --streams 1,4,16                                # a short run
```

16 different prompts (8 code, 8 prose), each behind its own filler text: 1.0K, 7.5K, 30K and 122K tokens on Qwen4. 768 output tokens each, temperature 0, no prompt cache.
Every point sends the same 16 prompts in rounds of N at once (3 at once: 15). Two speeds, all replies together:
- `decode_tps`: tokens per second in the time no prompt is being read.
- `total_tps`: all output tokens over the time from the first request to the last reply, prompt reading included.

With 1 among `--streams` each concurrent reply is compared with the same prompt's reply alone (`same_as_alone`). A failed request stops the run.
In config mode the suite switches the prompt cache off and makes every reply run to 768 tokens. In endpoint mode it asks for that with `ignore_eos`, which costs some speed on
this engine; switch the cache off yourself. Writes `concurrency.json`, `summary.md` and one file per point with every reply.

## strata-bench (`stdbench-v1`)

```
python -m strata_benchmarks strata-bench --config run.json --out results/<...>/ [--gpu 0] [--long] [--clients 4]
```
Runs `tools/strata_bench.py` with `STRATA_BENCH_NONCE=std1` (same prompts every run) and `STRATA_BENCH_AGENT_TEXT=benchmarks/corpus` (the frozen agent corpus: README +
docs/ of the Qwen4 history; the corpus sets the replies and so the draft acceptance, which is why it is pinned). Three runs per item, medians.

## ab-window (`abwindow-v1`)

```
python -m strata_benchmarks ab-window --config run.json --exe BASE --out base/    # then the same with --exe NEW --out new/
python -m strata_benchmarks ab-window --compare base/ab-window.json new/ab-window.json
```
6 short prompts + 40 arithmetic questions (`ab/qa.json`), 96 tokens each, greedy. `ms_per_window = sum(predicted_ms) / sum(predicted_n - draft_n_accepted)`.
The compare prints replies identical (x/46), ms/window and tok/s deltas, drafts accepted. Run base and new in the same session (alternate if the delta is below 2 %).

## How to report

Every progress table has these rows (per config, 1 GPU and 2 GPU): **start of day** (first build measured that day), **last production** (the deployed release), **new**,
**delta** (new vs last production, %), **target**, **gap** (to the target). Use the same suite, text, lengths and protocol id in all rows, name the engine sha256, and
state the run count. Retrieval is reported per length as k/n (CSV columns `retrieval_ok`, `refusals`, `retrieval_errors`; `checks_pass` stays for compatibility and
is false if any trial missed) and in the chart footer as "retrieval N/M (refusals R, retrieval errors E)". **Gate semantics:** only retrieval errors and wrong lengths
fail an engine gate; refusals are model behaviour (the llama.cpp reference refuses the same prompts) and are reported, not gated. Published numbers: the median of `context-sweep` (3 trials), band = trial range; A/B decisions: `ab-window` ms/window.

## Tests

`python -m unittest discover -s benchmarks/tests` (or `pytest benchmarks/tests`): frozen sets complete and self-consistent, request body, metadata, summaries, a chart from synthetic
results. No GPU. Set `STRATA_BENCH_TOKENIZER_<FAMILY>` (+ `STRATA_BENCH_SRC_<FAMILY>`) to also regenerate prompts with the real tokenizer and compare them to the frozen files.

## Notes

* The Flash Next sets are the sweep prompts of the 2026-11 production sweeps, copied unchanged (identical text for IQ3 / IQ4 / Q4 and the Huihui variants); the
  1K discarded variant `r9` was generated with this repo's tokenizer code.
* Qwen4 runs on `serve/` of this repo like every other family (it handles the `{% generation %}` tag of Qwen4's chat template, its effort words and stop ids); `--server-src DIR` is only for running a config on another Strata checkout.
