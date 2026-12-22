# Short reply latency during a long prefill on one W7900D

A 512-token coding reply finished **8.16 seconds earlier** with adaptive
decode priority. The long request finished **1.04 seconds later**. First
response time barely changed. At a 1024-token reply limit there was no
useful speedup. This is a scheduling tradeoff on one workload.

## What was tested

The [experimental fork at e3fd1a1](https://github.com/M4jupitercannon/Strata-rdna3/tree/e3fd1a108d09de8d6d17e9624933b2e7e614d077)
is based on 6b614ec9. Both arms ran the same binary on one Radeon PRO
W7900D (48 GB, gfx1100), Linux, ROCm 7.2.4. Neighboring GPUs were
uncontrolled. The model was Qwen4-35B-A3B UD-Q4_K_XL with a 40-layer
trunk repacked with `--compat-bf16`, DFlash2-Agent Q8_0, block-input tap,
135273 vocabulary entries, spec 6, draft confidence 0.35 and no draft
fallback. Use four 262144-token slots, int8 KV, 16384 prefill tokens,
resident experts, `--pcie-frac 0 --no-prefill-borrow`. The serving
adapter and prepared model files are external dependencies. This client
reproduces the workload against a running server.

Both configurations used `STRATA_INTERACTIVE_CHUNK=4096` and
`STRATA_HIP_OVERLAP=sized`. Only `STRATA_DECODE_FIRST_MS` changed
between 0 and adaptive. These options belong to the fork. The client
also works against an unmodified server supporting streamed usage.
No result here measures upstream 73d9031.

## Run the workload

Start the OpenAI-compatible server on loopback port 8999 with the test
model listed first. From the repository root, run once per fresh server.
Set the scheduling variables on the engine process before startup.

```sh
MIX_LIMIT_PROBES=1 python3 benchmarks/mixed_decode.py > off-1.jsonl
```

Restart with adaptive priority and use a new output file. Alternate off
then adaptive three times. Keep the same physical GPU. Use the Qwen4-v2
code fixtures from the repository. The measured client used an absolute
fixture directory. This version resolves it relative to the checkout.

1. Discard request 0. Average the generation rates of tasks 1–8.
2. Discard group 0 (requests 20–23). Average the three subsequent
   four-request groups. Group throughput divides total completion tokens
   by group wall time. Individual rates exclude the first token.
3. Send four isolated long prompts, then two 65,033-token prompts, each
   followed 300 ms later by a 38- or 43-token coding request (41 and 42).
   Long outputs are 64 tokens. Short outputs are 512 tokens. The probes
   repeat the pattern once each with 128 and 1024 output tokens.
4. Verify identical input hashes and token counts across arms, zero cached
   input tokens and full output lengths before averaging. Each arm had
   96 measured requests and 15 warm-ups. No requests were dropped.

Times below are arithmetic means in seconds from each request's submission.
First response includes streamed reasoning. Stall time sums entire gaps
over 200 ms between nonempty deltas. Pair finish uses the larger of long
elapsed and short elapsed plus the planned 0.3 s offset. Temperature was 0.

## Mixed results

| Reply | Priority | Lead (ms) | Short first | Short finish | Short stalls | Long first | Long finish | Pair finish |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|128|Off|0|0.925|3.979|0|11.734|12.724|12.724|
|128|Adaptive|946|0.924|1.907|0|12.013|13.013|13.013|
|512|Off|0|2.397|15.006|0.615|15.285|16.256|16.256|
|512|Adaptive|3606|2.403|6.851|0|16.333|17.294|17.294|
|1024|Off|0|0.927|16.367|0.638|13.958|14.803|16.667|
|1024|Adaptive|127|0.930|16.405|0.636|14.081|14.924|16.705|

Lead is the measured time spent advancing active decode before reading.
It was small for the 1024-token probe. Each probe has only three pairs.
The 512-token case has six pairs per arm. Each round below averages two.

| Round | Short off | Short adaptive | Long off | Long adaptive |
|---:|---:|---:|---:|---:|
|1|14.9029|6.8534|16.2506|17.3031|
|2|14.8438|6.8454|16.2475|17.2839|
|3|15.2710|6.8534|16.2690|17.2935|

## Controls and limitations

| Metric | Off | Adaptive |
|---|---:|---:|
| Single user tokens/s |239.309|239.577|
| Four users total tokens/s |309.777|310.249|
| Four users per user tokens/s |81.186|81.348|
| First response at 4104 tokens (s) |0.737|0.738|
| First response at 16393 tokens (s) |2.693|2.693|
| First response at 65033 tokens (s) |10.975|10.976|
| First response at 131082 tokens (s) |24.112|24.121|

Both arms recorded concurrent decode windows in all rounds (off 1679,
1676, 1664 and adaptive 606, 601, 600), with zero serial fallbacks.
These counts do not measure GPU occupancy. Output hashes matched across
arms for 24/24 mixed responses and 24/24 solo coding responses. This
does not establish general accuracy or equivalence across memory layouts.

An earlier three-round default-policy control based on 6b614ec9 used
the original buffer sharing, no interactive cap, no overlap and no decode
priority. The 512-token case averaged 4.687 s short first, 17.597 s short
finish, 8.699 s stalls and 16.574 s long finish. A separate three-round
adaptive experiment with 4096-token chunks and independent buffers but
serial execution measured 6.913 s short and 17.351 s long. Those comparisons
span different runs and cannot isolate the effect of decode priority.

Long prompts before the mixed pairs affect adaptive estimates and cache
state. Preserve the order. Repeated prompts are not independent traffic
samples. This experiment cannot establish tail latency, multi-GPU behavior,
long-run stability or a recommended default.

## Packaged binary cross-check

A separate smoke run used the extracted Linux binary and the client in
this contribution. We ran adaptive then off once on one W7900D, each
after an additional two-request isolation check. Each run completed 37
requests including warm-ups. All 37 paired output hashes matched and
there were zero prompt cache hits. Both isolation checks returned the
expected identifier and JSON fields without crossing identifiers.
The two 512-token pairs averaged 6.814 s short and 17.235 s long with
adaptive priority, and 15.246 s short and 16.225 s long with priority off.
These checks have a different warm-up history and are excluded from
the three-round means above.
