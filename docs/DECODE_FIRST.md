# Decode first for single-GPU batch serving

Set `STRATA_DECODE_FIRST_MS` in the engine process environment before startup.
The default is 0 (disabled). Set a fixed allowance in whole milliseconds
from 0 through 4000, or use `adaptive`. Invalid values emit a warning and
disable the feature.

When a text-only single-GPU batch admission begins a read of at least 4096 tokens
and another slot is generating, the engine can spend this allowance on
active decode slots before starting that read. It stops when the slots
finish, cancellation is observed, or the budget expires. A window already
in progress finishes before the time check. The allowance is shared by
the active slots and is consumed at most once per admission. A prompt
resubmitted after yielding starts a new admission.

## Adaptive allowance

Set `STRATA_DECODE_FIRST_MS=adaptive` to let each eligible admission decide
how much decode time to lend. The engine measures the cost per token of
full single-card prefill chunks, weighting the latest observation by 25%.
It caps the lead at half of the estimated time to read the pending segment,
up to 4000 ms. Until it measures a full chunk, the cap is 125 ms.

The first 125 ms (or less if capped) sample the rate of progress of the
batch. Each subsequent window uses the largest remaining slot allowance
and the progress since the probe started to estimate time to completion.
The estimate respects thinking holds and output limits. It cannot predict
early stops. If total projected decode time, including the probe, fits in
one regular decode interval or half of the cap, the scheduler aims to
finish the reply before prefill. The cap still applies. Longer replies
reserve 75% of the next regular decode interval for finishing after prefill.
It reserves nothing for a single-piece read. If progress stalls, or the
estimate exceeds 1.5 times the combined cap and next interval, prefill
resumes immediately. These heuristics change the initial allowance only.

The `strata batch: adaptive decode` log reports elapsed time, the most
recent target used to start a window, the per-read cap and remaining
tokens. A changed estimate may cause a stop before the previous target.

This can reduce pauses in streamed replies at the cost of delaying the
long prompt. It cannot interrupt a chunk already running. The existing
between-chunk decode share and multi-GPU scheduling are unchanged.
For fixed mode look for `strata batch: decode first` to check actual
time spent. Compare both requests' first-token and completion times under
the same arrival pattern before choosing a budget.
