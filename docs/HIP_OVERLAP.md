# Experimental single-card HIP prefill and decode

Disabled by default on Linux HIP. Use separate prefill storage
(`--no-prefill-borrow`), `--pcie-frac 0`, and batch slots. Supported paths include

* Solo DFlash2 with ordinary batch rows and fully resident experts.
* Batch MTP with private slot KV, residual rows and draft streams.
  Prompt MTP and the slots may share immutable weights. A staged expert
  source needs stable RAM addresses for every expert missing from VRAM
  at the start of the read. The check repeats after cache changes.

Set `STRATA_HIP_OVERLAP=1` to let the prompt reader and active batch
slots run concurrently. Use the same `--prefill` size and independent
buffers for both arms of a comparison. Unset the variable for serial
execution. Changing the buffer allocation can change how many experts
fit on the card.

The main session uses its existing nonblocking prompt stream. The
verifier uses a different nonblocking stream and separate slot state.
Residency changes are suspended inside the piece. The reader joins
before checkpoint handoff, prompt preemption or another piece. Time
already spent advancing slots counts toward the regular interleave.

When the batch graph needs CPU experts, the graph launcher submits it
on a worker thread. The serving thread checks host flags and the launcher's
status without querying the HIP stream until it has served the graph.
Do not enable DMA routing or helper caches on this path.

Multi-card reads, images, shared CPU pools, asynchronous cache changes
and synchronous PLE submission stay serial. Check for `serial fallback`
and count `strata hip overlap` windows to confirm that decoding advanced
during a prompt read. These are host scheduling measurements.

Benchmark with and without separate storage on the sequential path
to distinguish memory effects from overlap. Also check simultaneous
response validity, long-context behavior and cancellation before any
production use.
