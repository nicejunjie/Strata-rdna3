# Interactive prefill pieces

Set `STRATA_INTERACTIVE_CHUNK=4096` in the engine environment to try a
shorter scheduling interval with `--batch 2 --prefill 16384`.
The default is zero. A nonzero cap must be a multiple of 256 between
1024 and 16384, smaller than the regular aligned piece.

Every piece of a text prompt uses the cap, also when no reply is
streaming. Where a prompt is cut changes the rounding and can change the
reply, so the cuts must not depend on what else the card is doing: a
prompt gets the same reply alone and beside others. The price is a
somewhat slower read on an idle card. This leaves the allocation unchanged. Planned reads, images, multi-card
and pipelined reads keep their original scheduling.

Small pieces give the scheduler more opportunities to yield. Extra
boundaries can increase time to finish the long request. Compare both
completion times and the longest gap between streamed tokens.
Set `STRATA_TRACE=1` to see the actual piece lengths.
