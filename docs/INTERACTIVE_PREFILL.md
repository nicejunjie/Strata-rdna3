# Interactive prefill pieces

Set `STRATA_INTERACTIVE_CHUNK=4096` in the engine environment to try a
shorter first scheduling interval with `--batch 2 --prefill 16384`.
The default is zero. A nonzero cap must be a multiple of 256 between
1024 and 16384, smaller than the regular aligned piece.

A long text prompt starts with a capped piece so a waiting request can
ask to run sooner. Subsequent pieces use the cap while another slot is
generating. With no active reply the reader returns to its normal stride.
This leaves the allocation unchanged. Planned reads, images, multi-card
and pipelined reads keep their original scheduling.

Small pieces give the scheduler more opportunities to yield. Extra
boundaries can increase time to finish the long request. Compare both
completion times and the longest gap between streamed tokens.
Set `STRATA_TRACE=1` to see the actual piece lengths.
