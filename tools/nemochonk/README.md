# NemoChonk on the shared Strata server

`serve_nc.py` runs the NemoChonk TP=2 engine the same way the Qwen engines run:
`serve.server` owns the `--serve` child over stdin/stdout and provides the existing
HTTP API, web UI, request accounting and `/metrics` telemetry. The engine port and
its Tekken tokenizer are added by #63; build them first.

## Build the tokenizer binding

Run from the repository root with the same Python environment used for `serve.py`
(Jinja2 and numpy available):

```sh
PYINC=$(python3-config --includes)
EXT=$(python3-config --extension-suffix)
c++ -std=c++20 -O2 -fPIC -shared $PYINC \
  -Irdna3/nemochonk-tp/engine/src/nemochonk \
  tools/nemochonk/tekken.cpp -o tools/nemochonk/_nc_tekken$EXT
```

The module is built locally and is not checked in. It performs CPU tokenization
and chat rendering with the same Tekken implementation as the engine.

## Run

Build the engine as documented in #63, make the ROCm libraries visible, and start
the shared server:

```sh
export HIP_VISIBLE_DEVICES=0,1
export LD_LIBRARY_PATH=/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export STRATA_NC_TP_SPILL=46 STRATA_NC_TP_SPILL_STAGE=16 STRATA_NC_SPILL_DECODE_RING=1
python -m tools.nemochonk.serve_nc \
  --engine /path/to/strata-nemochonk-pr \
  --model /path/to/MXFP4_MOE \
  --port 8095
```

Add `--expert-profile <file>` when a mixed expert profile is available. Use
`STRATA_API_KEY` to require bearer authentication on the API routes. The server
binds `127.0.0.1` by default; pass `--host 0.0.0.0` only on a trusted network
and keep an API key configured. `smoke.py` sends `STRATA_API_KEY` when set.

Check the UI, telemetry, model list, JSON chat and streaming reasoning with:

```sh
python tools/nemochonk/smoke.py 8095
```

Current scope is text chat on two gfx1100 GPUs. Tool calls and image input are
rejected; slots, engine reload controls and expert heat remain unavailable.
