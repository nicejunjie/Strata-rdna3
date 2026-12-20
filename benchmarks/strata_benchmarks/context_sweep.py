"""Suite `context-sweep`: English and code context sweep by input length (prefill, TTFT, decode, drafts per window).

Protocol ctxsweep-v1: per length 3 trials of an exact-length prompt (frozen set), 256 output tokens, greedy, thinking off, no prompt cache; warm-ups until
two consecutive decode speeds are within 5 % (at most 6); one DISCARDED first request at the first length (prompt variant r9, 32 tokens, never in a median).
Every cell JSON: timings, ttft, exact-input / output-length / retrieval checks, summary (prefill tok/s, decode tok/s, draft offered / accepted, tokens per window), meta."""
import json
import time
from pathlib import Path
from . import PROTOCOLS, prompts, protocol, runner

LENGTHS = {'FlashNext': [1024 * 2 ** i for i in range(8)] + [261632],
           'Qwen4': [1024, 2048, 4096, 8192, 16384, 32768, 49152, 65024]}   # Qwen4: 65,536 context minus 512 headroom
PROTOCOL = PROTOCOLS['context-sweep']


def summary(r):
    t = r['timings']; acc = t.get('draft_n_accepted', 0)
    pn = t.get('predicted_n')
    return dict(prefill_tps=t.get('prompt_per_second'), decode_tps=t.get('predicted_per_second'), ttft_s=r['ttft_s'],
                draft_offered=t.get('draft_n'), draft_accepted=acc,
                tokens_per_window=(pn / max(1, pn - acc)) if pn else None,
                ms_per_window=(t['predicted_ms'] / max(1, pn - acc)) if pn else None)


def run(*, family, text, out, lengths=None, repeats=3, output_tokens=256, config=None, exe=None, port=None, url=None, key='', model='strata',
        quant='', model_label='', python=None, server_src=None, extra_args=(), reasoning_effort_none=None, dry_run=False, rotate_repeats=False, prompt_set='v1', log=print, warmups=0):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    lengths = lengths or LENGTHS[family]
    if reasoning_effort_none is None:
        reasoning_effort_none = family != 'FlashNext'
    # rotate_repeats: length i reads repeats (i + r) % 3, so two lengths in a row never send the same repeat - with one trial per
    # length, r0 of one length followed by r0 of the next shares the records' prefix and the engine reuses it (no exact input)
    rep_of = (lambda i, r: (i + r) % 3) if rotate_repeats else (lambda i, r: r)
    texts = {(n, rep_of(i, r)): prompts.load_frozen(family, text, n, rep_of(i, r), prompt_set) for i, n in enumerate(lengths) for r in range(repeats)}
    # the warm request: the first length's r9 prompt; a length without one (262,144) warms with the longest r9 below it
    # (before: FileNotFoundError, rc=1 for a sweep that starts at 262,144)
    warm_n = lengths[0]
    if not prompts.frozen_path(family, text, warm_n, 9, prompt_set).exists():
        have = sorted(int(p.name.split('-r9')[0]) for p in prompts.frozen_path(family, text, warm_n, 9, prompt_set).parent.glob('*-r9.json'))
        warm_n = max([n for n in have if n <= warm_n] or have[:1] or [warm_n])
    warm = prompts.load_frozen(family, text, warm_n, 9, prompt_set)
    cfg = runner.resolve_config(config, exe, port, extra_args) if config else None
    meta = protocol.meta('context-sweep', PROTOCOL, family=family, engine=(cfg or {}).get('exe') or exe, config=cfg or dict(url=url),
                         inputs_sha256=protocol.texts_sha256(list(texts.values()) + [warm]), text=text, quant=quant, model=model_label or family,
                         lengths=lengths, prompt_set=prompt_set, repeats=repeats, rotate_repeats=rotate_repeats, output_tokens=output_tokens, gpus=len((cfg or {}).get('gpu') or []) or None,
                         endpoint_mode=cfg is None)
    protocol.validate(meta)
    (out / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    log(f'prompts ready; protocol {PROTOCOL} inputs {meta["inputs_sha256"][:12]} engine {(meta["engine_sha256"] or "-")[:12]}')
    if dry_run:
        return meta
    body = lambda p, n: prompts.request_body(p, n, model, reasoning_effort_none)
    ctx = runner.Server(cfg, cfg.get('port', port), out, python, server_src) if cfg else None
    base = ctx.__enter__() if ctx else url
    try:
        if ctx:
            log(f'loaded in {ctx.load_s:.0f}s')
        prev = None
        # [claude 12-20] the engine learns across requests (draft policy, expert usage): a timing-paced warm-up count made two runs'
        # replies differ under load (5 vs 7 warm-ups); --warmups N sends exactly N
        for i in range(warmups if warmups > 0 else 6):
            w = runner.stream_chat(base, body('Write a short paragraph about warehouse inventory checks.', 128), key)
            tps = w['timings'].get('predicted_per_second')
            if warmups <= 0 and prev and tps and abs(tps / prev - 1) < .05:
                break
            prev = tps
        r = runner.stream_chat(base, body(warm, 32), key); t = r['timings']
        log(f"discarded n{lengths[0]}: prefill {t.get('prompt_per_second', 0):.0f} tok/s")
        rows = []
        for i, n in enumerate(lengths):
            for rep in (rep_of(i, r) for r in range(repeats)):
                r = runner.stream_chat(base, body(texts[(n, rep)], output_tokens), key); t = r['timings']; u = r['usage']
                r.update(name=f'n{n}-r{rep}', target=n, text=text,
                         exact_input_pass=u.get('prompt_tokens') == n and t.get('prompt_n') == n and t.get('cache_n', 0) == 0,
                         output_length_pass=u.get('completion_tokens') == output_tokens,
                         retrieval_pass=all(c in r['content'] for c in prompts.CODES),
                         retrieval_status=prompts.classify_retrieval(r['content']), summary=summary(r), meta=meta)
                (out / f'n{n}-r{rep}.json').write_text(json.dumps(r, indent=1, ensure_ascii=False) + '\n'); rows.append(r)
                s = r['summary']
                log(f"n{n} r{rep}: prefill {s['prefill_tps']:.0f} decode {s['decode_tps']:.1f} ttft {s['ttft_s']:.2f} "
                    f"draft {s['draft_accepted']}/{s['draft_offered']} exact={r['exact_input_pass']} len={r['output_length_pass']} ret={r['retrieval_status']}")
                if not r['exact_input_pass']:
                    raise RuntimeError('unequal work ' + r['name'])
                if not r['output_length_pass']:   # the model ended its reply early (a refusal can): kept and flagged, the chart footer counts it
                    log(f"n{n} r{rep}: reply ended at {u.get('completion_tokens')} of {output_tokens} tokens (kept, flagged)")
        (out / 'complete.json').write_text(json.dumps(dict(time=time.time(), measurements=len(rows))) + '\n')
        return meta
    finally:
        if ctx:
            ctx.__exit__()
