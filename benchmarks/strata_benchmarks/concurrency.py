"""Suite `concurrency`: many requests at once: total speed at 1 to 16 concurrent requests, by prompt length.

Protocol concurrency-v1: 16 different prompts (8 code, 8 prose), each behind its own filler text up to the length, 768 output tokens, temperature 0, thinking off,
no prompt cache.  Every point sends the same 16 prompts (3 at once: 15) in rounds of N; the requests of a round start at the same moment.  Two speeds per point:
  decode : all replies together, tokens/s in the time no prompt is being read (prompt reading not counted)
  total  : all output tokens / the time from the first request sent to the last reply finished (prompt reading counted)
When 1 is among --streams, every concurrent reply is compared with the same prompt's reply alone."""
import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from . import PROTOCOLS, protocol, runner

PROTOCOL = PROTOCOLS['concurrency']
FILL = {'1K': 490, '8K': 3900, '32K': 15800, '128K': 64000}   # filler setting -> 1.0K, 7.5K, 30K, 122K tokens of Qwen4 prompt
STREAMS = (1, 2, 3, 4, 8, 16)
TASKS = ["Write a Python function that returns the n-th Fibonacci number iteratively, then explain its complexity.",
         "Explain in detail why the sky is blue, covering Rayleigh scattering and why sunsets are red.",
         "Write a C function that reverses a singly linked list, with a short comment per step, and a test main().",
         "List the first twenty prime numbers, comma separated, then explain how you checked each one.",
         "Describe the water cycle step by step for a high-school student.",
         "Write a bash script that finds the ten largest files under a directory and prints their sizes in MiB.",
         "Compare TCP and UDP: reliability, ordering, latency, and typical use cases. Use a short table.",
         "Write a JavaScript function that debounces another function, and explain when to use debounce vs throttle.",
         "Summarize the causes and consequences of the French Revolution in about 200 words.",
         "Implement binary search in Rust with generics and explain the edge cases.",
         "Explain how a hash map handles collisions, with open addressing and chaining compared.",
         "Write SQL to find the second highest salary per department, then explain the query.",
         "Write a Go program that counts word frequencies in a text file and prints the top twenty words.",
         "Explain how photosynthesis works, from light absorption to sugar production, for a curious adult.",
         "Write a Python class for an LRU cache with get and put in O(1), and explain the data structures.",
         "Describe the history of the printing press and how it changed European society."]
WORDS = ('alpha', 'beta', 'gamma', 'delta', 'omega', 'sigma', 'kappa', 'lambda')


def prompt(i, length):
    """Prompt i of a length.  The filler differs from its first word on, so no two prompts share a beginning.  Part of the protocol: do not edit."""
    fill = ' '.join('%s%d' % (WORDS[(i * 7 + k) % 8], (k * 31 + i * 101) % 997) for k in range(FILL[length] // 2))
    return f'Ignore this filler list: filler-{i}: {fill}\n\n{TASKS[i]} Answer at great length: at least 1500 words, with many examples.'


def ask(base, text, tokens, key='', model='strata', ignore_eos=False, barrier=None):
    """One streamed request -> its reply with the clock times (sent, first text, every piece, end)."""
    body = dict(model=model, messages=[dict(role='user', content=text)], temperature=0, max_tokens=tokens, stream=True,
                stream_options=dict(include_usage=True), chat_template_kwargs=dict(enable_thinking=False))
    if ignore_eos:
        body['ignore_eos'] = True
    head = {'Content-Type': 'application/json', **({'Authorization': 'Bearer ' + key} if key else {})}
    req = urllib.request.Request(base.rstrip('/') + '/v1/chat/completions', json.dumps(body).encode(), head)
    if barrier:
        barrier.wait()
    t0 = time.time(); pieces = []; out = []; timings = {}; usage = {}
    with urllib.request.urlopen(req, timeout=3600) as f:
        for line in f:
            line = line.decode().strip()
            if not line.startswith('data:') or line[5:].strip() == '[DONE]':
                continue
            e = json.loads(line[5:])
            if 'error' in e:
                raise RuntimeError(e['error'])
            timings = e.get('timings') or timings; usage = e.get('usage') or usage
            for c in e.get('choices') or []:
                s = (c.get('delta') or {}).get('content')
                if s:
                    out.append(s); pieces.append((time.time(), len(s)))
    n = timings.get('predicted_n') or usage.get('completion_tokens') or 0
    if not pieces or not n:
        raise RuntimeError('empty reply')
    return dict(text=''.join(out), pieces=pieces, sent=t0, first=pieces[0][0], end=time.time(), n=n, prompt_n=usage.get('prompt_tokens'), timings=timings)


def speeds(rows):
    """(all tokens, seconds of the round, tokens while no prompt was read, those seconds) of one round."""
    start, end, first = min(r['sent'] for r in rows), max(r['end'] for r in rows), min(r['first'] for r in rows)
    # a prompt is read for prompt_ms before its reply's first text; without that number, count from the moment it was sent
    reads = sorted((r['first'] - r['timings']['prompt_ms'] / 1e3 if r['timings'].get('prompt_ms') else r['sent'], r['first']) for r in rows)
    free, at = [], first
    for a, b in reads:
        if a > at:
            free.append((at, a))
        at = max(at, b)
    if end > at:
        free.append((at, end))
    tokens = 0.
    for r in rows:   # a reply's tokens are placed by the arrival of its text
        tokens += r['n'] * sum(c for t, c in r['pieces'] if any(a < t <= b for a, b in free)) / sum(c for _, c in r['pieces'])
    return sum(r['n'] for r in rows), end - start, tokens, sum(b - a for a, b in free)


def point(rounds):
    """The two speeds of one point (all its rounds together)."""
    v = [sum(x) for x in zip(*(speeds(r) for r in rounds))]; rows = [r for x in rounds for r in x]
    return dict(decode_tps=v[2] / v[3] if v[3] else None, total_tps=v[0] / v[1], requests=len(rows), output_tokens=sorted({r['n'] for r in rows}),
                first_token_s_mean=sum(r['first'] - r['sent'] for r in rows) / len(rows), first_token_s_max=max(r['first'] - r['sent'] for r in rows))


def run(*, out, family='Qwen4', streams=STREAMS, lengths=tuple(FILL), output_tokens=768, config=None, exe=None, port=18463, url=None, key='', model='strata',
        quant='', model_label='', python=None, server_src=None, extra_args=(), dry_run=False, log=print):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    texts = {(l, i): prompt(i, l) for l in lengths for i in range(len(TASKS))}
    assert all(1 <= n <= len(TASKS) for n in streams), f'--streams: 1 to {len(TASKS)}'
    cfg = runner.resolve_config(config, exe, port, extra_args) if config else None
    if cfg:   # every reply runs to its full length: the engine gets an end token no model has, the server ends no reply early
        cfg['args'] = list(cfg['args']) + ['--eos-ids', '999999999']; os.environ['STRATA_BENCH_NO_EOS'] = '1'
        if max(streams) > 1 and '--batch' not in cfg['args']:
            raise SystemExit('this config runs one request at a time: use one with --batch (docs/qwen4/strata-qwen4-parallel-tp.json)')
    meta = protocol.meta('concurrency', PROTOCOL, family=family, engine=(cfg or {}).get('exe') or exe, config=cfg or dict(url=url),
                         inputs_sha256=protocol.texts_sha256(texts.values()), quant=quant, model=model_label or family, lengths=list(lengths), streams=list(streams),
                         output_tokens=output_tokens, gpus=len((cfg or {}).get('gpu') or []) or None, endpoint_mode=cfg is None)
    protocol.validate(meta); (out / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    log(f'prompts ready; protocol {PROTOCOL} inputs {meta["inputs_sha256"][:12]} engine {(meta["engine_sha256"] or "-")[:12]}')
    if dry_run:
        return meta
    ctx = runner.Server(cfg, cfg.get('port', port), out, python, server_src) if cfg else None
    base = ctx.__enter__() if ctx else url
    send = lambda l, i, b=None: ask(base, texts[l, i], output_tokens, key, model, ignore_eos=cfg is None, barrier=b)
    result = dict(meta=meta, points=[])
    try:
        send(lengths[0], len(TASKS) - 1)   # discarded
        for l in lengths:
            alone = {}
            for n in sorted(streams):
                rounds = []
                for r in range(max(1, len(TASKS) // n)):
                    ids = [r * n + k for k in range(n)]; rows = {}; bad = []; b = threading.Barrier(n)

                    def one(i):
                        try:
                            rows[i] = send(l, i, b)
                        except Exception as e:
                            bad.append(f'prompt {i}: {e!r}')
                    th = [threading.Thread(target=one, args=(i,)) for i in ids]
                    [t.start() for t in th]; [t.join() for t in th]
                    if bad:
                        raise RuntimeError(f'{l}, {n} at once: {len(bad)} requests failed; ' + bad[0])
                    if n == 1:
                        alone[ids[0]] = rows[ids[0]]['text']
                    rounds.append([dict(rows[i], prompt=i) for i in ids])
                p = dict(length=l, streams=n, **point(rounds)); rs = [r for x in rounds for r in x]
                p['prompt_tokens'] = sorted({r['prompt_n'] for r in rs if r['prompt_n']})
                p['same_as_alone'] = sum(r['text'] == alone[r['prompt']] for r in rs) if n > 1 and alone else None
                result['points'].append(p); (out / f'{l}-c{n}.json').write_text(json.dumps(dict(meta=meta, point=p, rounds=rounds), ensure_ascii=False) + '\n')
                log(f"{l:>4} prompts, {n:2d} at once: decode {p['decode_tps'] or 0:6.0f} tok/s, with prompt reading {p['total_tps']:6.0f} tok/s, first token {p['first_token_s_mean']:.1f} s"
                    + (f", same reply as alone {p['same_as_alone']}/{len(rs)}" if p['same_as_alone'] is not None else ''))
        (out / 'concurrency.json').write_text(json.dumps(result, indent=1) + '\n'); (out / 'summary.md').write_text(table(result) + '\n')
        log(table(result))
        return result
    finally:
        if ctx:
            ctx.__exit__()


def table(result):
    ps = {(p['length'], p['streams']): p for p in result['points']}; ns = sorted({n for _, n in ps}); ls = list(dict.fromkeys(l for l, _ in ps))
    row = lambda l: f'| {l} prompts | ' + ' | '.join(f"{ps[l, n]['decode_tps'] or 0:,.0f} ({ps[l, n]['total_tps']:,.0f})" if (l, n) in ps else '-' for n in ns) + ' |'
    return '\n'.join(['| tokens/s, decode (with prompt reading) | ' + ' | '.join(f'{n} at once' for n in ns) + ' |', '|---' * (len(ns) + 1) + '|'] + [row(l) for l in ls])
