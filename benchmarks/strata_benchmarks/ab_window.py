"""Suite `ab-window`: the 46-prompt greedy A/B used for change-by-change decisions (decode ms/window, replies identical?, drafts).

6 fixed short prompts + 40 arithmetic questions (benchmarks/ab/qa.json), temperature 0, 96 output tokens, thinking off, one engine load,
the conversation cache as users run it (abwindow-v1; no two prompts share a conversation, so nothing is resumed).
ms/window = sum(predicted_ms) / sum(predicted_n - draft_n_accepted): one verify window per generated group of tokens, so it is independent of how many
drafts happen to be accepted and is the metric for A/B decisions (a change is real only if ms/window moves by more than the same-exe noise, ~1 %).
Compare two result files:  ab-window --compare BASE.json NEW.json   -> replies identical x/46, ms/window delta, tok/s delta, drafts."""
import json
import time
from pathlib import Path
from . import PROTOCOLS, protocol, runner

BASE_PROMPTS = ["What is the capital of France? Answer in one sentence.",
                "Write a Python function that returns the n-th Fibonacci number iteratively.",
                "Explain in three sentences why the sky is blue.",
                "List the first ten prime numbers, comma separated.",
                "Translate to Chinese: The weather is nice today, let's go for a walk.",
                "A train travels 120 km in 1.5 hours. What is its average speed in km/h? Show the calculation briefly."]


def prompts(quick=False):
    qa = json.loads((protocol.BENCH / 'ab/qa.json').read_text())
    return BASE_PROMPTS + ([] if quick else [x['q'] for x in qa])


def summarize(rows):
    pn = sum(r['timings']['predicted_n'] for r in rows); acc = sum(r['timings'].get('draft_n_accepted', 0) for r in rows)
    off = sum(r['timings'].get('draft_n', 0) for r in rows); ms = sum(r['timings']['predicted_ms'] for r in rows)
    w = max(1, pn - acc)
    return dict(prompts=len(rows), predicted_n=pn, windows=w, ms_per_window=ms / w, decode_tps=1000 * pn / ms if ms else None,
                tokens_per_window=pn / w, draft_offered=off, draft_accepted=acc)


def run(config, exe, out, port, python, quick=False, server_src=None, log=print):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cfg = runner.resolve_config(config, exe, port, no_conversation_cache=False)
    ps = prompts(quick)
    meta = protocol.meta('ab-window', PROTOCOLS['ab-window'], family=cfg.get('dflash2', {}).get('family', 'unknown'), engine=cfg.get('exe'), config=cfg,
                         inputs_sha256=protocol.texts_sha256(ps), prompts=len(ps), max_tokens=96)
    rows = []
    with runner.Server(cfg, cfg.get('port', port), out, python, server_src) as base:
        for q in ps:
            body = {'model': 'x', 'messages': [{'role': 'user', 'content': q}], 'temperature': 0, 'max_tokens': 96,
                    'chat_template_kwargs': {'enable_thinking': False}, 'stream': True, 'stream_options': {'include_usage': True}}
            r = runner.stream_chat(base, body)
            rows.append(dict(prompt=q, text=r['content'], timings=r['timings']))
    res = dict(meta=meta, summary=summarize(rows), replies=rows, time=time.time())
    (out / 'ab-window.json').write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n')
    log(json.dumps(res['summary']))
    return res


def compare(base_path, new_path, log=print):
    a, b = (json.loads(Path(p).read_text()) for p in (base_path, new_path))
    if [x['prompt'] for x in a['replies']] != [x['prompt'] for x in b['replies']] or \
            a['meta'].get('inputs_sha256') != b['meta'].get('inputs_sha256'):
        raise SystemExit(f"these two files are not the same work ({len(a['replies'])} and {len(b['replies'])} prompts, e.g. one was run "
                         "with --quick): run both the same way")
    same = sum(x['text'] == y['text'] for x, y in zip(a['replies'], b['replies']))
    sa, sb = a['summary'], b['summary']
    d = lambda k: 100 * (sb[k] / sa[k] - 1)
    out = dict(replies_identical=f"{same}/{len(a['replies'])}", ms_per_window=(sa['ms_per_window'], sb['ms_per_window'], d('ms_per_window')),
               decode_tps=(sa['decode_tps'], sb['decode_tps'], d('decode_tps')), tokens_per_window=(sa['tokens_per_window'], sb['tokens_per_window']),
               drafts_accepted=(sa['draft_accepted'], sb['draft_accepted']), engine_sha=(a['meta']['engine_sha256'], b['meta']['engine_sha256']))
    log(json.dumps(out, indent=1))
    return out


def main(args):
    if args.compare:
        compare(*args.compare); return 0
    run(args.config, args.exe, args.out, args.port, args.python, args.quick, args.server_src)
    return 0
