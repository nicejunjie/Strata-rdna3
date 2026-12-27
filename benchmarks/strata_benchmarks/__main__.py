"""python -m strata_benchmarks <suite> ...   suites: context-sweep, concurrency, strata-bench, ab-window, robustness, chart, chart-multi, freeze-prompts"""
import argparse
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog='strata_benchmarks', description=__doc__)
    sub = ap.add_subparsers(dest='suite', required=True)
    c = sub.add_parser('context-sweep', help='English + code context sweep by input length')
    c.add_argument('--family', required=True, help='FlashNext | Qwen4 (selects the frozen prompt set and default lengths)')
    c.add_argument('--text', required=True, choices=['english', 'code'])
    c.add_argument('--out', type=Path, required=True)
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument('--config', type=Path, help='Strata run config JSON: the sweep starts its own server (this repo\'s serve/server.py)')
    g.add_argument('--url', help='an OpenAI-compatible endpoint that is already running (prompt cache must be off)')
    c.add_argument('--exe', help='engine binary overriding the config\'s "exe"')
    c.add_argument('--port', type=int, default=18460)
    c.add_argument('--key', default='')
    c.add_argument('--model', default='strata', help='"model" field of the requests')
    c.add_argument('--quant', default='')
    c.add_argument('--model-label', default='', help='display name, e.g. "Qwen4-35B-A3B UD-Q4_K_M"')
    c.add_argument('--lengths'); c.add_argument('--repeats', type=int, default=3); c.add_argument('--output-tokens', type=int, default=256)
    c.add_argument('--python', help='python for the server (default: this one)')
    c.add_argument('--server-src', help='Strata source checkout whose serve/server.py runs the config (default: this repo)')
    c.add_argument('--arg', action='append', default=[], help='extra engine argument "--flag value"')
    c.add_argument('--dry-run', action='store_true', help='load the frozen prompts, write meta.json, start nothing')
    c.add_argument('--prompt-set', default='v2', choices=['v1', 'v2'], help='frozen prompt wording (default v2, the published sweeps: no "secret codes" refusals; v1 for old comparisons, see prompts.py)')
    c.add_argument('--warmups', type=int, default=0, help='exactly this many warm-up requests (default 0: until two decode speeds agree within 5 %%, '
                   'at most 6 - a count that follows timing, so replies of two runs are comparable only with --warmups N)')
    c.add_argument('--rotate-repeats', action='store_true', help='length i reads repeats (i + r) %% 3 (one trial per length: no two lengths in a row share a prompt prefix)')
    k = sub.add_parser('concurrency', help='total speed at 1 to 16 concurrent requests, by prompt length')
    k.add_argument('--out', type=Path, required=True)
    g = k.add_mutually_exclusive_group(required=True)
    g.add_argument('--config', type=Path, help='Strata run config JSON with --batch (docs/qwen4/strata-qwen4-parallel-tp.json); starts its own server')
    g.add_argument('--url', help='an OpenAI-compatible endpoint that is already running (prompt cache must be off, and it must honour ignore_eos)')
    k.add_argument('--streams', default='1,2,3,4,8,16', help='requests at once'); k.add_argument('--lengths', default='1K,8K,32K,128K', help='of 1K, 8K, 32K, 128K')
    k.add_argument('--exe'); k.add_argument('--port', type=int, default=18463); k.add_argument('--key', default=''); k.add_argument('--model', default='strata')
    k.add_argument('--quant', default=''); k.add_argument('--model-label', default=''); k.add_argument('--output-tokens', type=int, default=768)
    k.add_argument('--python'); k.add_argument('--server-src'); k.add_argument('--arg', action='append', default=[], help='extra engine argument "--flag value"')
    k.add_argument('--dry-run', action='store_true', help='write meta.json, start nothing')
    s = sub.add_parser('strata-bench', help='tools/strata_bench.py with the pinned nonce and agent corpus')
    s.add_argument('rest', nargs=argparse.REMAINDER)
    a = sub.add_parser('ab-window', help='46-prompt greedy A/B: ms/window, replies, drafts')
    a.add_argument('--config', type=Path, required=True); a.add_argument('--exe'); a.add_argument('--out', type=Path, required=True)
    a.add_argument('--port', type=int, default=18461); a.add_argument('--python'); a.add_argument('--server-src'); a.add_argument('--quick', action='store_true')
    a.add_argument('--compare', type=Path, nargs=2, metavar=('BASE.json', 'NEW.json'), help='compare two result files instead of running')
    rb = sub.add_parser('robustness', help='crash / hang scenarios from user reports (conversation switches, cache churn, long prompts, cancels, ...)')
    rb.add_argument('--config', type=Path, required=True); rb.add_argument('--exe'); rb.add_argument('--out', type=Path, required=True)
    rb.add_argument('--port', type=int, default=18462); rb.add_argument('--python'); rb.add_argument('--server-src')
    rb.add_argument('--scenarios', help='comma list (default: all but pressure)')
    rb.add_argument('--long', type=int, default=200000, help='tokens of the long-prefill prompt')
    rb.add_argument('--switch', type=int, default=80000, help='tokens of the long conversation (past the K/V streaming threshold)')
    rb.add_argument('--idle-s', type=int, default=120); rb.add_argument('--stall-s', type=float, default=30); rb.add_argument('--ttft-max-s', type=float, default=900)
    rb.add_argument('--cache-mib', type=int, help='--conversation-cache-mib for the run (default: the config\'s)')
    rb.add_argument('--no-fresh', action='store_true', help='skip the cache-off comparison of resumed replies')
    ch = sub.add_parser('chart', help='social charts from context-sweep results')
    ch.add_argument('--help-chart', action='store_true')
    ch.add_argument('rest', nargs=argparse.REMAINDER)
    cm = sub.add_parser('chart-multi', help='one chart, a row per quantization (several context-sweep folders)')
    cm.add_argument('rest', nargs=argparse.REMAINDER)
    cs = sub.add_parser('chart-multistream', help='total tok/s and same-work speedup vs concurrent conversations (ms.py results)')
    cs.add_argument('rest', nargs=argparse.REMAINDER)
    f = sub.add_parser('freeze-prompts', help='generate a frozen prompt set with a tokenizer dir')
    f.add_argument('--family', required=True); f.add_argument('--tokenizer', type=Path, required=True)
    f.add_argument('--lengths', required=True); f.add_argument('--repeats', type=int, default=3)
    f.add_argument('--prompt-set', default='v1', choices=['v1', 'v2'])
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['chart-multistream']:
        from . import chart_multistream
        return chart_multistream.main(argv[1:])
    if argv[:1] == ['chart-multi']:   # its options start with '--', which argparse.REMAINDER does not take
        from . import chart_multi
        return chart_multi.main(argv[1:])
    if argv[:1] == ['chart']:        # pass-through suites keep their own options
        from . import chart
        return chart.main(argv[1:])
    if argv[:1] == ['strata-bench']:
        from . import strata_bench
        return strata_bench.main(argv[1:])
    args = ap.parse_args(argv)
    if args.suite == 'context-sweep':
        from . import context_sweep
        context_sweep.run(family=args.family, text=args.text, out=args.out, lengths=[int(x) for x in args.lengths.split(',')] if args.lengths else None,
                          repeats=args.repeats, output_tokens=args.output_tokens, config=args.config, exe=args.exe, port=args.port, url=args.url,
                          key=args.key, model=args.model, quant=args.quant, model_label=args.model_label, python=args.python, server_src=args.server_src,
                          extra_args=args.arg, dry_run=args.dry_run, rotate_repeats=args.rotate_repeats, prompt_set=args.prompt_set, warmups=args.warmups)
    elif args.suite == 'concurrency':
        from . import concurrency
        concurrency.run(out=args.out, streams=[int(x) for x in args.streams.split(',')], lengths=args.lengths.split(','), output_tokens=args.output_tokens,
                        config=args.config, exe=args.exe, port=args.port, url=args.url, key=args.key, model=args.model, quant=args.quant, model_label=args.model_label,
                        python=args.python, server_src=args.server_src, extra_args=args.arg, dry_run=args.dry_run)
    elif args.suite == 'strata-bench':
        from . import strata_bench
        return strata_bench.main(args.rest)
    elif args.suite == 'ab-window':
        from . import ab_window
        return ab_window.main(args)
    elif args.suite == 'robustness':
        from . import robustness
        return robustness.main(args)
    elif args.suite == 'chart':
        from . import chart
        return chart.main(args.rest)
    elif args.suite == 'chart-multi':
        from . import chart_multi
        return chart_multi.main(args.rest)
    elif args.suite == 'freeze-prompts':
        from . import prompts
        enc = prompts.encoder(args.tokenizer)
        ns = [int(x) for x in args.lengths.split(',')]
        for text in ('english', 'code'):
            for n in ns:
                for r in range(args.repeats):
                    prompts.freeze(args.family, text, n, r, enc, pset=args.prompt_set)
            prompts.freeze(args.family, text, ns[0], 9, enc, pset=args.prompt_set)
        print('frozen under', prompts.frozen_path(args.family, 'english', ns[0], 0, args.prompt_set).parent.parent)


if __name__ == '__main__':
    import signal
    # a SIGTERM (timeout, a killed job) unwinds like Ctrl-C: the server context's __exit__ stops the server and its engine
    # (the default action ended the tool and left the engine holding the GPU)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(main())
