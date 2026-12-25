"""Suite `robustness` (`robust-v2`): the usage patterns users' crash and hang reports came from, as pass / fail scenarios.

The speed suites read one prompt per request with every cache off, so they never park a conversation, switch the K/V's form,
cancel a request, or interleave clients.  Users do all of that at once.  Each scenario below is the shape of one or more
reports; a scenario FAILS on: the server or engine exiting, a request error, a stall (no streamed token for --stall-s seconds
once the reply started, or no first token within --ttft-max-s), a crash / hang line in the engine log (SIGSEGV, GPU hang,
verify timed out, watchdog, illegal memory access), or a new amdgpu error line in the kernel log (when readable).
A resumed conversation's reply is also compared with a fresh full read of the same messages on a cache-off engine (`fresh`
column).  A restored K/V written by decode or in other chunks need not be bit-identical to one written by one prefill: a greedy
reply may take another token at a near-tie, even the first, and drift ("diverge", counted only).  WARN when a differing resumed
reply looks degenerate (empty, a repeating pattern, control characters).  What the restored K/V holds is checked by recall: a
conversation with planted codes asks for them on its odd turns from turn 3 (0 of 3 fails, fewer warns).

Scenarios (--scenarios, default all but `pressure`):
  conv-switch   long A past the K/V streaming threshold -> short B (another conversation) -> A resumed -> B resumed   (#35 #36 #24)
  cache-churn   4 conversations of mixed length, round robin, 3 turns each, a small cache budget: park / evict / restore  (#35 #24)
  long-prefill  one prompt of --long tokens with 3 planted codes, codes must come back                                 (#31 #16 #25)
  cancel        a client that drops mid prompt read and one that drops mid reply, then a normal request             (#24 #14)
  concurrent    4 clients at once (distinct conversations), then each resumed                                         (multi entries)
  idle-wake     --idle-s seconds idle, then a request                                                                  (#33)
  pressure      forced memory compaction every 3 s during a long request (needs `sudo -n`; host-level, opt-in)        (#22)

    python -m strata_benchmarks robustness --config CFG.json [--exe EXE] --out DIR [--scenarios a,b] [--long 200000] [--switch 80000]
"""
import contextlib
import http.client
import json
import os
import random
import re
import socket
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from . import PROTOCOLS, protocol, runner

PROTOCOL = PROTOCOLS['robustness']
ALL = ['conv-switch', 'cache-churn', 'long-prefill', 'cancel', 'concurrent', 'idle-wake']
BAD_LOG = re.compile(r'SIGSEGV|Segmentation fault|signal 11|GPU Hang|HW Exception|verify: timed out|watchdog (fired|reload|restart)|illegal memory access|'
                     r'hipError[A-Z]|Memory access fault|core dumped|terminate called|Aborted|non-finite logits', re.I)
BAD_KERNEL = re.compile(r'amdgpu.*(fault|timeout|hang|reset|ring .* timeout)|Bad page|BUG:|general protection', re.I)
WORDS = ['alpha', 'beta', 'gamma', 'delta', 'omega', 'sigma', 'kappa', 'lambda']
TOK_PER_WORD = 2.9   # 'gamma41 ' is ~2.9 tokens with the Qwen tokenizers (measured: 21000 words ~ 61K tokens)


def filler(tokens, seed):
    """~`tokens` tokens of a filler list unique to `seed` (no two conversations share a prefix), with 3 planted codes."""
    rnd = random.Random(seed)
    n = max(1, int(tokens / TOK_PER_WORD))
    w = ['%s%d' % (WORDS[rnd.randrange(8)], rnd.randrange(97)) for _ in range(n)]
    codes = ['%s-%04d' % (WORDS[rnd.randrange(8)].upper(), rnd.randrange(10000)) for _ in range(3)]
    for k, c in enumerate(codes):
        w.insert((k + 1) * len(w) // 4, '(audit reference number %d: %s)' % (k + 1, c))
    return 'Here is a long inventory list; read it.\n' + ' '.join(w) + '\n\n', codes


class Health:
    """Engine log + kernel log watch over a scenario."""

    def __init__(self, out):
        self.log = Path(out) / 'engine.log'
        self.pos = self.log.stat().st_size if self.log.exists() else 0
        self.k0 = self._kernel()

    @staticmethod
    def _kernel():
        for cmd in (['journalctl', '-k', '-n', '400', '--no-pager', '-q'], ['dmesg']):
            try:
                return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.splitlines()
            except Exception:
                pass
        return None

    def check(self):
        bad = []
        if self.log.exists():
            with self.log.open('rb') as f:
                f.seek(self.pos); new = f.read().decode('utf-8', 'replace'); self.pos = f.tell()
            bad += ['engine: ' + l.strip()[:200] for l in new.splitlines() if BAD_LOG.search(l)]
        k1 = self._kernel()
        if self.k0 is not None and k1 is not None:
            seen = set(self.k0)
            bad += ['kernel: ' + l.strip()[:200] for l in k1 if l not in seen and BAD_KERNEL.search(l)]
            self.k0 = k1
        return bad


def ask(base, msgs, max_tokens=96, stall_s=30, ttft_max_s=900, drop_after=None, timeout=3600, tools=None):
    """Streamed request.  -> dict(text, ttft_s, max_gap_s, wall_s, error, dropped).  drop_after=('prefill'|'decode', secs)
    closes the connection that long after the start (prefill) or after the first token (decode), on a timer: nothing need arrive.
    ttft_s None in a dropped answer: it was dropped before the first token."""
    body = {'model': 'x', 'messages': msgs, 'temperature': 0, 'max_tokens': max_tokens, 'stream': True,
            'chat_template_kwargs': {'enable_thinking': False}}
    if tools:
        body['tools'] = tools
    u = urllib.parse.urlsplit(base)
    conn = (http.client.HTTPSConnection if u.scheme == 'https' else http.client.HTTPConnection)(u.netloc, timeout=max(stall_s, ttft_max_s))
    t0 = time.monotonic(); first = None; last = None; gap = 0.0; text = []; err = None; dropped = False; timer = None

    def drop():
        nonlocal dropped
        dropped = True
        try:
            conn_sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def arm():
        nonlocal timer
        timer = threading.Timer(drop_after[1], drop); timer.daemon = True; timer.start()
    try:
        conn.connect()
        conn_sock = conn.sock                 # http.client lets go of it when the answer says "Connection: close"
        conn.request('POST', u.path.rstrip('/') + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        if drop_after and drop_after[0] == 'prefill':
            arm()
        with contextlib.closing(conn), conn.getresponse() as f:
            if f.status >= 400:
                raise RuntimeError('HTTP %d: %s' % (f.status, f.read(300).decode('utf-8', 'replace')))
            for raw in f:
                now = time.monotonic()
                if dropped:
                    break
                line = raw.decode().strip()
                if not line.startswith('data:'):
                    continue
                d = line[5:].strip()
                if d == '[DONE]':
                    break
                e = json.loads(d)
                if 'error' in e:
                    err = str(e['error'])[:300]; break
                for ch in e.get('choices', []):
                    dl = ch.get('delta', {})
                    piece = (dl.get('content') or '') + json.dumps(dl.get('tool_calls')) if dl.get('tool_calls') else (dl.get('content') or '')
                    if piece:
                        if first is None:
                            first = now - t0
                            if drop_after and drop_after[0] == 'decode':
                                arm()
                        elif last is not None:
                            gap = max(gap, now - last)
                        last = now; text.append(piece)
                if now - t0 > timeout:
                    err = 'timeout'; break
    except Exception as e:   # a socket timeout here is a stall: nothing arrived for max(stall_s, ttft_max_s)
        if not dropped:
            err = repr(e)[:300]
    finally:
        if timer is not None:
            timer.cancel()
        conn.close()
    if dropped:
        err = None
    res = dict(text=''.join(text), ttft_s=first, max_gap_s=round(gap, 2), wall_s=round(time.monotonic() - t0, 2), error=err, dropped=dropped)
    if not err and not dropped:
        if first is None:
            res['error'] = 'no reply'
        elif gap > stall_s:
            res['error'] = 'stall %.1f s between tokens' % gap
        elif first > ttft_max_s:
            res['error'] = 'first token after %.0f s' % first
    return res


class Conv:
    def __init__(self, name, tokens, seed):
        self.name = name
        pre, self.codes = filler(tokens, seed) if tokens > 0 else ('', [])
        self.msgs = [{'role': 'user', 'content': pre + 'Turn 1 of conversation %s: write two sentences about rivers.' % name}]
        self.turn = 1
        self.asks_codes = False

    def follow(self, reply):
        # [claude 12-18] robust-v2: a conversation with planted codes asks for them every odd turn from turn 3 on - a resumed
        # (parked / restored / re-streamed) K/V must still hold its prompt, which a text compare with a fresh read cannot show
        # (greedy replies of a restored K/V may take another token at a near-tie and drift)
        self.turn += 1
        if self.codes and self.turn % 2 == 1:
            q = ('Turn %d of conversation %s: list every code of the form WORD-NNNN that appears in the list in my first message, '
                 'nothing else.' % (self.turn, self.name))
        else:
            q = 'Turn %d of conversation %s: two sentences about mountains.' % (self.turn, self.name)
        self.asks_codes = 'WORD-NNNN' in q
        self.msgs = self.msgs + [{'role': 'assistant', 'content': reply}, {'role': 'user', 'content': q}]


def degenerate(t):
    """[claude 12-18] a reply that is empty, mostly one repeating pattern, or full of control characters"""
    t = t.strip()
    if len(t) < 8: return True
    if sum(1 for c in t if ord(c) < 32 and c not in '\n\t') > len(t) // 20: return True
    chunks = [t[i:i + 8] for i in range(0, len(t) - 7, 8)]
    return len(chunks) >= 8 and len(set(chunks)) < len(chunks) * 0.3


def run(config, exe, out, port, python=None, server_src=None, scenarios=None, long_tokens=200000, switch_tokens=80000,
        idle_s=120, stall_s=30, ttft_max_s=900, cache_mib=None, fresh=True, log=print):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    scenarios = scenarios or ALL
    cfg = runner.resolve_config(config, exe, port, no_conversation_cache=False)   # the cache ON: the default users run
    if cache_mib is not None:
        cfg['args'] = list(cfg['args']) + ['--conversation-cache-mib', str(cache_mib)]
    meta = protocol.meta('robustness', PROTOCOL, family=cfg.get('dflash2', {}).get('family', 'unknown'), engine=cfg.get('exe'), config=cfg,
                         scenarios=scenarios, long_tokens=long_tokens, switch_tokens=switch_tokens, stall_s=stall_s)
    results = []; checks = []   # checks: (scenario, label, msgs, reply) compared with a fresh read at the end

    def scenario(name, body):
        sdir = out / name; sdir.mkdir(exist_ok=True)
        row = dict(scenario=name, verdict='PASS', problems=[], steps=[])
        t0 = time.time()
        try:
            c = dict(cfg); c['log'] = str(sdir / 'engine.log')   # this scenario's own log (a config's 'log' would hide its crash lines)
            with runner.Server(c, cfg.get('port', port), sdir, python, server_src) as base:
                h = Health(sdir)
                body(base, row, h)
                row['problems'] += h.check()
        except Exception as e:
            row['problems'].append('server: ' + repr(e)[:300])
        for s in row['steps']:
            if s.get('error'):
                row['problems'].append('%s: %s' % (s['step'], s['error']))
        if row['problems']:
            row['verdict'] = 'FAIL'
        elif row.get('warn'):
            row['verdict'] = 'WARN'
            row['problems'] += row['warn']
        row['secs'] = round(time.time() - t0)
        results.append(row)
        log('%-13s %s %ds %s' % (name, row['verdict'], row['secs'], '; '.join(row['problems'])[:400]))
        (out / 'robustness.json').write_text(json.dumps(dict(meta=meta, results=results), indent=1, ensure_ascii=False) + '\n')

    def step(row, label, base, conv=None, msgs=None, check=False, **kw):
        m = msgs if msgs is not None else conv.msgs
        r = ask(base, m, stall_s=stall_s, ttft_max_s=ttft_max_s, **kw)
        r['step'] = label
        row['steps'].append({k: (v[:200] if k == 'text' else v) for k, v in r.items()})
        if check and not r['error'] and not r['dropped']:
            checks.append((row['scenario'], label, m, r['text']))
        if conv is not None and not r['error'] and not r['dropped']:
            if conv.codes and conv.turn == 1 and label.endswith('codes'):
                row.setdefault('codes_found', []).append(sum(c in r['text'] for c in conv.codes))
            if conv.codes and conv.asks_codes:   # a resumed conversation's recall: 0 of 3 fails, fewer than 3 warns
                n = sum(c in r['text'] for c in conv.codes)
                row.setdefault('recall', []).append('%s %d/3' % (label, n))
                if n == 0:
                    row['problems'].append('%s: none of the 3 planted codes recalled (%r)' % (label, r['text'][:120]))
                elif n < 3:
                    row.setdefault('warn', []).append('%s recalled %d/3 codes' % (label, n))
            conv.follow(r['text'])
        return r

    if 'conv-switch' in scenarios:
        def body(base, row, h):
            a = Conv('A', switch_tokens, 1); b = Conv('B', 0, 2)
            step(row, 'A1 long', base, a); step(row, 'B1 short', base, b)
            step(row, 'A2 resumed', base, a, check=True); step(row, 'B2 resumed', base, b, check=True)
            step(row, 'A3 resumed', base, a, check=True)
        scenario('conv-switch', body)
    if 'cache-churn' in scenarios:
        def body(base, row, h):
            cs = [Conv('C%d' % i, t, 10 + i) for i, t in enumerate([8000, 40000, switch_tokens + 10000, 20000])]
            for turn in range(3):
                for c in cs:
                    step(row, '%s turn %d' % (c.name, turn + 1), base, c, check=turn > 0)
        scenario('cache-churn', body)
    if 'long-prefill' in scenarios:
        def body(base, row, h):
            c = Conv('L', long_tokens, 20)
            c.msgs[-1]['content'] = c.msgs[-1]['content'].replace('write two sentences about rivers.',
                                                                    'list the three audit reference numbers in the list, nothing else.')
            r = step(row, 'L1 codes', base, c, max_tokens=64)
            if not r['error'] and sum(x in r['text'] for x in c.codes) < 3:
                row['problems'].append('long-prefill: %d of 3 codes back' % sum(x in r['text'] for x in c.codes))
        scenario('long-prefill', body)
    if 'cancel' in scenarios:
        def body(base, row, h):
            c = Conv('X', switch_tokens, 30)
            r = step(row, 'drop in prompt read', base, c, drop_after=('prefill', 3.0))
            if not r['error'] and (not r['dropped'] or r['ttft_s'] is not None):
                row.setdefault('warn', []).append('drop in prompt read: the first token came before the drop, so no prompt read was cancelled '
                                                  '(it needs a longer prompt: switch_tokens)')
            c2 = Conv('Y', 4000, 31)
            step(row, 'drop in reply', base, c2, max_tokens=512, drop_after=('decode', 1.0))
            step(row, 'after drops', base, Conv('Z', 2000, 32), check=True)
            step(row, 'X again', base, Conv('X', switch_tokens, 30), check=True)
        scenario('cancel', body)
    if 'concurrent' in scenarios:
        def body(base, row, h):
            cs = [Conv('P%d' % i, t, 40 + i) for i, t in enumerate([2000, 16000, 40000, 6000])]
            for turn in range(2):
                ths = [threading.Thread(target=step, args=(row, '%s turn %d' % (c.name, turn + 1), base, c), kwargs=dict(check=turn > 0)) for c in cs]
                for t in ths: t.start()
                for t in ths: t.join()
        scenario('concurrent', body)
    if 'idle-wake' in scenarios:
        def body(base, row, h):
            step(row, 'before idle', base, Conv('I', 2000, 50))
            time.sleep(idle_s)
            step(row, 'after %ds idle' % idle_s, base, Conv('J', 2000, 51), check=True)
        scenario('idle-wake', body)
    if 'pressure' in scenarios:
        def body(base, row, h):
            stop = threading.Event()
            def compact():
                while not stop.is_set():
                    subprocess.run(['sudo', '-n', 'sh', '-c', 'echo 1 > /proc/sys/vm/compact_memory'], capture_output=True)
                    stop.wait(3)
            t = threading.Thread(target=compact); t.start()
            try:
                c = Conv('M', long_tokens // 2, 60)
                step(row, 'M1 under compaction', base, c, max_tokens=256)
                step(row, 'M2 under compaction', base, c, max_tokens=256, check=True)
            finally:
                stop.set(); t.join()
        scenario('pressure', body)

    if fresh and checks:   # one cache-off engine: every resumed reply against a full read of the same messages
        fcfg = runner.resolve_config(config, exe, port, no_conversation_cache=True)
        fdir = out / 'fresh'; fdir.mkdir(exist_ok=True)
        fcfg['log'] = str(fdir / 'engine.log')
        rows = []
        try:
            with runner.Server(fcfg, fcfg.get('port', port), fdir, python, server_src) as base:
                for sc, label, m, text in checks:
                    r = ask(base, m, stall_s=stall_s, ttft_max_s=ttft_max_s)
                    rows.append(dict(scenario=sc, step=label, same=(r['text'] == text), error=r['error'], cached=text[:300], fresh=r['text'][:300]))
        except Exception as e:
            rows.append(dict(scenario='fresh', step='server', same=False, error=repr(e)[:300]))
        for x in rows:   # [claude 12-18] how far the two replies agree, and whether the resumed one looks broken
            a, b = x.get('cached') or '', x.get('fresh') or ''
            k = 0
            while k < min(len(a), len(b)) and a[k] == b[k]: k += 1
            x['agree_chars'] = k
            x['broken'] = (not x['same']) and degenerate(a)
        for row in results:
            mine = [x for x in rows if x['scenario'] == row['scenario']]
            same = sum(x['same'] for x in mine); later = sum((not x['same']) and not x['broken'] for x in mine)
            bad = [x for x in mine if x['broken']]
            row['fresh'] = '%d/%d identical' % (same, len(mine)) + (', %d diverge' % later if later else '') + (', %d BROKEN' % len(bad) if bad else '')
            if row['verdict'] == 'PASS' and bad:
                row['verdict'] = 'WARN'
                row['problems'].append('resumed reply looks degenerate: %s' % ', '.join(x['step'] for x in bad))
        log('fresh reads: ' + ', '.join('%s %s' % (r['scenario'], r.get('fresh')) for r in results))
        (out / 'fresh.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False) + '\n')
    (out / 'robustness.json').write_text(json.dumps(dict(meta=meta, results=results), indent=1, ensure_ascii=False) + '\n')
    lines = ['| scenario | verdict | secs | fresh | problems |', '|---|---|---|---|---|']
    lines += ['| %s | %s | %s | %s | %s |' % (r['scenario'], r['verdict'], r['secs'], r.get('fresh', '-'), '; '.join(r['problems'])[:300] or '-') for r in results]
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    log('\n'.join(lines))
    return 1 if any(r['verdict'] == 'FAIL' for r in results) else 0


def main(args):
    return run(args.config, args.exe, args.out, args.port, args.python, args.server_src,
               [x for x in args.scenarios.split(',')] if args.scenarios else None, args.long, args.switch, args.idle_s, args.stall_s,
               args.ttft_max_s, args.cache_mib, not args.no_fresh)
