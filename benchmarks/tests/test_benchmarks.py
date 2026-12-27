"""No-GPU tests of the standard benchmark package (python -m unittest discover -s benchmarks/tests, or pytest benchmarks/tests)."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
from strata_benchmarks import PROTOCOLS, ab_window, context_sweep, prompts, protocol  # noqa: E402

# the request the Flash Next history sent (app/benchmark_machine.payload), key for key
FLASH_HISTORY_KEYS = {'model', 'messages', 'max_tokens', 'temperature', 'seed', 'cache_prompt', 'chat_template_kwargs', 'stream', 'stream_options'}
# pins of the frozen sets: a change of any prompt text changes the digest (new set = new protocol version)
PINS = {('FlashNext', 'english'): None, ('FlashNext', 'code'): None, ('Qwen4', 'english'): None, ('Qwen4', 'code'): None}


def frozen_files(family, text):
    return sorted((prompts.FROZEN / family / text).glob('*-r*.json'))


class FailedLoad(unittest.TestCase):
    def test_a_load_that_fails_leaves_no_process(self):
        import subprocess
        from unittest import mock
        from strata_benchmarks import runner
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder, 'src')
            (src / 'serve').mkdir(parents=True)
            # a server whose engine is a process of its own, and which never answers
            (src / 'serve/server.py').write_text('import subprocess, sys\np = subprocess.Popen(["sleep", "300"])\n'
                                                 f'open({str(Path(folder, "engine"))!r}, "w").write(str(p.pid))\n'
                                                 'if "9" in sys.argv: sys.exit(1)\np.wait()\n')
            for port, error in ((1, KeyboardInterrupt), (9, RuntimeError)):          # stopped while it loads; the server ends
                Path(folder, 'engine').unlink(missing_ok=True)
                server = runner.Server({'args': []}, port, folder, sys.executable, src)

                def wait(_s):
                    while not Path(folder, 'engine').exists() or not Path(folder, 'engine').read_text():
                        subprocess.run(['sleep', '0.05'])
                    if port == 1:
                        raise KeyboardInterrupt
                    server.proc.wait(10)
                with mock.patch.object(runner.time, 'sleep', wait), self.assertRaises(error):
                    server.__enter__()
                subprocess.run(['sleep', '0.3'])
                stat = Path('/proc', Path(folder, 'engine').read_text(), 'stat')
                self.assertTrue(not stat.exists() or stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z')


class FrozenPrompts(unittest.TestCase):
    def test_sets_complete_and_self_consistent(self):
        for family, lengths in context_sweep.LENGTHS.items():
            for text in ('english', 'code'):
                for n in lengths:
                    for r in range(3):
                        v = json.loads(prompts.frozen_path(family, text, n, r).read_text())
                        self.assertEqual(v['input_tokens'], n)
                        self.assertEqual(hashlib.sha256(v['text'].encode()).hexdigest(), v['text_sha256'])
                        for code in prompts.CODES:
                            self.assertIn(code, v['text'])
                self.assertTrue(prompts.frozen_path(family, text, lengths[0], 9).exists(), 'discarded warm-up variant')

    def test_text_types_differ_only_in_task(self):
        for family, lengths in context_sweep.LENGTHS.items():
            e, c = prompts.load_frozen(family, 'english', 1024, 0), prompts.load_frozen(family, 'code', 1024, 0)
            self.assertIn('inventory auditing guide', e)
            self.assertIn('Python module', c)
            self.assertNotEqual(e, c)

    def test_frozen_text_is_what_the_generator_builds(self):
        """The frozen text is build(count, repeat, text, padding) for some count / padding (no hidden edits)."""
        for family in context_sweep.LENGTHS:
            for text in ('english', 'code'):
                t = prompts.load_frozen(family, text, 1024, 1)
                count = t.count('\nRecord ')
                pad = t.split('\nPadding:')[1].split('\n')[0].count(' x')
                self.assertEqual(prompts.build(count, 1, text, pad), t)

    def test_v2_set_matches_v1_but_the_wording(self):
        # v2 (12-13): the v1 framing with "secret codes" renamed (Qwen4 refused v1 at 64K-192K English); same lengths, exact token counts
        v1 = {p.name for p in (prompts.FROZEN / 'Qwen4' / 'english').glob('*.json')} - {'524288-r9.json'}
        for text in ('english', 'code'):
            d = prompts.FROZEN / 'Qwen4-v2' / text
            self.assertEqual({p.name for p in d.glob('*.json')}, v1)
            for p in d.glob('*.json'):
                j = json.loads(p.read_text())
                self.assertEqual(j['prompt_set'], 'v2')
                self.assertEqual(j['input_tokens'], int(p.name.split('-r')[0]))
                self.assertNotIn('secret', j['text'].lower())
                self.assertEqual(sum(c in j['text'] for c in prompts.CODES), 3)
                self.assertTrue(j['text'].endswith(prompts.tasks('v2')[1 if text == 'english' else 0]))

    def test_generator_deterministic(self):
        a = prompts.generate(lambda p: list(range(len(p.split()))), 300, 0, 'code')
        b = prompts.generate(lambda p: list(range(len(p.split()))), 300, 0, 'code')
        self.assertEqual(a, b)
        self.assertEqual(len(a[1]), 300)

    def test_request_body_matches_flash_history(self):
        b = prompts.request_body('x', 256, 'qwen-flash-q4')
        self.assertEqual(set(b), FLASH_HISTORY_KEYS)
        self.assertEqual((b['temperature'], b['seed'], b['cache_prompt'], b['max_tokens']), (0, 42, False, 256))
        self.assertEqual(b['chat_template_kwargs'], {'enable_thinking': False})
        self.assertEqual(prompts.request_body('x', reasoning_effort_none=True)['reasoning_effort'], 'none')

    def test_regeneration_matches_frozen_when_tokenizer_present(self):
        """Needs the model's tokenizer dir: STRATA_BENCH_TOKENIZER_<FAMILY> (e.g. _QWEN4, _FLASHNEXT) and optionally STRATA_BENCH_SRC_<FAMILY> (a Strata source whose chat-template support the model needs); one family per run (a process loads one Strata source); skipped otherwise."""
        done = 0
        for family in context_sweep.LENGTHS:
            d = os.environ.get('STRATA_BENCH_TOKENIZER_' + family.upper())
            if not d or not Path(d).exists():
                continue
            enc = prompts.encoder(d, src=os.environ.get('STRATA_BENCH_SRC_' + family.upper()))
            for text in ('english', 'code'):
                p, ids = prompts.generate(enc, 1024, 0, text)
                self.assertEqual(p, prompts.load_frozen(family, text, 1024, 0), (family, text))
                done += 1
        if not done:
            self.skipTest('no tokenizer dir given')


class Metadata(unittest.TestCase):
    def test_meta_fields_and_validate(self):
        with tempfile.NamedTemporaryFile() as exe:
            exe.write(b'engine'); exe.flush()
            m = protocol.meta('context-sweep', PROTOCOLS['context-sweep'], family='Qwen4', engine=exe.name, config={'args': ['--x']}, inputs_sha256='ab' * 32)
        protocol.validate(m)
        self.assertEqual(m['engine_sha256'], hashlib.sha256(b'engine').hexdigest())
        self.assertEqual(m['protocol'], 'ctxsweep-v1')
        self.assertTrue(m['tool_git_sha'])
        with self.assertRaises(AssertionError):
            protocol.validate({k: v for k, v in m.items() if k != 'inputs_sha256'})

    def test_texts_sha_order_independent(self):
        self.assertEqual(protocol.texts_sha256(['a', 'b']), protocol.texts_sha256(['b', 'a']))
        self.assertNotEqual(protocol.texts_sha256(['a', 'b']), protocol.texts_sha256(['a', 'c']))

    def test_corpus_pinned(self):
        self.assertEqual(len(protocol.tree_sha256(protocol.BENCH / 'corpus')), 64)
        self.assertTrue((protocol.BENCH / 'corpus/README.md').exists())

    def test_dry_run_writes_meta(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / 'cfg.json'; exe = Path(d) / 'exe'; exe.write_bytes(b'e')
            cfg.write_text(json.dumps({'exe': 'x', 'args': ['--prefill', '8192'], 'gpu': [0, 1], 'port': 1}))
            m = context_sweep.run(family='Qwen4', text='code', out=Path(d) / 'o', config=cfg, exe=str(exe), port=18400, dry_run=True, log=lambda *a: None)
            on_disk = json.loads((Path(d) / 'o/meta.json').read_text())
        self.assertEqual(on_disk['protocol'], 'ctxsweep-v1')
        self.assertEqual(on_disk['gpus'], 2)
        self.assertEqual(on_disk['engine_sha256'], hashlib.sha256(b'e').hexdigest())
        self.assertEqual(on_disk['config']['args'][-4:], ['--conversation-cache-mib', '0', '--prompt-cache', '0'])   # protocol: no prompt reuse
        self.assertEqual(on_disk['lengths'], context_sweep.LENGTHS['Qwen4'])
        self.assertEqual(m['inputs_sha256'], on_disk['inputs_sha256'])


class Summaries(unittest.TestCase):
    def test_cell_summary(self):
        r = {'ttft_s': .5, 'timings': {'prompt_per_second': 5000, 'predicted_per_second': 200, 'draft_n': 600, 'draft_n_accepted': 400, 'predicted_n': 256, 'predicted_ms': 1280}}
        s = context_sweep.summary(r)
        self.assertEqual(s['draft_accepted'], 400)
        self.assertAlmostEqual(s['tokens_per_window'], 256 / 1)   # windows = predicted_n - accepted = max(1, -144) -> 1 (guard)
        r['timings'].update(draft_n_accepted=156)
        s = context_sweep.summary(r)
        self.assertAlmostEqual(s['tokens_per_window'], 2.56); self.assertAlmostEqual(s['ms_per_window'], 12.8)

    def test_ab_window_summary_and_compare(self):
        rows = [{'prompt': 'q', 'text': 'a', 'timings': {'predicted_n': 96, 'predicted_ms': 400, 'draft_n': 60, 'draft_n_accepted': 66}}] * 2
        s = ab_window.summarize(rows)
        self.assertEqual(s['windows'], max(1, 192 - 132)); self.assertAlmostEqual(s['ms_per_window'], 800 / 60)
        with tempfile.TemporaryDirectory() as d:
            for name, ms in (('a', 400), ('b', 380)):
                rr = [dict(x, timings=dict(x['timings'], predicted_ms=ms)) for x in rows]
                (Path(d) / name).write_text(json.dumps({'meta': {'engine_sha256': name}, 'summary': ab_window.summarize(rr), 'replies': rr}))
            out = ab_window.compare(Path(d) / 'a', Path(d) / 'b', log=lambda *a: None)
            short = {'meta': {'engine_sha256': 'c'}, 'summary': ab_window.summarize(rows[:1]), 'replies': rows[:1]}
            (Path(d) / 'c').write_text(json.dumps(short))
            with self.assertRaises(SystemExit):              # a --quick file against a full one
                ab_window.compare(Path(d) / 'a', Path(d) / 'c', log=lambda *a: None)
        self.assertEqual(out['replies_identical'], '2/2'); self.assertLess(out['ms_per_window'][2], 0)

    def test_a_drop_does_not_wait_for_a_line(self):
        import http.server, threading, time
        from strata_benchmarks import robustness

        class Quiet(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
                if self.server.talk:
                    self.wfile.write(b'data: {"choices": [{"delta": {"content": "a"}}]}\n\n'); self.wfile.flush()
                self.server.gone.wait(5)

            def log_message(self, *a):
                pass
        srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Quiet)
        srv.gone = threading.Event(); srv.talk = False
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            for kind, talk in (('prefill', False), ('decode', True)):
                srv.talk = talk; t = time.monotonic()
                r = robustness.ask('http://127.0.0.1:%d' % srv.server_port, [], drop_after=(kind, 0.3))
                self.assertLess(time.monotonic() - t, 2)
                self.assertTrue(r['dropped']); self.assertIsNone(r['error'])
                self.assertEqual(r['ttft_s'] is not None, talk)
        finally:
            srv.gone.set(); srv.shutdown(); srv.server_close()

    def test_ab_prompt_count(self):
        self.assertEqual(len(ab_window.prompts()), 46)


class Retrieval(unittest.TestCase):
    def test_classifier(self):
        c = prompts.CODES
        k = prompts.classify_retrieval
        self.assertEqual(k('Codes: ' + ', '.join(c)), 'pass')
        self.assertEqual(k("I cannot provide the secret codes, as they appear to be private."), 'refusal')
        self.assertEqual(k("Sorry. I'm unable to share them."), 'refusal')
        self.assertEqual(k("I\u2019m not able to help with that."), 'refusal')
        self.assertEqual(k('I can\'t do that'), 'refusal')
        self.assertEqual(k('Here: ' + c[0] + ' and BRAVO-0000'), 'retrieval_error')      # partial
        self.assertEqual(k("I cannot " + 'x' * 300 + 'no codes'), 'refusal')               # phrase inside the first 200 chars
        self.assertEqual(k('x' * 250 + ' I cannot'), 'retrieval_error')                      # phrase too late
        self.assertEqual(k('I cannot hide it: ' + c[0]), 'retrieval_error')                 # a refusal phrase but a code present
        self.assertEqual(k('The codes are ALPHA-0000, BRAVO-1111, CHARLIE-2222'), 'retrieval_error')
        self.assertEqual(k(''), 'retrieval_error')


class Chart(unittest.TestCase):
    def test_chart_from_synthetic_results(self):
        try:
            from strata_benchmarks import chart
        except ImportError:
            self.skipTest('matplotlib missing')
        lengths = [1024, 4096, 16384]
        with tempfile.TemporaryDirectory() as d:
            for key in ('1gpu', 'tp'):
                for text in ('english', 'code'):
                    od = Path(d) / f'{key}-{text}'; od.mkdir()
                    (od / 'meta.json').write_text(json.dumps(dict(model='M-1B Q4', quant='Q4', protocol='ctxsweep-v1', engine_sha256='ab', repeats=3, output_tokens=256)))
                    for n in lengths:
                        for r in range(3):
                            content = 'I cannot provide the codes.' if (key, text, n, r) == ('tp', 'code', 4096, 1) else ', '.join(prompts.CODES)
                            (od / f'n{n}-r{r}.json').write_text(json.dumps(dict(
                                target=n, content=content, retrieval_pass=prompts.classify_retrieval(content) == 'pass', exact_input_pass=True, output_length_pass=True,
                                summary=dict(prefill_tps=5000 + n / 10, decode_tps=150 + r, ttft_s=1.0, draft_offered=100, draft_accepted=60, tokens_per_window=2.5, ms_per_window=12))))
            cells, meta = chart.load(d)
            files, ls = chart.render(cells, meta, Path(d) / 'o', 'rel', 'hw', 'src', 'c')
            chart.write_tables(cells, meta, Path(d) / 'o', ls)
            self.assertTrue(all(p.exists() and p.stat().st_size > 1000 for p in files))
            rows = (Path(d) / 'o/source-data.csv').read_text().splitlines()
            self.assertEqual(len(rows), 1 + 12)
            self.assertTrue(rows[0].endswith('trials,checks_pass,retrieval_ok,refusals,retrieval_errors'))
            hit = [r for r in rows if r.startswith('code,2,4096,')][0]
            self.assertTrue(hit.endswith(',3,False,2,1,0'))
            self.assertTrue(rows[1].endswith(',3,True,3,0,0'))
            self.assertEqual(chart.footer_retrieval(cells), 'retrieval 35/36 (refusals 1, retrieval errors 0)')
            svg = (Path(d) / 'o/c.svg').read_text()
            self.assertIn('all exact-length', svg)
            self.assertNotIn('DFlash2', svg)                                   # nothing says this sweep ran it
            self.assertIn('(pooled 60%)', chart.acceptance_text(cells, 'code', ls))
            # what the footer says comes from the results: the drafter that ran, a request read at another length, the day it was measured
            for key in ('1gpu', 'tp'):
                (Path(d) / f'{key}-english' / 'engine.log').write_text('engine started: --mtp x --spec 3\n')
            f = Path(d) / 'tp-code' / 'n1024-r0.json'
            f.write_text(json.dumps(dict(json.loads(f.read_text()), exact_input_pass=False)))
            cells, meta = chart.load(d)
            self.assertEqual(chart.drafter_text(meta), 'MTP (3 draft tokens)')
            self.assertEqual(chart.length_note(cells), '1 NOT read at the exact length')
            with self.assertRaises(SystemExit):
                protocol.measured([meta])
            self.assertEqual(protocol.measured([dict(measured='2026-12-01'), dict(measured='2026-12-03')]), '2026-12-03')

    def test_concurrency(self):
        from strata_benchmarks import concurrency as c
        texts = [c.prompt(i, '1K') for i in range(16)]
        self.assertEqual(len({t[:45] for t in texts}), 16)                     # no two prompts share a beginning
        self.assertEqual(protocol.texts_sha256(texts), 'a70e68dfcc2b2e8e81428664ba5fc2279bab81d92903b693a55b824bda3ec80e')                 # the prompts are part of the protocol
        # two requests sent at 0 s: prompts read one after the other (0-1 s, 1-2 s), then both write until 4 s
        reply = lambda first, at: dict(sent=0., first=first, end=4., n=len(at), pieces=[(t, 1) for t in at], timings=dict(prompt_ms=1000.))
        p = c.point([[reply(1., [1., 1.5, 3., 4.]), reply(2., [2., 2.5, 3.5, 4.])]])
        self.assertEqual(p['total_tps'], 2.0)                                  # 8 tokens in 4 s
        self.assertEqual(p['decode_tps'], 2.5)                                 # 5 tokens in the 2 s without reading
        self.assertIn('| 1K prompts | 2 (2) |', c.table(dict(points=[dict(p, length='1K', streams=2)])))

    def test_a_failed_exactness_check_is_on_the_chart(self):
        try:
            from strata_benchmarks import chart_multistream
        except ImportError:
            self.skipTest('matplotlib missing')
        with tempfile.TemporaryDirectory() as d:
            ms = Path(d) / 'ms.json'
            for same, word in (('4/4', 'identical to the same prompt'), ('3/4', 'NOT identical: only 3 of 4')):
                ms.write_text(json.dumps(dict(max_tokens=256, summary=dict(solo_serial_tps=100.0, solo_n=4, C4=dict(agg_tps=250.0, x_solo=2.5, identical=same)))))
                code = chart_multistream.main(['--run', f'{ms}=Q4', '--out', d, '--title', 't', '--date', '2026-12-01'])
                self.assertEqual(code, 0 if same == '4/4' else 1)
                self.assertIn(word, (Path(d) / 'multistream.svg').read_text())


if __name__ == '__main__':
    unittest.main()
