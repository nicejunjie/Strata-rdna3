"""--debug: one report file for a bug report (serve/debugreport.py).

The end-to-end cases run the real server as its own process with a fake engine (a Python script that speaks the engine's
lines), so a crash, a kill and the cleaning are tested the way a user meets them, without a GPU."""
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock
import urllib.error
import urllib.request
from pathlib import Path

from serve import debugreport as dr
from serve.test_parallel import FAKE_BATCH

ROOT = Path(__file__).resolve().parents[1]
PROMPT, KEY, HOMEDIR, REPLY = "Zebrafinch-prompt-7731", "sk-marked-key-55119", "marked-home-dir", "ok, done"
HF = "hf_MarkedSecretValue42"

# what the real engine does on stderr, plus the ways it can go wrong; a prompt picks one
MORE = r'''
import os, signal
sys.stderr.write("strata: gfx1100 tuned switches on by default: STRATA_X=1\n")
sys.stderr.write("strata serve: opened %s/models/m.gguf\n" % os.path.expanduser("~"))
sys.stderr.write("env STRATA_DEBUG=%s PARENT=%s TRACE=%s\n" % tuple(os.environ.get(k) for k in ("STRATA_DEBUG", "STRATA_DEBUG_PARENT", "STRATA_TRACE")))
sys.stderr.flush()
def went_wrong(pb):
    if b"DOCRASH" in pb:
        sys.stderr.write("strata: hipMemcpy failed: out of memory (layer 7)\n"); sys.stderr.flush()
        os.abort()
    if b"DOKILL" in pb:
        os.kill(os.getpid(), signal.SIGKILL)
    if b"DOWARN" in pb:
        for i in range(60):
            sys.stderr.write("strata serve: WARNING: VRAM free %d MiB is low\n" % i)
        sys.stderr.write("strata prefill: this prompt falls back to the slower path: no room\n"); sys.stderr.flush()
    if b"DOHANG" in pb:
        print("PP 32 99 1 1", flush=True); time.sleep(600)
'''
SEAM = "        mark = b\"NFSOLO\""


def fake_engine() -> str:
    head, rest = FAKE_BATCH.split("\n", 1)
    assert rest.count(SEAM) == 1
    return f"#!{sys.executable}\n{head}\n{MORE}\n" + rest.replace(SEAM, "        went_wrong(pb)\n" + SEAM)


def byte_vocab() -> dict:
    """Token id = byte value (as the fake engine answers), in the usual printable spelling of bytes."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    out, n = {}, 0
    for b in range(256):
        out[chr(b) if b in keep else chr(256 + n)] = b
        n += b not in keep
    for i, t in enumerate(("<|endoftext|>", "<|im_end|>", "<|im_start|>", "<think>", "</think>", "~~")):
        out[t] = 256 + i
    return out


class Redaction(unittest.TestCase):
    def setUp(self):
        self.r = dr.Redactor(home="/home/zoe", user="zoe", hosts=["zoebox.lan"])
        self.r.secret(KEY)

    def test_what_must_go(self):
        for line, bad in (
                (f"key {KEY}", KEY), ("open /home/zoe/m/x.gguf", "zoe"), ("/home/other/x", "other"), (r"C:\Users\Zoe K\x", "Zoe"),
                ("on zoebox.lan by zoe", "zoe"), ("peer 192.168.4.17:8080", "192.168"), ("at fe80::1ff:fe23:4567:890a now", "fe80"),
                ("mac 3c:7c:3f:01:02:03", "3c:7c"), ("unique_id: 0x5f2a99", "5f2a99"), ("serial number: 77AB12", "77AB12"),
                ("card GPU-1a2b3c4d5e6f7788", "1a2b3c4d"), ("Authorization: Bearer abcdef123", "abcdef123"), (f"token {HF}", HF),
                ("mail me@example.org", "example"), ("http://my-box:9/v1", "my-box"),
                ("ids " + ",".join(str(i) for i in range(4000, 4020)), "4005")):
            self.assertNotIn(bad, self.r(line), line)

    def test_what_must_stay(self):
        for line in ("engine 0.1.49.1", "listening on 127.0.0.1:8095", "pci 0000:03:00.0", "12:30:01 layer 7 of 48",
                     "expert cache 10240 slots, 0x7f3a00", "prompt 4096 tokens = 1 x 4096"):
            self.assertEqual(self.r(line), line)

    def test_server_lines_never_quote(self):
        self.assertNotIn("Zebra", dr.console_line("[strata] the reply repeated one token ('Zebra') 40 times"))
        self.assertNotIn("Zebra", dr.console_line("[strata] 400 invalid request: tool 'Zebra' is not declared"))
        self.assertNotIn("Zebra", dr.console_line("[strata] 400 malformed request (KeyError: 'Zebra'):"))
        self.assertIsNone(dr.console_line("[strata] raw: 'Zebra'"))
        self.assertIsNone(dr.console_line("Zebra"))

    def test_old_log(self):
        lines, left = dr.old_log_lines("strata serve: READY\nDear diary, Zebra\nstrata: WARNING: low\n[strata] raw: 'Zebra'\n")
        self.assertEqual((lines, left), (["strata serve: READY", "strata: WARNING: low"], 2))


class File(unittest.TestCase):
    def test_size_is_bounded_and_both_ends_stay(self):
        with tempfile.TemporaryDirectory() as d:
            f = dr.ReportFile([Path(d) / "r.txt"], max_bytes=20000, head=4000, tail=8000)
            for i in range(5000):
                f.write(f"line {i}\n")
                self.assertLessEqual(f.path.stat().st_size, 20000 + 100)
            f.close()
            text = f.path.read_text()
            self.assertIn("line 0\n", text)
            self.assertIn("line 4999\n", text)
            kept = len(re.findall(r"^line ", text, re.M))
            self.assertEqual(re.findall(r"\.\.\. (\d+) lines left out", text), [str(5000 - kept)])
            self.assertEqual(os.listdir(d), ["r.txt"])
            if os.name != "nt":
                self.assertEqual(f.path.stat().st_mode & 0o777, 0o600)

    def test_a_full_disk_does_not_stop_anything(self):
        with tempfile.TemporaryDirectory() as d:
            r = dr.Report(1, [Path(d) / "r.txt"])
            r.file.f.close()                       # every further write fails
            r.event("x", "y")
            self.assertTrue(r.sync())
            r.close("end")
            self.assertIsNotNone(r.error)

    def test_level(self):
        self.assertEqual(dr.level_of(None, {}, {}), 0)
        self.assertEqual(dr.level_of("0", {"STRATA_DEBUG": "2"}, {}), 0)
        self.assertEqual(dr.level_of(None, {"STRATA_DEBUG": "1"}, {}), 1)
        self.assertEqual(dr.level_of(None, {}, {"debug": True}), 1)
        self.assertEqual(dr.level_of(None, {}, {"args": ["--debug=2"]}), 2)

    def test_the_remembered_batch_fit_does_not_move_with_the_flag(self):
        from serve.server import batch_fit_key
        import inspect
        n = len(inspect.signature(batch_fit_key).parameters)
        self.assertGreaterEqual(n, 2)
        src = inspect.getsource(batch_fit_key)
        self.assertIn('not k.startswith("STRATA_DEBUG")', src)


@unittest.skipIf(os.name == "nt", "the fake engine is a script with a #! line")
class CardsAndFiles(unittest.TestCase):
    """Both sections said "none found" on a PC with two cards when the server ran from a copy of serve/ alone (no rdna3 package beside it)."""

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        gone = unittest.mock.patch.dict(sys.modules, {"rdna3": None, "rdna3.doctor": None})     # as in such a copy
        gone.start()
        self.addCleanup(gone.stop)

    def test_two_cards(self):
        for bdf, vendor, cls in (("0000:03:00.0", "0x1002", "0x030000"), ("0000:07:00.0", "0x1002", "0x030000"),
                                 ("0000:03:00.1", "0x1002", "0x040300"), ("0000:09:00.0", "0x144d", "0x010802")):
            d = self.tmp / "pci" / bdf
            d.mkdir(parents=True)
            for n, v in (("vendor", vendor), ("class", cls), ("current_link_speed", "16.0 GT/s PCIe"), ("mem_info_vram_total", str(24 << 30)),
                         ("mem_info_vram_used", "0")):
                (d / n).write_text(v + "\n")
        with unittest.mock.patch.object(dr, "PCI", self.tmp / "pci"):
            cards = [x for x in dr.gpu_facts() if x.startswith("card ")]
        self.assertEqual(len(cards), 2, cards)
        self.assertIn("pci 0000:03:00.0", cards[0])
        self.assertIn("VRAM 24576 MiB, 24576 MiB free", cards[1])

    def test_the_files_of_a_start(self):
        pack = self.tmp / "pack"
        pack.mkdir()
        (pack / "pack.json").write_text("{}")
        for n in ("model.gguf", "dense-00001-of-00002.gguf", "dense-00002-of-00002.gguf", "dense-00001-of-00003.gguf"):
            (self.tmp / n).write_bytes(b"GGUF")
        out = dr.model_facts(["--serve", "--pack", str(pack), "--native", str(self.tmp / "model.gguf"), "--native-dense-gguf",
                              "dense-00001-of-00002.gguf", "--mtp", "gone.gguf", "--max-context", "4096"], str(self.tmp))
        names = [x.split(":")[0] for x in out if not x.startswith("  ")]
        self.assertEqual(names, ["model.gguf", "dense-00001-of-00002.gguf", "dense-00002-of-00002.gguf", "pack.json", "gone.gguf"])
        self.assertIn("gone.gguf: No such file or directory", out)


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "home" / HOMEDIR
        self.dir.mkdir(parents=True)
        exe = self.dir / "strata"
        exe.write_text(fake_engine(), encoding="utf-8")
        exe.chmod(0o755)
        tok = self.dir / "tok"
        tok.mkdir()
        vocab = byte_vocab()
        (tok / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
        (tok / "merges.txt").write_text("~ ~", encoding="utf-8")
        (tok / "token_type.json").write_text(json.dumps([1] * 256 + [3] * 5 + [1]), encoding="utf-8")
        self.proc = None

    def tearDown(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        if self.proc is not None:
            self.proc.stdout.close()
        self.tmp.cleanup()

    def start(self, *flags, log=True, env=None, **cfg):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        conf = {"exe": str(self.dir / "strata"), "args": ["--batch", "2"], "cwd": str(self.dir), "tokenizer": str(self.dir / "tok"),
                "api_key": KEY, "env": {"STRATA_MY_SWITCH": "3", "HF_TOKEN": HF}, **cfg}
        if log:
            conf["log"] = str(self.dir / "engine.log")
        path = self.dir / "config.json"
        path.write_text(json.dumps(conf), encoding="utf-8")
        e = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
        e.update(HOME=str(self.dir), PYTHONPATH=str(ROOT), **(env or {}))
        self.out = self.dir / "window.txt"
        self.proc = subprocess.Popen([sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "strata", "--config", str(path),
                                      "--port", str(self.port), *flags], cwd=self.dir, env=e, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        os.set_blocking(self.proc.stdout.fileno(), True)
        import threading
        self.window: list[str] = []
        threading.Thread(target=lambda: self.window.extend(iter(self.proc.stdout.readline, "")), daemon=True).start()
        end = time.time() + 60
        while time.time() < end and self.proc.poll() is None:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2).close()
                return
            except (OSError, urllib.error.URLError):
                time.sleep(0.05)
        self.fail("the server did not start:\n" + "".join(self.window))

    def ask(self, text, timeout=60):
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": 64, "reasoning_effort": "none"}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"]
        except (urllib.error.HTTPError, OSError) as e:
            return e

    def end(self, sig=signal.SIGTERM):
        self.proc.send_signal(sig)
        self.proc.wait(timeout=60)

    def report(self) -> str:
        files = sorted(self.dir.glob("strata-debug-*.txt"))
        self.assertEqual(len(files), 1, "".join(self.window))
        return files[0].read_text(encoding="utf-8")

    def wait_for(self, words, seconds=30) -> str:
        end = time.time() + seconds
        while time.time() < end:
            if words in (text := self.report()):
                return text
            time.sleep(0.1)
        self.fail(f"{words!r} is not in the report:\n{self.report()[-3000:]}")

    def assert_private(self, text):
        for bad in (PROMPT, "Zebrafinch", REPLY, KEY, HF, HOMEDIR, str(self.dir)):
            self.assertNotIn(bad, text)
        self.assertNotIn(",".join(str(b) for b in PROMPT.encode()[:6]), text)
        for name in (socket.gethostname(), os.environ.get("USER", "")):
            if len(name) >= 2 and name.lower() not in dr._COMMON:
                self.assertNotRegex(text, r"(?i)(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])")

    def test_a_good_run(self):
        self.start("--debug")
        self.assertEqual(self.ask(PROMPT), "ok, done.")
        self.ask("DOWARN " + PROMPT)
        self.end()
        text = self.report()
        self.assert_private(text)
        for want in ("Strata debug report", "server code: commit", "== run config ==", "== this computer ==", "== graphics cards ==",
                     "== engine start ==", "STRATA_MY_SWITCH=3  (config)", "gfx1100 tuned switches", "opened ~/models/m.gguf", "READY after",
                     "env STRATA_DEBUG=1 PARENT=1 TRACE=None", "falls back to the slower path", "from here on only counted", "60 x ",
                     "== end of the run ==", "finish"):
            self.assertIn(want, text)
        self.assertEqual(text.count("is low"), dr.FAMILY_MAX + text.split("== end of the run ==")[1].count("is low"))
        said = "".join(self.window)
        self.assertGreaterEqual(said.count("strata-debug-"), 2)          # the path at the start and at the end

    def test_an_engine_crash(self):
        self.start("--debug")
        self.ask("DOCRASH " + PROMPT)
        text = self.wait_for("the kernel log:")
        self.assertIn("FAILURE: ", text)
        self.assertIn("hipMemcpy failed: out of memory (layer 7)", text)
        self.assertIn("SIGABRT", text)
        self.end()
        self.assert_private(self.report())

    def test_an_engine_kill(self):
        self.start("--debug", log=False)                                  # no log in the config: the messages still arrive
        self.ask("DOKILL " + PROMPT)
        text = self.wait_for("the kernel log:")
        self.assertIn("FAILURE: ", text)
        self.assertRegex(text, r"SIGKILL|signal 9|-9")
        self.assertIn("gfx1100 tuned switches", text)
        self.end()
        self.assert_private(self.report())

    def test_a_killed_server_leaves_the_file(self):
        self.start("--debug")
        import threading
        threading.Thread(target=self.ask, args=("DOHANG " + PROMPT,), daemon=True).start()
        self.wait_for("admitted")
        self.wait_for("gfx1100 tuned switches")                           # the engine's log is copied four times a second
        self.proc.send_signal(signal.SIGKILL)
        self.proc.wait(timeout=10)
        text = self.report()
        self.assertIn("gfx1100 tuned switches", text)
        self.assert_private(text)

    def test_the_doctor_on_an_old_log_and_on_a_report(self):
        self.start("--debug")
        self.ask("DOWARN " + PROMPT)
        self.end()
        with open(self.dir / "engine.log", "a", encoding="utf-8") as f:
            f.write(f"[strata] raw: '{PROMPT}'\n{PROMPT}\nkey {KEY}\nstrata: opened {self.dir}/x with {KEY}\n")
        old = next(self.dir.glob("strata-debug-*.txt"))
        for name, log in (("a.txt", self.dir / "engine.log"), ("b.txt", old)):
            p = subprocess.run([sys.executable, str(ROOT / "rdna3" / "doctor.py"), "--report", str(self.dir / name), "--config",
                                str(self.dir / "config.json"), "--log", str(log)], capture_output=True, text=True,
                               env={**os.environ, "HOME": str(self.dir)}, cwd=self.dir)
            self.assertEqual(p.returncode, 0, p.stderr)
            text = (self.dir / name).read_text(encoding="utf-8")
            self.assert_private(text)
            for want in ("== this computer ==", "== self-check ==", "gfx1100 tuned switches", "STRATA_MY_SWITCH=3", "falls back to"):
                self.assertIn(want, text)

    def test_a_clean_stop_is_no_failure(self):
        self.start("--debug")
        self.end()
        self.assertNotIn("FAILURE", self.report())

    def test_level_2_turns_the_timers_on(self):
        self.start("--debug=2")
        self.end()
        text = self.report()
        self.assertIn("env STRATA_DEBUG=2 PARENT=1 TRACE=1", text)
        self.assertIn("do not read speeds from this file", text)

    def test_off_changes_nothing(self):
        self.start()
        plain = self.ask(PROMPT)
        self.end()
        self.assertEqual(list(self.dir.rglob("strata-debug-*")), [])
        self.assertIn("env STRATA_DEBUG=None PARENT=None TRACE=None", (self.dir / "engine.log").read_text())
        self.assertNotIn("debug", "".join(self.window))
        self.start("--debug")
        self.assertEqual(self.ask(PROMPT), plain)
        self.end()

    def test_a_report_that_cannot_be_written(self):
        if os.geteuid() == 0:
            self.skipTest("root can write everywhere")
        for d in ("ro", "tmp"):
            (self.dir / d).mkdir()
        os.chmod(self.dir / "tmp", 0o500)
        os.chmod(self.dir, 0o700)
        code = ("import os,sys,tempfile; from serve import debugreport as d; os.chdir(sys.argv[1]); tempfile.tempdir=sys.argv[1]; "
                "assert d.start(1, {'log': sys.argv[1]+'/x.log'}, []) is None; d.stop('x'); print('went on')")
        p = subprocess.run([sys.executable, "-c", code, str(self.dir / "tmp")], capture_output=True, text=True, cwd=ROOT,
                           env={**os.environ, "PYTHONPATH": str(ROOT)})
        os.chmod(self.dir / "tmp", 0o700)
        self.assertIn("went on", p.stdout, p.stderr)
        self.assertIn("could not be opened", p.stdout)


if __name__ == "__main__":
    unittest.main()
