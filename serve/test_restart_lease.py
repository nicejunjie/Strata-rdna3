"""[claude 12-24] A slot belongs to one engine process.  A request that was sent to an engine ends with it (EngineDied): it never
reads, stops or frees the same slot number of the engine that a restart put in its place - it used to be sent the tokens of the
request that ran there then.  A request that was not sent yet goes on with the new engine (serve/test_restart_waiters.py).

    python -m unittest serve.test_restart_lease -v
"""
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import serve.server as server
from serve import test_parallel
from serve.server import EngineDied, StrataEngine

REAL_POPEN = subprocess.Popen


def fake_engine(*changes):
    """test_parallel's fake engine whose reply names its request: 60 times the prompt's first letter."""
    src = test_parallel.FAKE_BATCH
    for a, b in (("    return R, max(", "    R = [int(ids[0])] * 60 + [257]\n    return R, max("),
                 # as the engine: a slot that is still decoding is refused
                 ('if slot is not None and (b"BUSYALL"', 'if slot is not None and (slot in active or b"BUSYALL"')) + changes:
        assert a in src, a
        src = src.replace(a, b)
    return src


#: a request Z runs until its engine is killed, however slow this machine is
Z_RUNS_ON = ("* 60 + [257]", "* (4000 if int(ids[0]) == 90 else 60) + [257]")


class Client(threading.Thread):
    """One request; `stall`: the consumer stops taking tokens after that many, until `go` is set (a client that does not read)."""

    def __init__(self, engine, text, max_new=400, stall=None):
        super().__init__(daemon=True)
        self.engine, self.ids, self.max_new, self.stall = engine, list(text.encode()), max_new, stall
        self.stalled, self.go, self.cancel = threading.Event(), threading.Event(), threading.Event()
        self.out, self.error = [], None
        self.start()

    def run(self):
        try:
            for t in self.engine.generate(self.ids, self.max_new, {}, self.cancel):
                if t is not None:
                    self.out.append(t)
                    if len(self.out) == self.stall:
                        self.stalled.set()
                        self.go.wait(30)
        except Exception as e:      # noqa: BLE001 - looked at by the test
            self.error = e

    @property
    def text(self):
        return bytes(t for t in self.out if t < 256).decode()


class RestartLease(unittest.TestCase):
    def start(self, slots, *changes, args=()):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script, self.log = Path(tmp.name) / "fake_strata.py", Path(tmp.name) / "requests.log"
        script.write_text(fake_engine(*changes), encoding="utf-8")
        patch = mock.patch.object(server.subprocess, "Popen",
                                  lambda cmd, **kw: REAL_POPEN([sys.executable, str(script), *cmd[1:]], **kw))
        patch.start()
        self.addCleanup(patch.stop)
        self.engine = StrataEngine("strata", ["--batch", str(slots), "--log", str(self.log), *args])
        self.addCleanup(self.engine.unload)

    def wait_for(self, what, seconds=10):
        end = time.monotonic() + seconds
        while not what():
            self.assertLess(time.monotonic(), end, "timed out")
            time.sleep(0.005)

    def restart(self):
        self.engine.proc.kill()
        self.engine.proc.wait()
        self.engine.restart()

    def new_requests(self, names):
        """Requests of the new engine, all in slots at once."""
        reqs = [Client(self.engine, n + ".....") for n in names]
        self.wait_for(lambda: all(len(r.out) >= 3 for r in reqs))
        return reqs

    def check(self, old, new):
        for r in new:
            r.join(20)
            self.assertFalse(r.is_alive())
            self.assertIsNone(r.error)
            self.assertEqual(r.text, chr(r.ids[0]) * 60)            # whole, and its own
        for r in old:
            r.join(5)
            self.assertFalse(r.is_alive(), "a request of the old engine hangs")
            self.assertIsInstance(r.error, EngineDied)
            self.assertEqual(set(r.text) - {chr(r.ids[0])}, set(), "another request's text")
        e = self.engine
        self.wait_for(lambda: not any(e.slot_busy) and not e.slot_claims and not e.slot_releasing)
        self.assertEqual((e.waiting, e.ctl.locked()), (0, False))

    def test_a_slow_client_is_not_sent_the_new_engines_tokens(self):
        self.start(2, Z_RUNS_ON)
        first = Client(self.engine, "Z.....", max_new=4000)                       # so that the next one goes to a slot
        self.wait_for(lambda: first.out)
        a = Client(self.engine, "A.....", stall=5)
        self.assertTrue(a.stalled.wait(10))
        self.restart()
        new = self.new_requests("BC")                               # both slots are other requests' now
        a.go.set()
        self.check([first, a], new)

    def test_leaving_does_not_stop_the_new_engines_slot(self):
        self.start(2, Z_RUNS_ON)
        first = Client(self.engine, "Z.....", max_new=4000)
        self.wait_for(lambda: first.out)
        gen = self.engine.generate(list(b"A....."), 400, {}, threading.Event())
        got = [t for t in (next(gen) for _ in range(5)) if t is not None]
        self.assertTrue(got)
        self.restart()
        new = self.new_requests("BC")
        busy, claims = list(self.engine.slot_busy), set(self.engine.slot_claims)
        gen.close()                                                 # its client's connection failed now
        self.assertEqual((busy, claims), (list(self.engine.slot_busy), set(self.engine.slot_claims)))
        self.assertFalse(self.engine.slot_releasing)
        self.check([first], new)

    def test_a_cancel_after_the_restart_does_not_stop_the_new_engines_slot(self):
        self.start(2, Z_RUNS_ON)
        first = Client(self.engine, "Z.....", max_new=4000)
        self.wait_for(lambda: first.out)
        a = Client(self.engine, "A.....", stall=5)
        self.assertTrue(a.stalled.wait(10))
        self.restart()
        new = self.new_requests("BC")
        a.cancel.set()
        a.go.set()
        self.check([first, a], new)

    def test_a_read_that_gave_way_does_not_take_its_old_slot_number(self):
        self.start(3, Z_RUNS_ON, ("time.sleep(STEP / 2)", "time.sleep(.05)"))
        z = Client(self.engine, "Z.....", max_new=4000)
        self.wait_for(lambda: z.out)
        a = Client(self.engine, "A" + "." * 1499)
        self.wait_for(lambda: "BGEN" in self.log.read_text() and " 1500 " in self.log.read_text())
        s = Client(self.engine, "S" + "." * 599)                    # A gives way to it and holds its slot
        self.wait_for(lambda: "YIELD" in self.log.read_text())
        self.wait_for(lambda: self.engine.waiting == 1)
        self.engine.starting = True                                 # as the restart by the next request: before A looks again
        self.restart()
        new = self.new_requests("BCD")                              # every slot
        self.check([z, a, s], new)
        self.assertNotIn("REFUSED", self.log.read_text())

    def test_the_only_request_with_a_slow_client(self):
        self.start(2)
        a = Client(self.engine, "A.....", stall=5)                  # on the solo path
        self.assertTrue(a.stalled.wait(10))
        self.restart()
        threading.Timer(0.5, a.go.set).start()
        self.check([a], [Client(self.engine, "B....."), Client(self.engine, "C.....")])


if __name__ == "__main__":
    unittest.main()
