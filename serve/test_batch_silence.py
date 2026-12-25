"""[claude 12-25] --batch: an engine that stays alive but says nothing is ended (the single path has done so since #481 / #1317).

- the engine is one process: any line of it, of whichever stream, is a sign of life;
- a stream that is quiet only because another stream's long prompt is read does not end anything;
- every request of the ended engine gets the same EngineSilent, and it is started again once.

    python -m unittest serve.test_batch_silence -v
"""
import os
import signal
import threading
import time
import unittest
from unittest import mock

import serve.server as server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineSilent, Service
from serve.test_client_stall import Engines
from serve.test_restart_lease import Client

RUNS_ON = ("* 60 + [257]", "* 4000 + [257]")
#: a prompt that begins with L is read in silence: no line at all for 2 s, of no stream
SILENT_READ = ("        for q in range(CH, len(ids) - 1, CH):", "        time.sleep(2 if int(ids[0]) == 76 else 0)\n"
               "        for q in range(CH, len(ids) - 1, CH):")


@unittest.skipUnless(hasattr(signal, "SIGSTOP"), "needs SIGSTOP")
class BatchSilence(Engines):
    def limits(self, silence, stall=0.0):
        self.engine.silence_s = silence
        p = mock.patch.object(server, "ENGINE_STALL_S", stall)
        p.start()
        self.addCleanup(p.stop)

    def streams(self, names="ABC"):
        """One request on the control lines' solo path or in a slot each, all with tokens."""
        reqs = [Client(self.engine, names[0] + ".....", max_new=4000)]
        self.wait_for(lambda: reqs[0].out)
        reqs += [Client(self.engine, n + ".....", max_new=4000) for n in names[1:]]
        self.wait_for(lambda: all(len(r.out) > 3 for r in reqs))
        return reqs

    def freeze(self):
        os.kill(self.engine.proc.pid, signal.SIGSTOP)

    def all_silent(self, reqs, within):
        t0 = time.monotonic()
        for r in reqs:
            r.join(max(0.1, within - (time.monotonic() - t0)))
            self.assertFalse(r.is_alive(), "it still waits for an engine that says nothing")
            self.assertIsInstance(r.error, EngineSilent)
        self.assertEqual(len({str(r.error) for r in reqs}), 1, "one engine, one error")
        self.assertFalse(self.engine.alive())
        self.idle()

    def test_streams_in_slots(self):
        self.start(3, RUNS_ON)
        self.limits(1.0)
        reqs = self.streams()
        self.wait_for(lambda: not self.engine.ctl.locked())
        self.freeze()
        self.all_silent(reqs, 6)

    def test_a_request_alone(self):
        self.start(3, RUNS_ON)
        self.limits(1.0)
        reqs = self.streams("A")
        self.freeze()
        self.all_silent(reqs, 6)

    def test_during_a_prompt_read(self):
        self.start(3, RUNS_ON, SILENT_READ)
        self.limits(0.8)
        reqs = self.streams("AB")
        with mock.patch.object(server, "PP_FLOOR_TOK_S", 1e9):      # the read may take no longer than silence_s
            reqs.append(Client(self.engine, "L" + "." * 999, max_new=4000))
            self.all_silent(reqs, 6)

    def test_another_streams_long_read_is_no_silence(self):
        self.start(3, SILENT_READ)
        self.limits(0.5)
        reqs = self.streams("AB")
        reqs.append(Client(self.engine, "L" + "." * 999))           # 1000 tokens at 50 tok/s: 20 s more
        for r in reqs:
            r.join(20)
            self.assertEqual((r.text, r.error), (chr(r.ids[0]) * 60, None))
        self.idle()

    def test_an_engine_that_was_idle_is_not_silent(self):
        self.start(3, SILENT_READ)
        self.limits(1.0)
        a = Client(self.engine, "A.....")
        a.join(10)
        time.sleep(2.0)
        b = Client(self.engine, "B.....")
        b.join(10)
        self.assertEqual((b.text, b.error), ("B" * 60, None))

    def test_a_frozen_engine_is_ended_long_before_silence_s(self):
        self.start(3, RUNS_ON)
        self.limits(300.0, stall=1.0)
        reqs = self.streams()
        with mock.patch.object(self.engine, "_activity", lambda: (1.0, 1)):
            self.freeze()
            self.all_silent(reqs, 8)

    def test_a_working_engine_is_not_frozen(self):
        self.start(3, RUNS_ON)
        self.limits(300.0, stall=0.5)
        self.engine.gpu_busy = lambda: True
        reqs = self.streams()
        with mock.patch.object(self.engine, "_activity", lambda: (1.0, 1)):
            self.freeze()
            time.sleep(2.5)
            self.assertTrue(self.engine.alive() and all(r.is_alive() for r in reqs))
            os.kill(self.engine.proc.pid, signal.SIGCONT)
            n = [len(r.out) for r in reqs]
            self.wait_for(lambda: all(len(r.out) > k for r, k in zip(reqs, n)))
        for r in reqs:
            r.cancel.set()

    def test_one_restart_for_all(self):
        self.start(3, RUNS_ON)
        self.limits(1.0)
        svc = Service(self.engine, ByteTokenizer(), ChatTemplate(server.Path(__file__).parent / "chat_template.jinja"))
        reqs, gen = self.streams(), self.engine.gen
        self.freeze()
        self.all_silent(reqs, 6)
        loads = [threading.Thread(target=svc.load) for _ in range(3)]
        for t in loads:
            t.start()
        for t in loads:
            t.join(15)
        self.assertEqual((self.engine.gen, self.engine.alive()), (gen + 1, True))
        after = self.streams("DE")
        time.sleep(1.5)                                             # the new engine is not held to the old one's silence
        self.assertTrue(all(r.is_alive() for r in after))
        for r in after:
            r.cancel.set()


if __name__ == "__main__":
    unittest.main()
