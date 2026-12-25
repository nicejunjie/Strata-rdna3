"""#879: a Stop that arrives while the engine reads the prompt (PP lines, no tokens yet) is sent at once, not after the
first token."""
import io
import os
import queue
import sys
import threading
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from serve import server  # noqa: E402


class ControlCancelTest(unittest.TestCase):
    def _engine(self, lines):
        eng = object.__new__(server.StrataEngine)
        eng.lines = queue.Queue()
        for l in lines:
            eng.lines.put(l)
        eng.sent = []
        eng._send = eng.sent.append
        eng._ctl_mode = "solo"
        eng._ctl_result = None
        eng.progress = None
        eng.prefill_tok_s_mean = None
        eng._last_done = None
        eng._parse_done = lambda line: None
        return eng

    def test_stop_during_prompt_read(self):
        cancel = threading.Event()
        eng = self._engine(["PP 256 4096 1 100.0", "PP 512 4096 2 100.0", "PP 768 4096 3 100.0", "DONE 0"])
        gen = eng._control(cancel, lambda t: None)
        self.assertIsNone(next(gen))               # first PP line, nothing cancelled yet
        self.assertEqual(eng.sent, [])
        cancel.set()
        self.assertIsNone(next(gen))               # the next PP line: STOP goes out now
        self.assertEqual(eng.sent, ["STOP"])
        self.assertIsNone(next(gen))
        self.assertEqual(eng.sent, ["STOP"])       # once

    def test_no_stop_without_cancel(self):
        eng = self._engine(["PP 256 4096 1 100.0", "DONE 0"])
        for _ in eng._control(threading.Event(), lambda t: None):
            pass
        self.assertEqual(eng.sent, [])

    def test_a_stop_names_its_request(self):
        eng = server.StrataEngine.__new__(server.StrataEngine)
        eng.proc = types.SimpleNamespace(stdin=io.StringIO())
        eng.wlock = threading.Lock()
        eng._send("GEN 5 temperature=0.6 1,2")
        eng._send("STOP")
        self.assertEqual(eng.proc.stdin.getvalue(), "GEN 5 temperature=0.6 1,2\nSTOP\n")   # an engine without the numbers
        eng.can_name_stop, eng.proc.stdin = True, io.StringIO()
        for l in ("GEN 5 1,2", "STOP", "BGEN 3 5 pin=4 1,2", "BSTOP 2", "STOP", "BGENI 3 5 /tmp/a b 1,2"):
            eng._send(l)
        self.assertEqual(eng.proc.stdin.getvalue().splitlines(),
                         ["GEN 5 req=1 1,2", "STOP 1", "BGEN 3 5 req=2 pin=4 1,2", "BSTOP 2", "STOP 2", "BGENI 3 5 req=3 /tmp/a b 1,2"])


if __name__ == "__main__":
    unittest.main()
