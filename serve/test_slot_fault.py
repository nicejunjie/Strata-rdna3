"""[claude 12-24] a slot the engine ended for a reason of its own (`BDONE <slot> <n> fault <ms>`): its request is sent once more and answered in
full, the other streams never notice; a second fault is a retryable 503, and no slot stays busy."""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import EngineFault  # noqa: E402
from serve.test_parallel import FakeEngineCase  # noqa: E402

REPLY = list(b"ok, " + b"la " * 15 + b"done.") + [257]


class SlotFault(FakeEngineCase):
    def run_all(self, texts, gap=0.1, cancel_at=None):
        got = [None] * len(texts)

        def one(i):
            out, cancel = [], threading.Event()
            try:
                for t in self.engine.generate(list(texts[i].encode()), 200, {}, cancel):
                    if t is not None:
                        out.append(t)
                        if cancel_at and i == cancel_at[0] and len(out) == cancel_at[1]:
                            cancel.set()
                got[i] = out
            except EngineFault as e:
                got[i] = (out, e)
        ts = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(len(texts))]
        for t in ts:
            t.start()
            time.sleep(gap)
        for t in ts:
            t.join(30)
        self.assertFalse(any(t.is_alive() for t in ts), "a request hangs")
        for _ in range(100):
            if not any(self.engine.slot_busy):
                break
            time.sleep(0.05)
        self.assertFalse(any(self.engine.slot_busy) or self.engine.slot_claims)
        return got

    def rows(self):
        return [ln.split() for ln in self.log.read_text().splitlines()]

    def test_sent_once_more_and_complete(self):
        self.start(4, slot_cache=True)
        got = self.run_all(["LONGREPLY a", "LONGREPLY SLFAULT b", "LONGREPLY c", "LONGREPLY d"])
        self.assertEqual(got, [REPLY] * 4)
        n = len(b"LONGREPLY SLFAULT b")
        self.assertIn(n + 2, [int(r[2]) for r in self.rows()], "sent again with the tokens it had")

    def test_a_second_fault_is_an_error_of_that_request_only(self):
        self.start(4, slot_cache=True)
        got = self.run_all(["LONGREPLY a", "LONGREPLY SLFAULTS b", "LONGREPLY c"], gap=0.05)
        self.assertEqual([got[0], got[2]], [REPLY] * 2)
        self.assertIsInstance(got[1], tuple, got[1])
        self.assertEqual(got[1][0], REPLY[:len(got[1][0])])
        self.assertEqual(self.run_all(["LONGREPLY after"]), [REPLY])

    def test_a_cancelled_one_is_not_sent_again(self):
        self.start(2, slot_cache=True)
        long_one = "LONGREPLY SLFAULT " + "b" * 200
        got = self.run_all(["LONGREPLY a", long_one], cancel_at=(1, 2))
        self.assertEqual(got[0], REPLY)
        n = len(long_one)
        self.assertEqual(len([r for r in self.rows() if int(r[2]) >= n]), 1, self.rows())


if __name__ == "__main__":
    unittest.main()
