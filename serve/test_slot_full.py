"""[claude 12-22] --batch slots smaller than the context: a request whose max_tokens (often: the rest of the context) does not fit
its slot is admitted when its prompt leaves room, and goes on on the solo path when the slot is full - the same tokens as alone."""
from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.test_parallel import ParallelService as FakeEngineCase  # noqa: E402

REPLY = list(b"ok, " + b"la " * 15 + b"done.") + [257]


class SlotFull(FakeEngineCase):
    def run_all(self, texts, max_new=4000, gap=0.1):
        got = [None] * len(texts)

        def one(i):
            got[i] = [t for t in self.engine.generate(list(texts[i].encode()), max_new, {}, threading.Event()) if t is not None]
        ts = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(len(texts))]
        for t in ts:
            t.start()
            time.sleep(gap)
        for t in ts:
            t.join(30)
        self.assertFalse(any(t.is_alive() for t in ts), "a request hangs")
        self.assertFalse(any(self.engine.slot_busy) or getattr(self.engine, "slot_full", None) or self.engine.slot_claims)
        return got

    def heads(self):
        return [ln.split()[0] for ln in self.log.read_text().splitlines()]

    @mock.patch.dict(os.environ, {"STRATA_SLOT_ROOM": "15"})
    def test_full_slots_continue_alone(self):
        for n in (2, 4):
            with self.subTest(n=n):
                self.start(4, slot_cache=True)
                self.engine.slot_ctx = 60
                self.assertEqual(self.run_all([f"LONGREPLY number {i}" for i in range(n)]), [REPLY] * n)
                self.assertIn("BGEN", self.heads())
                self.assertGreaterEqual(self.heads().count("GEN"), 2)      # the first alone, and a full slot's rest
                self.doCleanups()
                self.setUp()

    @mock.patch.dict(os.environ, {"STRATA_SLOT_ROOM": "15"})
    def test_more_requests_than_slots(self):
        self.start(2, slot_cache=True)
        self.engine.slot_ctx = 60
        self.assertEqual(self.run_all([f"LONGREPLY number {i}" for i in range(6)], gap=0.03), [REPLY] * 6)

    def test_a_reply_too_long_for_a_slot_takes_turns(self):
        """[claude 12-28] It decoded alone to its end while everybody waited (188K tokens, 430 s): now in turns, with the same tokens."""
        def run(turn):
            with mock.patch.dict(os.environ, {"STRATA_SLOT_ROOM": "15", "STRATA_SOLO_TURN_S": turn}):
                self.start(2, slot_cache=True)
                self.engine.slot_ctx = 24                   # the long one's prompt alone fills a slot
                ended, got = {}, {}

                def one(name, text):
                    got[name] = [t for t in self.engine.generate(list(text.encode()), 4000, {}, threading.Event()) if t is not None]
                    ended[name] = time.monotonic()
                ts = [threading.Thread(target=one, args=a, daemon=True) for a in
                      (("long", "LONGREPLY that is much longer than a slot"), ("a", "hi a"), ("b", "hi b"), ("c", "hi c"))]
                for i, t in enumerate(ts):
                    t.start()
                    time.sleep(0.15 if i == 0 else 0.01)
                for t in ts:
                    t.join(30)
                self.assertFalse(any(t.is_alive() for t in ts), "a request hangs")
                self.assertFalse(any(self.engine.slot_busy) or self.engine.slot_full or self.engine.slot_claims or getattr(self.engine, "solo_wanted", 0))
                self.assertEqual(got["long"], REPLY)
                n = sum(ln.startswith("GEN ") and int(ln.split()[2]) >= 39 for ln in self.log.read_text().splitlines())   # its parts
                self.doCleanups()
                self.setUp()
                return got, all(ended[x] < ended["long"] for x in "abc"), n
        before, first, parts = run("0")
        self.assertFalse(first)                             # off: they wait for its end
        self.assertEqual(parts, 1)
        after, first, parts = run("0.1")
        self.assertTrue(first)
        self.assertGreaterEqual(parts, 2)
        self.assertEqual(before, after)

    def test_a_slot_that_holds_the_reply_is_not_left(self):
        self.start(2, slot_cache=True)
        self.engine.slot_ctx = 200
        self.assertEqual(self.run_all(["LONGREPLY a", "LONGREPLY b"]), [REPLY] * 2)

    def test_without_the_slot_cache_the_limit_is_reserved(self):
        self.start(2)
        self.engine.slot_ctx = 60
        self.assertEqual(self.run_all(["LONGREPLY a", "LONGREPLY b"]), [REPLY] * 2)
        self.assertNotIn("BGEN", self.heads())

    def test_a_prompt_longer_than_a_slot_never_gives_way_into_one(self):
        """Its read was parked in the slot, then the slot refused the rest: the request failed (live Q8 -multi, 64K slots)."""
        self.start(2, slot_cache=True)
        self.engine.slot_ctx = 200
        got = self.run_all(["LONGREPLY " + "x" * 900, "LONGREPLY b"], max_new=100, gap=0.05)
        self.assertEqual(got, [REPLY] * 2)
        self.assertEqual(self.heads()[0], "GEN")
        rows = [ln.split() for ln in self.log.read_text().splitlines()]
        self.assertFalse([r for r in rows if r[0] == "BGEN" and int(r[2]) > 200], "a slot was given a prompt it cannot hold")

    def test_penalties_and_bias_run_alone(self):
        """The engine's batch windows apply neither: such a request never gets a slot; the others still do."""
        self.start(4, slot_cache=True)
        got = {}

        def one(name, sampling):
            got[name] = [t for t in self.engine.generate(list(f"LONGREPLY {name}".encode()), 100, sampling, threading.Event())
                         if t is not None]
        reqs = [("a", {}), ("penalised one", {"temperature": 0.7, "presence_penalty": 1.5}), ("b", {}), ("c", {})]
        ts = [threading.Thread(target=one, args=r, daemon=True) for r in reqs]
        for t in ts:
            t.start()
            time.sleep(0.1)
        for t in ts:
            t.join(30)
        self.assertEqual([got.get(n) for n, _ in reqs], [REPLY] * 4)
        rows = [ln.split() for ln in self.log.read_text().splitlines()]
        n = len(b"LONGREPLY penalised one")
        self.assertEqual({r[0] for r in rows if int(r[2]) >= n and r[1] == "None"}, {"GEN"})
        self.assertTrue(any(r[0] == "GEN" and int(r[2]) == n and int(r[3]) == 0 for r in rows), rows)
        self.assertFalse([r for r in rows if r[0] == "BGEN" and int(r[2]) == n], rows)

    def test_off_unless_asked(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("STRATA_SLOT_ROOM", None)
            self.start(2, slot_cache=True)
            self.engine.slot_ctx = 40960
            self.assertEqual(self.engine._slot_room(1000, 512, None), 512)
            self.assertEqual(self.engine._slot_room(1000, 200000, None), 0)

    @mock.patch.dict(os.environ, {"STRATA_SLOT_ROOM": "10240"})
    def test_room(self):
        self.start(2, slot_cache=True)
        e = self.engine
        e.slot_ctx = 40960
        self.assertEqual(e._slot_room(1000, 512, None), 512)
        self.assertEqual(e._slot_room(1000, 200000, None), 40960 - 8 - 1000)
        self.assertEqual(e._slot_room(35000, 200000, None), 0)
        self.assertEqual(e._slot_room(35000, 512, None), 512)
        self.assertEqual(e._slot_room(1000, 200000, "x.bin"), 0)
        e.slot_ctx = 0
        self.assertEqual(e._slot_room(1000, 200000, None), 200000)

    def test_seats(self):
        """[claude 12-22] a shared K/V pool: a few long seats, the rest short; a request takes the shortest that holds it, and one without
        a limit goes into the windows too - and on alone, the same tokens, when its short seat is full."""
        self.start(4, slot_cache=True)
        e = self.engine
        e.slot_ctx, e.slot_seats = 40960, [40960, 40960, 12288, 12288]
        self.assertEqual(e._seat_need(100, 500, None), 608)
        self.assertEqual(e._seat_need(100, 200000, None), 100 + 8192 + 8)
        self.assertIn(e.pick_slot([1] * 100, 608), (2, 3))
        self.assertIn(e.pick_slot([1] * 100, 20000), (0, 1))
        self.assertIsNone(e.pick_slot([1] * 100, 50000))
        self.assertEqual(e._room_in(2, 100, 200000, None), 12288 - 108)
        self.assertEqual(e._room_in(0, 100, 500, None), 500)
        self.assertGreater(e._slot_room(100, 200000, None), 0)
        e.slot_ctx, e.slot_seats = 200, [200, 200, 60, 60]
        with mock.patch.object(type(e), "_seat_need", lambda self, p, l, m: p + min(l, 20) + 8), mock.patch.dict(os.environ, {"STRATA_SLOT_ROOM": "15"}):
            self.assertEqual(self.run_all([f"LONGREPLY number {i}" for i in range(6)]), [REPLY] * 6)


if __name__ == "__main__":
    unittest.main()
