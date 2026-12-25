"""[claude 12-25] The work done while other requests wait: finding the slot that holds a prompt's start, writing the prompt's line.

    python -m unittest serve.test_slot_search -v
"""
import random
import threading
import unittest
from unittest import mock

import serve.server as server
from serve import test_parallel
from serve.server import StrataEngine
from serve.test_client_stall import Engines
from serve.test_restart_lease import Client

T = StrataEngine.TURN_ID


class Search(unittest.TestCase):
    def test_the_same_answers_as_the_plain_search(self):
        rng = random.Random(5)
        for _ in range(3000):
            h = [rng.choice((1, 2, T)) for _ in range(rng.choice((1, 2, 5, 9, 1500)))]
            p = h[:rng.randint(0, len(h))] + [rng.choice((1, 2, T)) for _ in range(rng.randint(1, 5))]
            self.assertEqual(server.last_index(h, T), len(h) - 1 - h[::-1].index(T) if T in h else 0)
            k = rng.randint(1, min(len(h), len(p)))
            self.assertEqual(server.same_start(p, h, k), p[:k] == h[:k])

    def test_a_next_turn_waits_as_what_it_has_left_to_read(self):
        """An agent's next turn: 20,000 tokens long, 86 of them new.  It goes before a new prompt of 5,000 that came first."""
        from serve import admission, schedule
        e = test_parallel.PickSlot().engine(3)
        chat = [T, 3, 5] * 7000 + [T, 9]
        e.slot_held = [chat, [], [T, 4]]
        turn, new = chat + [7] * 86, [T, 8] * 2500
        a, b = admission.Ask(plen=len(turn), ids=turn, since=5.0), admission.Ask(plen=len(new), ids=new, since=0.0)
        for x in (a, b):
            x.left = e._left_to_read(x)
        self.assertEqual((a.left, b.left), (86, 5000))
        self.assertIs(min((a, b), key=lambda x: schedule.policy("strata")(x, 6.0)), a)
        self.assertIs(min((a, b), key=lambda x: schedule.policy("fifo")(x, 6.0)), b)
        with mock.patch.object(e, "_held_prefix", side_effect=AssertionError("compared twice")):
            self.assertEqual(e._left_to_read(a), 86)                   # (nothing changed: nothing is compared again)
        e.slot_busy[0] = True
        self.assertEqual(e._left_to_read(a), len(turn))                # its conversation's slot serves another request
        e.slot_busy[0], e.slot_held[0] = False, [T, 1]
        self.assertEqual(e._left_to_read(a), len(turn))                # ... or holds another conversation by now
        self.assertEqual(e._left_to_read(admission.Ask(plen=9, ids=None)), 9)

    def test_the_engine_says_which_order_the_queue_has(self):
        """--schedule is the engine's option: the server orders by what INFO names, and by arrival when an engine names nothing."""
        from serve import admission
        e = test_parallel.PickSlot().engine(2)
        long, short = admission.Ask(plen=30000, since=0.0), admission.Ask(plen=100, since=1.0)
        e.asks, e.slot_ctx, e.solo_wanted, e.starting, e.ctl_epoch = [long, short], 65536, 0, False, 0
        with mock.patch.dict(server.os.environ), mock.patch.object(server.time, "monotonic", return_value=2.0):
            server.os.environ.pop("STRATA_SCHEDULE", None)
            for info, first in (({}, long), ({"schedule_order": "strata"}, short), ({"schedule_order": "fifo"}, long), ({"schedule_order": "radiance"}, short)):
                e.info = info
                self.assertIs(e._next_ask(), first, info)
            server.os.environ["STRATA_SCHEDULE"] = "fifo"
            self.assertIs(e._next_ask(), long)

    def test_the_engine_hears_how_long_the_oldest_has_waited(self):
        from serve import admission
        e = test_parallel.PickSlot().engine(2)
        e.asks, said = [admission.Ask(plen=9, since=90.0), admission.Ask(plen=9, since=95.0)], []
        with mock.patch.object(e, "alive", return_value=True), mock.patch.object(e, "_send", said.append), \
                mock.patch.object(server.time, "monotonic", return_value=100.0):
            for e.info in ({}, {"queue_len": 1}, {"queue_len": 2}):
                e._tell_queue()
            e.reading_since = 30.0          # the one being read came first
            e._tell_queue()
            e.asks, e.reading_since = [], None
            e._tell_queue()
        self.assertEqual(said, ["BQUEUE 2", "BQUEUE 2 10000", "BQUEUE 2 70000", "BQUEUE 0 0"])

    def test_a_read_gives_way_by_what_it_has_to_read(self):
        from serve import admission
        e = test_parallel.PickSlot().engine(2)
        e._fair, e._next_ask = (lambda: True), (lambda: admission.Ask(plen=12000))
        e.slot_cv = threading.Condition()
        for reading, gives in ((None, True), (30000, True), (10000, False)):
            e.reading_left = reading
            self.assertIs(e._shorter_waiting(30000), gives, reading)

    def test_priority_is_an_integer(self):
        req = {"priority": "1"}
        server.check_request_sampling(req)
        self.assertEqual(req["priority"], 1)
        for bad in ("high", 1.5, True, [1]):
            with self.assertRaises(ValueError, msg=bad):
                server.check_request_sampling({"priority": bad})

    def test_a_pick_copies_no_conversation_that_differs(self):
        """16 slots of 256K tokens each: every copy of one is a millisecond in which nobody else gets a slot."""
        copied = []

        class Held(list):
            def __getitem__(self, i):
                x = list.__getitem__(self, i)
                if isinstance(i, slice):
                    copied.append(len(x))
                return x
        e = test_parallel.PickSlot().engine(16)
        e.slot_held = [Held([T, i, 5] * 80000 + [T] + [i] * 100) for i in range(16)]
        prompt = Held([T, 3, 5] * 80000 + [T] + [9] * 500)
        self.assertEqual(e.pick_slot(prompt), 3)
        self.assertLess(sum(copied), 3 * len(prompt))


class PromptLine(Engines):
    def test_the_line_of_a_request_that_moved_holds_its_whole_text(self):
        self.start(3)
        sent, send = [], self.engine._send
        with mock.patch.object(self.engine, "_send", lambda x: (sent.append(x), send(x))):
            a = Client(self.engine, "A.....")                       # alone, then in a slot: BGEN with what it wrote so far
            self.wait_for(lambda: len(a.out) > 5)
            b = Client(self.engine, "B.....")
            for r in (a, b):
                r.join(20)
                self.assertIsNone(r.error)
        lines = [x.split()[-1].split(",") for x in sent if x.startswith("BGEN") and x.split()[-1].startswith("65,")]
        self.assertEqual([[int(t) for t in x] for x in lines], [a.ids + a.out[:len(x) - 6] for x in lines])
        self.assertGreater(len(lines[0]), 10)


del Engines
if __name__ == "__main__":
    unittest.main()
