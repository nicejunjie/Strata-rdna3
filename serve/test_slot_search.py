"""[claude 12-25] The work done while other requests wait: finding the slot that holds a prompt's start, writing the prompt's line.

    python -m unittest serve.test_slot_search -v
"""
import random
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
