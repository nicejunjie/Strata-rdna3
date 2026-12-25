"""[claude 12-24] A shared K/V pool's seats: a request that fills a short one goes on in a longer one (BMOVE, then BGEN with what it
has so far), with the same tokens, and other requests are admitted meanwhile.  Before, it waited for every other stream to end while
nobody was admitted, and then ran alone to its end.

    python -m unittest serve.test_longer_seat -v
"""
import re
import threading
import time
import unittest

from serve import admission
from serve.test_client_stall import Engines
from serve.test_restart_lease import Client

SEATS = "1000,1000,100,100"
#: the fake engine with seats: it says them, and keeps what an ended slot holds so that a BMOVE can be checked
PARTS = (('(" slot_cache=1" if "--slotcache" in args else "")', '" slot_cache=1 slot_move=1 batch_context=1000 batch_seats=%s"' % SEATS),
         ("* 60 + [257]", "* 300 + [257]"),
         ('    if line.startswith("BYIELD "):\n', '    if line.startswith("BMOVE "):\n        log.write(line + "\\n"); log.flush()\n        continue\n    if line.startswith("BYIELD "):\n'))


class LongerSeat(Engines):
    def start_seats(self, seats=SEATS):
        self.start(4, (PARTS[0][0], PARTS[0][1].replace(SEATS, seats)), *PARTS[1:])
        e = self.engine
        # as a request whose seat is chosen for a fair reply (no limit from the client), scaled down
        real = e._seat_need
        e._seat_need = lambda plen, left, emb: min(real(plen, left, emb), max(plen + 60, 100)) if plen < 90 else real(plen, left, emb)
        return e

    def full(self):
        return re.findall(r"^BMOVE (\d) (\d)$", self.log.read_text(), re.M)

    def test_it_moves_and_short_requests_go_in_meanwhile(self):
        e = self.start_seats()
        a, b = Client(e, "A....."), Client(e, "B.....")
        self.wait_for(self.full, 15)
        t0 = time.monotonic()
        late = Client(e, "C.....", max_new=5)
        late.join(5)
        self.assertEqual(len(late.out), 5)
        self.assertLess(time.monotonic() - t0, 1.5)
        self.assertTrue(a.is_alive() or b.is_alive())
        for r in (a, b):
            r.join(30)
            self.assertEqual((r.text, r.error), (chr(r.ids[0]) * 300, None))
        for old, new in self.full():
            self.assertIn((int(old) >= 2, int(new) < 2), ((True, True),))
        self.idle()
        self.assertFalse(e.slot_full)

    def test_it_waits_for_a_long_seat_and_short_requests_still_go_in(self):
        e = self.start_seats("1000,100,100,100")
        long_one = Client(e, "L" + "." * 200, max_new=700)                       # the only long seat
        self.wait_for(lambda: long_one.out)
        a = Client(e, "A.....", max_new=900)
        self.wait_for(lambda: e.slot_full or a.error, 15)
        time.sleep(0.2)
        for _ in range(3):
            t0 = time.monotonic()
            c = Client(e, "C.....", max_new=5)
            c.join(5)
            self.assertEqual((len(c.out), c.error), (5, None))
            self.assertLess(time.monotonic() - t0, 1.5)
        self.assertTrue(long_one.is_alive())
        self.assertTrue(e.slot_full)
        for r in (a, long_one):
            r.join(40)
            self.assertEqual((r.text, r.error), (chr(r.ids[0]) * 300, None))
        self.idle()
        self.assertFalse(e.slot_full)

    def test_leaving_while_it_waits_gives_its_seat_back(self):
        e = self.start_seats("1000,100,100,100")
        long_one = Client(e, "L" + "." * 200, max_new=700)
        self.wait_for(lambda: long_one.out)
        a = Client(e, "A.....", max_new=900)
        self.wait_for(lambda: e.slot_full, 15)
        a.cancel.set()
        a.join(5)
        self.assertFalse(a.is_alive())
        self.assertFalse(e.slot_full)
        long_one.join(40)
        self.idle()


class AdmissionOfAMove(unittest.TestCase):
    """serve/admission.py: what the old seat holds is not counted against its own move."""

    def test_the_pool_counts_it_once(self):
        A, S = admission.Ask, admission.Stream
        seats, busy = [262144, 32768], [False, True]
        streams = [S(32768, 32768, slot=1)]
        move = A(plen=32760, seat=40960, now=32762, most=40962, slot=1)
        other = A(plen=32760, seat=40960, now=32762, most=40962)
        self.assertTrue(admission.ready(move, seats, busy, streams, 65536, 65536))
        self.assertFalse(admission.ready(other, seats, busy, streams, 65536, 65536))

    def test_younger_requests_do_not_take_the_long_seat_from_it(self):
        A = admission.Ask
        move = A(plen=32760, seat=40960, now=32762, most=40962, slot=1, since=1.0)
        young = A(plen=40000, seat=50000, now=40002, most=50002, since=2.0)
        short = A(plen=100, seat=1000, now=102, most=1002, since=3.0)
        pick = lambda busy: admission.pick([young, short, move], [262144, 32768, 32768], busy, [], 0, 5.0, 4, 1e9)
        self.assertIs(pick([False, True, False]), move)
        self.assertIs(pick([True, True, False]), short)


if __name__ == "__main__":
    unittest.main()
