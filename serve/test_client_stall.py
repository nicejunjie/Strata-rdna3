"""[claude 12-24] --batch: a client that does not read holds up nobody else, and the engine and the server stay in step whatever ends a request.

- the control lines (one prompt read at a time) are never held while a client's socket is written;
- a client that takes nothing loses its own request: after CLIENT_STALL_S in a write, or CLIENT_BACKLOG tokens behind its reply;
- a request that leaves while its prompt is read is STOPped, and the lines go to the next one only after its end line;
- a prompt the engine could not put into its slot is sent again, not answered with one token;
- a restart's self-test runs before the requests that waited through the restart;
- a BYIELD the engine dropped (its BGEN still waited for the K/V pool) is sent once more.

    python -m unittest serve.test_client_stall -v
"""
import json
import os
import re
import socket
import threading
import time
import unittest
from unittest import mock

import serve.server as server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, ClientStalled, EngineDied, EngineFault, Service, StrataEngine, serve
from serve import test_restart_lease as lease
from serve.test_restart_lease import Client


class Engines(unittest.TestCase):
    start, wait_for, restart = lease.RestartLease.start, lease.RestartLease.wait_for, lease.RestartLease.restart

    def idle(self):
        e = self.engine
        self.wait_for(lambda: not any(e.slot_busy) and not e.slot_claims and not e.slot_releasing and not e.ctl.locked() and not e.waiting)

    def heads(self):
        return [ln.split()[0] for ln in self.log.read_text().splitlines()]


LONG = ("* 60 + [257]", "* 400 + [257]")


class ClientStall(Engines):
    def test_a_stalled_client_on_the_solo_path_holds_up_nobody(self):
        self.start(4)
        a = Client(self.engine, "A.....", stall=3)
        self.assertTrue(a.stalled.wait(10))
        others = [Client(self.engine, n + ".....") for n in "BCD"]
        self.wait_for(lambda: all(o.out for o in others), 5)        # (it was never)
        for o in others:
            o.join(20)
            self.assertEqual((o.text, o.error), (o.text[0] * 60, None))
        a.go.set()
        a.join(20)
        self.assertEqual((a.text, a.error), ("A" * 60, None))       # it lost nothing by being slow
        self.idle()

    def test_a_stalled_client_in_its_prompt_read_holds_up_nobody(self):
        self.start(4, ("time.sleep(STEP / 2)", "time.sleep(.02)"))
        z = Client(self.engine, "Z.....")
        self.wait_for(lambda: z.out)
        gen = self.engine.generate(list(b"A" + b"." * 599), 400, {}, threading.Event())
        self.assertIsNone(next(gen))                                # its first keep-alive: nobody asks for more
        b = Client(self.engine, "B.....")
        self.wait_for(lambda: b.out, 5)
        got = [t for t in gen if t is not None]
        self.assertEqual(bytes(got[:-1]).decode(), "A" * 60)
        b.join(20)
        self.assertEqual(b.text, "B" * 60)
        z.join(20)
        self.idle()

    def test_the_backlog_is_bounded_in_a_slot(self):
        with mock.patch.object(server, "CLIENT_BACKLOG", 50):
            self.start(3, LONG)
            z = Client(self.engine, "Z.....", max_new=30)
            self.wait_for(lambda: z.out)
            a = Client(self.engine, "A.....", max_new=2000, stall=3)
            self.assertTrue(a.stalled.wait(10))
            b = Client(self.engine, "B.....", max_new=2000)         # it stays, whole
            slot = next(i for i, v in enumerate(self.engine.slot_live) if v and v["generated"] == 3)
            time.sleep(3)
            self.assertLess(self.engine.slot_q[slot].qsize(), 60)
            a.go.set()
            a.join(10)
            self.assertIsInstance(a.error, ClientStalled)
            self.assertLess(len(a.out), 70)
            b.join(20)
            self.assertEqual((b.text, b.error), ("B" * 400, None))
            self.idle()

    def test_the_backlog_is_bounded_on_the_solo_path(self):
        with mock.patch.object(server, "CLIENT_BACKLOG", 50):
            self.start(3, LONG)
            a = Client(self.engine, "A.....", max_new=2000, stall=3)
            self.assertTrue(a.stalled.wait(10))
            self.wait_for(lambda: not self.engine.ctl.locked(), 5)  # the engine was stopped, though nobody reads
            a.go.set()
            a.join(10)
            self.assertIsInstance(a.error, ClientStalled)
            self.assertLess(len(a.out), 70)
            self.idle()

    def test_over_http_a_client_that_never_reads_is_dropped(self):
        self.start(3, ("* 60 + [257]", "* 20000 + [257]"), ("STEP = 0.02", "STEP = 0.0002"))
        self.engine.max_context = 60000
        svc = Service(self.engine, ByteTokenizer(), ChatTemplate(server.Path(__file__).parent / "chat_template.jinja"))
        with mock.patch.object(server, "CLIENT_STALL_S", 1.0):
            httpd = serve(svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            httpd.socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            s = socket.socket()
            self.addCleanup(s.close)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            s.connect(httpd.server_address)
            body = json.dumps({"messages": [{"role": "user", "content": "A"}], "stream": True, "max_tokens": 30000,
                               "reasoning_effort": "none"}).encode()
            s.sendall(b"POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
            self.wait_for(lambda: "GEN" in self.heads())
            b = Client(self.engine, "B.....", max_new=5)            # while it does not read
            b.join(5)
            self.assertEqual(len(b.out), 5)
            self.wait_for(lambda: svc.history and svc.history[-1]["finish"] == "disconnect", 15)
            self.idle()


class InStep(Engines):
    SLOW_READ = ("time.sleep(STEP / 2)", "time.sleep(.02)")

    def test_leaving_during_the_prompt_read_stops_it(self):
        self.start(3, self.SLOW_READ)
        z = Client(self.engine, "Z.....")
        self.wait_for(lambda: z.out)
        gen = self.engine.generate(list(b"A" + b"." * 3999), 400, {}, threading.Event())    # 125 chunks: 2.5 s and more
        self.assertIsNone(next(gen))
        t0 = time.monotonic()
        gen.close()
        self.assertLess(time.monotonic() - t0, 1.0)
        b = Client(self.engine, "B.....")
        self.wait_for(lambda: b.out, 1)
        b.join(20)
        self.assertEqual(b.text, "B" * 60)
        z.join(20)
        self.idle()

    def test_the_lines_are_not_given_on_before_the_end_line(self):
        """The engine takes 3 s to answer the STOP: the next request waits for that, and reads its own lines only."""
        self.start(3, ('if stop.is_set():\n                break\n            if active', 'if stop.is_set():\n                time.sleep(3)\n                break\n            if active'),
                   self.SLOW_READ)
        with mock.patch.object(server, "ENGINE_LOST_S", 30):
            z = Client(self.engine, "Z.....")
            self.wait_for(lambda: z.out)
            gen = self.engine.generate(list(b"A" + b"." * 999), 400, {}, threading.Event())
            self.assertIsNone(next(gen))
            closer = threading.Thread(target=gen.close, daemon=True)
            closer.start()
            b = Client(self.engine, "B.....")
            b.join(20)
            self.assertEqual((b.text, b.error), ("B" * 60, None))
            closer.join(5)
            z.join(20)
            self.idle()

    def test_an_engine_that_never_answers_a_stop_is_ended(self):
        self.start(3, ('if stop.is_set():\n                break\n            if active', 'if stop.is_set():\n                time.sleep(60)\n                break\n            if active'),
                   self.SLOW_READ)
        with mock.patch.object(server, "ENGINE_LOST_S", 1.0):
            gen = self.engine.generate(list(b"A" + b"." * 999), 400, {}, threading.Event())
            self.assertIsNone(next(gen))
            t0 = time.monotonic()
            gen.close()
            self.assertLess(time.monotonic() - t0, 10)
            self.assertFalse(self.engine.alive())
            with self.assertRaises(EngineDied):
                list(self.engine.generate([1, 2], 5, {}, threading.Event()))
            self.engine.restart()
            b = Client(self.engine, "B.....")
            b.join(20)
            self.assertEqual(b.text, "B" * 60)

    def admission_fails(self, times):
        """The engine reads the prompt, answers its first token and BADM 0: the state's copy into the slot failed."""
        self.start(3, ("cont = fin == \"length\" and max_new > 1",
                       "nofit = globals().get('nofit', 0) + (len(active) > 0)\n            cont = fin == \"length\" and max_new > 1 and not (active and nofit <= %d)" % times))

    def test_a_prompt_that_did_not_get_into_its_slot_is_sent_again(self):
        self.admission_fails(2)
        z = Client(self.engine, "Z.....", max_new=2000)
        self.wait_for(lambda: z.out)
        y = Client(self.engine, "Y.....", max_new=2000)             # (Z moves to a slot: nothing active then)
        a = Client(self.engine, "A.....")
        for r in (a, y, z):
            r.join(30)
            self.assertIsNone(r.error)
            self.assertGreaterEqual(len(r.out), 60)
        self.idle()

    def test_a_prompt_that_never_gets_into_a_slot_is_an_error(self):
        self.admission_fails(10 ** 6)
        z = Client(self.engine, "Z.....", max_new=2000)
        self.wait_for(lambda: z.out)
        a = Client(self.engine, "A.....")
        a.join(20)
        self.assertIsInstance(a.error, EngineFault)
        z.join(20)
        self.idle()

    def test_a_request_the_pool_never_took_does_not_look_like_a_dying_engine(self):
        e = StrataEngine("missing-executable", [], lazy=True)
        for words in ("cancelled while it waited for the K/V pool", "the request is larger than the K/V pool"):
            with mock.patch.object(e, "alive", lambda: self.fail("it waited for the engine to end")):
                self.assertFalse(e.ended_after_err(words))

    def test_cancelled_while_it_waited_for_the_pool_is_no_error(self):
        self.start(3, ("        mark = b\"NFSOLO\"", "        if b'HELD' in pb:\n            while not stop.is_set():\n                window(); time.sleep(STEP)\n            stop.clear()\n"
                       "            print('ERR cancelled while it waited for the K/V pool', flush=True)\n            continue\n        mark = b\"NFSOLO\""))
        z = Client(self.engine, "Z.....")
        self.wait_for(lambda: z.out)
        a = Client(self.engine, "A HELD")
        self.wait_for(lambda: self.log.read_text().count("GEN") >= 3)
        a.cancel.set()
        a.join(5)
        self.assertEqual((a.is_alive(), a.error, a.out), (False, None, []))
        z.join(20)
        self.assertEqual(z.text, "Z" * 60)
        self.idle()

    def test_a_byield_the_engine_dropped_is_sent_again(self):
        """The first BYIELD comes before the engine takes the BGEN (it waited for the K/V pool) and is dropped."""
        self.start(4, self.SLOW_READ,
                   ("        given = None\n", "        given = None\n        if len(ids) == 3000 and 'held' not in fired:\n            fired.add('held')\n            time.sleep(1.5)\n"
                    "            for l2 in [lines.get() for _ in range(lines.qsize())]:\n                l2.startswith('BYIELD') or lines.put(l2)\n"))
        z = Client(self.engine, "Z.....", max_new=2000)
        self.wait_for(lambda: z.out)
        a = Client(self.engine, "A" + "." * 2999)
        self.wait_for(lambda: " 3000 " in self.log.read_text())
        b = Client(self.engine, "B.....")
        for r in (z, a, b):
            r.join(30)
            self.assertEqual((r.text, r.error), (chr(r.ids[0]) * 60, None))
        self.assertIn("YIELD", self.heads())
        self.idle()

    def test_a_restarts_self_test_goes_before_the_waiting_requests(self):
        with mock.patch.dict(os.environ, {"STRATA_SELFTEST": "1", "STRATA_WARM_SLOTS": "1"}):
            self.start(3, ('"READY 4096 stop"', '"READY 70000 stop"'), ("CH = 32", "CH = 4096"))
            e = self.engine
            self.log.write_text("")
            e.ctl.acquire()                                         # (a prompt read)
            waiting = [Client(e, n + ".....") for n in "ABC"]
            self.wait_for(lambda: e.waiting == 3)
            e.starting = True
            e.ctl.release()
            self.restart()
            for r in waiting:
                r.join(30)
                self.assertEqual((r.text, r.error), (chr(r.ids[0]) * 60, None))
            sizes = [int(x) for x in re.findall(r"^B?GEN \S+ (\d+)", self.log.read_text(), re.M)]
            self.assertEqual(sizes[0], 70000 - 1024)
            first = sizes.index(6)
            self.assertEqual(first, len([n for n in sizes if n > 1000]), sizes)      # all of the start's own came first
            self.assertEqual(e.start_waiting, 0)
            self.idle()


if __name__ == "__main__":
    unittest.main()
