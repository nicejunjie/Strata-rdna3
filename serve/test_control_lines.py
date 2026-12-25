"""[claude 12-25] --batch: the control lines (one admission at a time) and the jobs of the server's own that use the engine or its GPU:
an image job, a VRAM resize, a picture for a GPU encoder.

    python -m unittest serve.test_control_lines -v
"""
import tempfile
import threading
import time
import unittest
from unittest import mock

import serve.server as server
from serve import images as images_api
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service, StrataEngine, Vision
from serve.test_client_stall import Engines
from serve.test_images import image_cfg
from serve.test_restart_lease import Client

LONG = ("* 60 + [257]", "* 300 + [257]")
VRAM = ('    if line.startswith("BYIELD "):', '    if line.startswith("VRAM"):\n        print("VRAM reserve_mib=1 expert_slots=5", flush=True)\n'
        '        continue\n    if line.startswith("BYIELD "):')
SLOW_READ = ("time.sleep(STEP / 2)", "time.sleep(.02)")


class Jobs(Engines):
    def service(self, vision=None):
        return Service(self.engine, ByteTokenizer(), ChatTemplate(server.Path(__file__).parent / "chat_template.jinja"), vision=vision)

    def ask(self, svc, text, max_new=400):
        """One request through the Service, on a thread; its text in `.got`, its error in `.error`."""
        def go():
            try:
                for kind, x in svc.run(list(text.encode()), False, None, max_new, {}, t.cancel):
                    if kind == "event":
                        t.got += x.text or ""
            except Exception as e:      # noqa: BLE001 - looked at by the test
                t.error = e
        t = threading.Thread(target=go, daemon=True)
        t.got, t.error, t.cancel = "", None, threading.Event()
        t.start()
        return t

    def job(self, svc, during):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        gen = images_api.ImageGen(image_cfg(d.name, gpu_policy="keep"))

        def go():
            with images_api.gpu_turn(svc, gen, {"width": 512, "height": 512}):
                during()
        t = threading.Thread(target=go, daemon=True)
        t.start()
        return t

    def finish(self, *threads):
        for t in threads:
            t.join(20)
            self.assertFalse(t.is_alive(), "it waits for good")
            self.assertIsNone(getattr(t, "error", None))

    def test_an_image_job_lets_the_running_requests_take_the_control_lines(self):
        self.start(3, LONG, args=("--slotcache",))
        svc = self.service()
        a = self.ask(svc, "A.....", 60)
        self.wait_for(lambda: a.got)
        b = self.ask(svc, "B.....")                                 # in a slot: goes back to the solo path once A is done
        self.wait_for(lambda: b.got)
        beside = []
        job = self.job(svc, lambda: beside.append(len(svc.live_reqs)))
        self.finish(a, b, job)
        self.assertEqual((set(b.got), beside), ({"B"}, [0]))         # (the fake engine starts its reply again there)
        self.assertIn("GEN", self.heads()[2:])                      # (it did take them)
        self.idle()

    def test_a_request_that_comes_during_an_image_job_waits_for_it(self):
        self.start(3)
        svc, going = self.service(), threading.Event()
        seen = []

        def during():
            going.set()
            time.sleep(1.0)
            seen.append((len(svc.live_reqs), self.heads()))
        job = self.job(svc, during)
        self.assertTrue(going.wait(10))
        a, b = self.ask(svc, "A....."), self.ask(svc, "B.....")
        self.finish(job, a, b)
        self.assertEqual(seen, [(0, [])])
        self.assertEqual((a.got, b.got), ("A" * 60, "B" * 60))
        self.assertEqual((svc.status["queued"], svc.alone_wanted), (0, 0))

    def test_an_image_job_and_a_request_that_starts_at_once(self):
        """The job used to hold the lines and wait for the request, which waited for the lines."""
        self.start(3)
        svc = self.service()
        for _ in range(5):
            a, job = self.ask(svc, "A.....", 5), self.job(svc, lambda: None)
            self.finish(a, job)

    def test_an_eager_reload_after_an_image_job_tests_itself(self):
        self.start(3)
        svc = self.service()
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        gen = images_api.ImageGen(image_cfg(d.name, gpu_policy="unload", reload="eager"))
        with mock.patch.object(StrataEngine, "_selftest", StrataEngine._warm_slots):

            def go():
                with images_api.gpu_turn(svc, gen, {"width": 512, "height": 512}):
                    pass
            job = threading.Thread(target=go, daemon=True)
            job.start()
            self.finish(job)
        self.assertTrue(self.engine.alive())

    def test_a_vram_resize_does_not_read_an_admissions_lines(self):
        self.start(3, LONG, SLOW_READ, VRAM)
        z = Client(self.engine, "Z.....", max_new=300)
        self.wait_for(lambda: z.out)
        for n in (2000, 2032, 2064):                                # (two readers of one queue take its lines in turn)
            a = Client(self.engine, "A" + "." * (n - 1), max_new=20)
            self.wait_for(lambda: f" {n} " in self.log.read_text())
            self.assertEqual(self.engine.vram(1)["expert_slots"], 5)    # (as ensure_loaded and an elastic encoder call it)
            self.finish(a)
            self.assertEqual(a.text, "A" * 20)
        z.cancel.set()
        self.finish(z)
        self.assertEqual(self.service().vram(1)["status"], "ok")    # it holds the lines itself
        self.idle()

    def test_a_job_waits_for_the_last_line_of_a_request_that_left(self):
        self.start(3)
        svc = self.service()
        self.engine.slot_busy[1] = True                             # as _release_slot_when_done leaves it until the BDONE
        beside = []
        job = self.job(svc, lambda: beside.append(any(self.engine.slot_busy)))
        time.sleep(0.5)
        self.assertEqual(beside, [])
        self.engine.slot_busy[1] = False
        self.finish(job)
        self.assertEqual(beside, [False])

    def test_a_gpu_encoder_does_not_run_beside_the_windows(self):
        for gpu, card, alone in ((True, True, True), (False, True, False), (True, False, False)):
            with self.subTest(gpu=gpu, card=card):
                self.start(3, LONG)
                vision = Vision({"exe": "e", "mmproj": "m", "model": "n", "gpu": gpu}, lazy=True)
                self.addCleanup(vision.shutdown)
                vision.engine_card, vision.stopped, vision.proc = card, False, mock.Mock()
                vision.proc.poll.return_value = None
                svc, running = self.service(vision), []

                def answer(timeout, what):
                    running.append(sum(self.engine.slot_busy) + self.engine.ctl.locked() * (not alone))
                    return "OK 3"
                vision._readline = answer
                a, b = self.ask(svc, "A....."), None
                self.wait_for(lambda: a.got)
                b = self.ask(svc, "B.....")
                self.wait_for(lambda: b.got)
                with svc._turn():
                    vision.encode_all([b"\xff\xd8\xff" + b"picture"])
                    self.assertEqual(not svc.live_reqs, alone)
                    vision.encode_all([b"\xff\xd8\xff" + b"picture"])   # known already: waits for nobody
                self.finish(a, b)
                self.assertEqual((len(running), running[0] == 0), (1, alone))
                self.engine.unload()


class InStep(Engines):
    def test_a_full_pipe_does_not_stop_the_pump(self):
        """The engine takes a long prompt only while somebody reads what it prints: a BSTOP must not wait on the pump's thread."""
        self.start(2)
        with self.engine.wlock:                                     # another thread writes
            t = threading.Thread(target=self.engine._stop_slow, args=(self.engine.proc, 0), daemon=True)
            t.start()
            t.join(2)
            self.assertFalse(t.is_alive())

    def test_an_engine_replaced_while_a_request_leaves_keeps_its_slots(self):
        self.start(3)
        e = self.engine
        z = Client(e, "Z.....")
        self.wait_for(lambda: z.out)
        gen = e.generate(list(b"A....."), 400, {}, threading.Event())
        for _ in range(4):
            next(gen)
        slot = next(i for i, v in enumerate(e.slot_live) if v and v["prompt_tokens"] == 6 and i in e.slot_claims)
        sent = []

        def replaced(slot):                                         # the wait for its last line, during which the engine is started again
            e.gen += 1
            return None
        with mock.patch.object(server, "EOS_IDS", set(range(256))), mock.patch.object(e, "_bdone_after_eos", replaced), \
                mock.patch.object(e, "_send", sent.append):
            gen.close()
        self.assertEqual(sent, [])
        self.assertIn(slot, e.slot_claims)
        e.gen -= 1

    def test_a_request_that_was_not_sent_goes_on_with_the_new_engine(self):
        self.start(3)
        e = self.engine
        z = Client(e, "Z.....")
        self.wait_for(lambda: z.out)
        pick, bumped = e._pick_slot_for, []

        def replaced(prompt, out, need=0):
            if not bumped and not out:                              # between its turn and its slot
                bumped.append(1)
                e.gen += 1
            return pick(prompt, out, need)
        with mock.patch.object(e, "_pick_slot_for", replaced):
            a = Client(e, "A.....")
            a.join(20)
        self.assertEqual((bumped, a.text, a.error), ([1], "A" * 60, None))

    def test_a_failed_read_leaves_no_yield_behind(self):
        self.start(3)
        e = self.engine
        control = e._control

        def gives_way(*a, **k):
            yield from control(*a, **k)
            e._yielded = (0, 32)
            e._last_done = "DONE 0 6 1 1 nonfinite"
        with mock.patch.object(e, "_control", gives_way):
            a = Client(e, "A.....")
            a.join(10)
        self.assertIsInstance(a.error, server.EngineNonFinite)
        self.assertIsNone(e._yielded)

    def test_a_new_request_leaves_the_progress_of_the_read_in_flight(self):
        self.start(3, SLOW_READ)
        e = self.engine
        a = Client(e, "A" + "." * 1999)
        self.wait_for(lambda: e.progress)
        b = Client(e, "B" + "." * 1999)
        self.wait_for(lambda: e.waiting or b.out)
        self.assertIsNotNone(e.progress)
        for r in (a, b):
            r.join(20)
            self.assertIsNone(r.error)


del Engines                                                         # (its tests, if any, are test_client_stall's)

if __name__ == "__main__":
    unittest.main()
