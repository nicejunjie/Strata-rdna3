"""What a start remembers about how many requests fit (serve/server.py batch_fit_*)."""
import os
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from serve import server


class Fit(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(unittest.mock.patch.object(server, "BATCH_FIT_FILE", str(self.tmp / "fit.json")))

    def test_another_build_is_measured_again(self):
        exe = self.tmp / "engine"
        exe.write_bytes(b"one")
        a = server.batch_fit_key(exe, ["--batch", "16"], {})
        self.assertEqual(a, server.batch_fit_key(exe, ["--batch", "16"], {}))
        exe.write_bytes(b"another")
        self.assertNotEqual(a, server.batch_fit_key(exe, ["--batch", "16"], {}))
        server.batch_fit_key(self.tmp / "none", [], {})      # no such file: still a key

    def test_the_pool_size_does_not_hide_what_fitted(self):
        exe, started = self.tmp / "engine", []
        exe.write_bytes(b"one")
        env = {"STRATA_KV_POOL": "1"}
        key = server.batch_fit_key(exe, ["--batch", "16"], env)
        server.batch_fit_remember("pool:" + key, 98304)
        server.batch_fit_remember(key, 8)

        class Started(Exception):
            pass

        def popen(cmd, *a, **k):
            started.append(list(cmd))
            raise Started
        for name in ("--batch", "--slots"):
            with unittest.mock.patch.object(server.subprocess, "Popen", popen), self.assertRaises(Started):
                server.StrataEngine(str(exe), [name, "16"], env=dict(env))
        self.assertEqual([c[c.index("--batch") + 1] for c in started], ["8", "8"])

    def failed_start(self, alive):
        """The part of a start after the self-test said no, with an engine that is alive or gone."""
        starts = []
        e = object.__new__(server.StrataEngine)
        real = server.StrataEngine.__init__

        def again(self, exe, args, *a, **k):
            starts.append(list(args))
        ready = unittest.mock.MagicMock()
        ready.stdout = iter(["INFO batch_slots=16\n", "READY 262144 stop\n"])
        ready.poll.return_value = None
        with unittest.mock.patch.multiple(server.StrataEngine, _selftest=lambda s: "it failed", alive=lambda s: alive, close=lambda s: None,
                                          _may_stream=lambda s: False), \
                unittest.mock.patch.object(server.subprocess, "Popen", return_value=ready):
            def init(self, exe, args, cwd=None, log=None, env=None, lazy=False, cpus=None, _attempt=0):
                return (again if _attempt else real)(self, exe, args, cwd, log, env, lazy, cpus, _attempt)
            with unittest.mock.patch.object(server.StrataEngine, "__init__", init):
                e.__init__("engine", ["--batch", "16", "--max-context", "262144"], env=dict(os.environ))
        return starts, server.batch_fit_load()

    def test_a_crash_is_not_remembered(self):
        starts, kept = self.failed_start(alive=False)
        self.assertEqual(starts[-1][1], "8")
        self.assertEqual(kept, {})

    def test_a_measured_answer_is(self):
        starts, kept = self.failed_start(alive=True)
        self.assertEqual(starts[-1][1], "8")
        self.assertEqual(list(kept.values()), [8])


if __name__ == "__main__":
    unittest.main()
