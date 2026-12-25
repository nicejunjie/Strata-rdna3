"""One place names where updates come from, and upstream's releases are never taken by themselves."""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_cli import update_cmd  # noqa: E402
from strata_control import engine_component as ec, release_source, updater  # noqa: E402

UPSTREAM_DOWNLOAD = re.compile(r"Niko1221/Strata/(?:releases/latest/download|archive)")


class Source(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(update_cmd.ENV_FEED, None)

    def ask(self, root, feed=None):
        return update_cmd._feed_source(argparse.Namespace(feed=feed), Path(root))

    def test_no_source_is_refused_and_a_named_one_is_taken(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(release_source.NoReleases) as said:
                self.ask(tmp)
            self.assertIn("STRATA_UPDATE_FEED", str(said.exception))
            self.assertEqual(self.ask(tmp, "http://x/feed"), "http://x/feed")
            os.environ[update_cmd.ENV_FEED] = "http://y/feed"
            self.assertEqual(self.ask(tmp), "http://y/feed")

    def test_a_remembered_feed_counts_unless_it_is_the_old_built_in_one(self):
        def remember(source):
            return mock.patch.object(updater, "State", lambda root: argparse.Namespace(data={"feed": {"source": source}}))
        with remember("https://example.org/strata-feed.json"):
            self.assertEqual(self.ask("/nowhere"), "https://example.org/strata-feed.json")
        with remember(release_source.UPSTREAM_FEED), self.assertRaises(release_source.NoReleases):
            self.ask("/nowhere")

    def test_strata_update_says_so_and_reaches_no_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "STRATA_COMPONENTS_DIR": tmp, "STRATA_ENGINE_BACKEND": "hip", "XDG_CONFIG_HOME": tmp,
                   "https_proxy": "http://127.0.0.1:9", "STRATA_NO_ACQUIRE": ""}
            r = subprocess.run([sys.executable, str(ROOT / "strata.py"), "update", "--check", "--output", "json"], env=env,
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 5, r.stderr)
            self.assertEqual(json.loads(r.stdout)["error"]["message"], release_source.NO_RELEASES)

    def test_only_the_one_file_names_a_download_of_upstream(self):
        """setup.py's --prebuilt default is the exception: a first engine may be upstream's (it says so), an update never is."""
        for name in ("UPDATE.bat", "update.sh", "packaging/install.sh", "packaging/install.ps1", "packaging/make_local_feed.py", "packaging/feed_tool.py",
                     "strata_cli/update_cmd.py", "strata_cli/launch/runner.py", "strata_control/engine_component.py",
                     "apps/host/server/updates.mjs", "apps/desktop/src-tauri/tauri.conf.json"):
            self.assertIsNone(UPSTREAM_DOWNLOAD.search((ROOT / name).read_text(encoding="utf-8")), name)
        for name in ("UPDATE.bat", "update.sh"):
            self.assertIn(release_source.SOURCE["source_zip"], (ROOT / name).read_text(encoding="utf-8"))


class Launch(unittest.TestCase):
    def ensure(self, status, stale=None):
        from strata_cli.launch import settings as S
        from strata_cli.launch.runner import Runner
        seen, spawned = [], []
        r = Runner(S.LaunchSettings(family="qwen", model="Q2_0", context=32768), catalog=mock.Mock(), emit=seen.append, assume_yes=True)
        r.stale_engine = lambda version: stale
        with mock.patch.dict(os.environ), mock.patch.object(ec, "status", return_value=status), \
                mock.patch.object(updater, "State", lambda root: argparse.Namespace(data={})), \
                mock.patch.object(Runner, "_spawn", side_effect=lambda argv, **kw: spawned.append(argv)):
            os.environ.pop(update_cmd.ENV_FEED, None)
            r.ensure_engine()
        return r, spawned

    def test_an_old_engine_is_started_as_it_is(self):
        r, spawned = self.ensure({"usable": True, "engine": {"version": "0.1.40", "backend": "hip"}}, "The engine is older than this model needs.")
        self.assertEqual(spawned, [])
        self.assertIn(release_source.NO_RELEASES, r.notices[0])

    def test_no_engine_is_said_and_nothing_is_fetched(self):
        r, spawned = self.ensure({"usable": False})
        self.assertEqual(spawned, [])
        self.assertEqual(r.engine_problem, release_source.NO_RELEASES)


class Setup(unittest.TestCase):
    def test_an_update_never_takes_upstreams_engine_by_itself(self):
        import setup
        with tempfile.TemporaryDirectory() as tmp:
            eng = Path(tmp)
            (eng / setup.EXE).write_bytes(b"mine")
            text = json.dumps({"version": "0.1.1", "source": "prebuilt", "archs": [89]})
            (eng / "BUILD.json").write_text(text, encoding="utf-8")
            said = []
            for url, fetched in ((setup.PREBUILT_URL, 0), (setup.PREBUILT_URL.rstrip("/"), 0), ("https://example.org/dl/", 1)):
                with mock.patch.object(setup, "engine_dir", lambda toolkit=13: eng), mock.patch.object(setup, "warn", said.append), \
                        mock.patch.object(setup, "update_engine_gpu", lambda toolkit=13: {"arch": 89}), \
                        mock.patch.object(setup, "get_prebuilt", return_value=None) as get:
                    setup.update_installed_engine(url, 13)
                self.assertEqual(get.call_count, fetched, url)
                self.assertEqual((eng / "BUILD.json").read_text(encoding="utf-8"), text)
            self.assertIn("--prebuilt", said[0])

    def test_a_first_engine_is_said_to_be_the_original_projects_before_it_is_fetched(self):
        import setup
        for get, args in ((setup.get_prebuilt, ({"arch": 89}, "gpu")), (setup.get_prebuilt_hip, ({"arch": "gfx1100"},))):
            for url, told in ((setup.PREBUILT_URL, True), ("https://example.org/dl/", False)):
                order = []
                with tempfile.TemporaryDirectory() as tmp, mock.patch.object(setup, "ROOT", Path(tmp)), \
                        mock.patch.object(setup, "engine_dir", lambda toolkit=13: Path(tmp) / "engine"), \
                        mock.patch.object(setup.acquisition, "require", lambda what: None), mock.patch.object(setup, "_urlopen", mock.Mock()), \
                        mock.patch.object(setup, "source_version", lambda: "0.1.46"), \
                        mock.patch.object(setup, "warn", lambda m, *a: order.append(m)), mock.patch.object(setup, "say", lambda *a: None), \
                        mock.patch.object(setup, "download", side_effect=lambda *a, **k: order.append("download") or (_ for _ in ()).throw(KeyError)):
                    with self.assertRaises(KeyError):
                        get(url, *args)
                self.assertEqual(order[-1], "download")
                self.assertEqual(any("original project's build" in m for m in order[:-1]), told, (get.__name__, url))


if __name__ == "__main__":
    unittest.main()
