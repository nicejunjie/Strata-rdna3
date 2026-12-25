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

UPSTREAM_DOWNLOAD = re.compile(r"(?i)(?:Niko1221/Strata/(?:releases|archive)|ghcr\.io/niko1221)")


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
        for name in ("setup.py", "docker/fetch-engines.py", "docker/publish.sh", "docker/entrypoint.sh", "docker/Dockerfile", "docker/compose/.env.example",
                     "docker/compose/docker-compose.amd.yml", "docker/compose/docker-compose.nvidia.yml", "docker/compose/docker-compose.intel.yml",
                     ".github/workflows/docker-images.yml", "strata_control/updater.py", "strata_control/feed.py", "strata_cli/launch/catalog.py",
                     "apps/host/server/bundled-engine.mjs", "apps/host/server/release-source.mjs", "apps/host/server/native-control.mjs",
                     "tools/hip/build_windows.bat", "tools/hip/package_windows.py", "UPDATE.bat", "update.sh", "packaging/install.sh", "packaging/install.ps1", "packaging/make_local_feed.py", "packaging/feed_tool.py",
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


class LaunchStops(Launch):
    """A PC setup has nothing for is told before the model is touched."""

    def test_nvidia_and_windows_stop_first(self):
        from strata_cli.launch.runner import LaunchError
        for status, text in (({"usable": False, "backend": "cuda", "platform": "linux-x86_64"}, release_source.NO_NVIDIA),
                             ({"usable": False, "backend": "hip", "platform": "windows-x86_64"}, release_source.NO_WINDOWS_ENGINE)):
            with self.assertRaises(LaunchError) as said:
                self.ensure(status)
            self.assertIn(text, str(said.exception))


class Setup(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name in ("STRATA_TEST_NVIDIA", "STRATA_PREBUILT_URL", "STRATA_UPDATE_FEED", "STRATA_ENGINE_BACKEND"):
            os.environ.pop(name, None)

    AMD = [{"index": 0, "name": "AMD Radeon RX 7900 XTX", "vram_gb": 24.0, "arch": "gfx1100", "vendor": "amd"}]
    NVIDIA = [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "vram_gb": 24.0, "arch": "89", "archs": [89], "driver": "590.0"}]

    def run_main(self, *argv, amd=(), nvidia=(), win=False):
        """setup.main() on a PC with these cards, where a question, a program, a download and a request are all a failure."""
        import contextlib
        import io

        import setup
        used, out = [], io.StringIO()

        def no(name):
            def used_it(*a, **k):
                used.append((name, str(a[:1])))
                raise SystemExit(99)
            return used_it
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as st:
            for patch in (mock.patch.object(setup, "ROOT", Path(tmp)), mock.patch.object(setup, "WIN", win),
                          mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": tmp, "APPDATA": tmp}),
                          mock.patch.object(setup, "gpus", lambda: list(nvidia)), mock.patch.object(setup, "amd_gpus", lambda *a, **k: list(amd)),
                          mock.patch.object(setup, "amd_problem", lambda g: None), mock.patch.object(sys, "argv", ["setup.py", *argv]),
                          mock.patch("builtins.input", no("question")), mock.patch.object(setup.urllib.request, "urlopen", no("request")),
                          mock.patch.object(setup.subprocess, "run", no("program")), mock.patch.object(setup.subprocess, "Popen", no("program")),
                          mock.patch.object(setup, "download", no("download")), mock.patch.object(setup, "pip_install", no("pip")),
                          mock.patch.object(setup, "data_folder", no("goes on"))):
                st.enter_context(patch)
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                try:
                    code = setup.main()
                except SystemExit as e:
                    code = e.code
        return code, out.getvalue(), used

    def test_a_pc_with_only_nvidia_cards_stops_before_anything(self):
        for argv in ((), ("--yes",), ("--setup", "--backend", "cuda"), ("--build",)):
            code, out, used = self.run_main(*argv, nvidia=self.NVIDIA)
            self.assertEqual((code, used), (1, []), (argv, out))
            self.assertIn(release_source.NO_NVIDIA, out)

    def test_amd_on_windows_stops_before_anything(self):
        code, out, used = self.run_main("--yes", amd=self.AMD, win=True)
        self.assertEqual((code, used), (1, []), out)
        self.assertIn(release_source.NO_WINDOWS_ENGINE, out)

    def test_an_amd_card_goes_on_also_beside_an_nvidia_one(self):
        for nvidia in ((), self.NVIDIA):
            code, out, used = self.run_main("--yes", amd=self.AMD, nvidia=nvidia)
            self.assertEqual((code, used[0][0]), (99, "goes on"), out)

    def test_a_named_engine_goes_on(self):
        for kw in ({"nvidia": self.NVIDIA}, {"amd": self.AMD, "win": True}):
            code, out, used = self.run_main("--yes", "--prebuilt", "https://example.org/dl/", **kw)
            self.assertEqual((code, used[0][0]), (99, "goes on"), out)

    def test_no_address_means_no_request(self):
        """The two functions that fetch a ready-made engine ask nobody when no address and no feed was named."""
        import setup
        self.assertIsNone(setup.PREBUILT_URL)
        for get, args in ((setup.get_prebuilt, ({"arch": 89}, "gpu")), (setup.get_prebuilt_hip, ({"arch": "gfx1100"},))):
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(setup, "ROOT", Path(tmp)), \
                    mock.patch.object(setup, "engine_dir", lambda toolkit=13: Path(tmp) / "engine"), \
                    mock.patch.object(setup.acquisition, "require", lambda what: None), mock.patch.object(setup, "_urlopen") as opened, \
                    mock.patch.object(setup, "download") as got, mock.patch.object(setup.subprocess, "run") as ran, \
                    mock.patch.object(setup, "say", lambda *a: None), mock.patch.object(setup, "warn", lambda *a: None):
                self.assertIsNone(get(None, *args))
            self.assertEqual((opened.call_count, got.call_count, ran.call_count), (0, 0, 0), get.__name__)

    def test_an_installed_engine_of_the_original_project_is_named_and_kept(self):
        import setup
        for meta, told in (({"source": "prebuilt", "backend": "hip"}, True), ({"source": "prebuilt", "archs": [89]}, True),
                           ({"source": "prebuilt", "backend": "hip", "project": "Strata-rdna3"}, False),
                           ({"source": "prebuilt", "from": "https://example.org/dl/"}, False), ({"source": "local", "backend": "hip"}, False)):
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(setup, "warn") as warn:
                eng = Path(tmp)
                (eng / setup.EXE).write_bytes(b"theirs")
                (eng / "BUILD.json").write_text(json.dumps(meta), encoding="utf-8")
                self.assertEqual(setup.engine_origin_note(eng), told, meta)
                self.assertEqual((eng / setup.EXE).read_bytes(), b"theirs")
                self.assertEqual(warn.call_count, int(told))

    def test_the_app_says_the_same_sentence(self):
        text = (ROOT / "apps/host/server/release-source.mjs").read_text(encoding="utf-8")
        self.assertIn(f"'{release_source.NO_NVIDIA}'", text)

    def test_an_update_never_takes_upstreams_engine_by_itself(self):
        import setup
        with tempfile.TemporaryDirectory() as tmp:
            eng = Path(tmp)
            (eng / setup.EXE).write_bytes(b"mine")
            text = json.dumps({"version": "0.1.1", "source": "prebuilt", "archs": [89]})
            (eng / "BUILD.json").write_text(text, encoding="utf-8")
            said = []
            for url, fetched in ((None, 0), ("https://example.org/dl/", 1)):
                with mock.patch.object(setup, "engine_dir", lambda toolkit=13: eng), mock.patch.object(setup, "warn", said.append), \
                        mock.patch.object(setup, "update_engine_gpu", lambda toolkit=13: {"arch": 89}), \
                        mock.patch.object(setup, "get_prebuilt", return_value=None) as get:
                    setup.update_installed_engine(url, 13)
                self.assertEqual(get.call_count, fetched, url)
                self.assertEqual((eng / "BUILD.json").read_text(encoding="utf-8"), text)

    def test_a_named_engine_of_the_original_project_is_said_to_be_that(self):
        import setup
        for get, args in ((setup.get_prebuilt, ({"arch": 89}, "gpu")), (setup.get_prebuilt_hip, ({"arch": "gfx1100"},))):
            for url, told in (("https://github.com/Niko1221/Strata/releases/latest/download/", True), ("https://example.org/dl/", False)):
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
