"""install.ps1 / install.sh: an ARM computer is refused with the reason and the way out; the Windows script survives the usual environment trouble."""

import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PS1 = ROOT / "packaging" / "install.ps1"
SH = ROOT / "packaging" / "install.sh"


class Text(unittest.TestCase):
    def setUp(self):
        self.ps1 = PS1.read_text(encoding="utf-8")
        self.sh = SH.read_text(encoding="utf-8")

    def test_arm_is_refused_with_a_reason_and_a_next_step(self):
        self.assertIn("Windows on ARM PC", self.ps1)
        self.assertIn("no engine for ARM", self.ps1)
        self.assertNotIn("has no Strata Terminal yet", self.ps1)
        self.assertIn("ARM processor", self.sh)
        self.assertIn("Apple silicon", self.sh)

    def test_tls12_proxy_sign_in_and_the_real_error_text(self):
        self.assertIn("Tls12", self.ps1)
        self.assertIn("DefaultNetworkCredentials", self.ps1)
        self.assertIn("$($_.Exception.Message)", self.ps1)

    def test_long_paths_junction_and_running_version(self):
        self.assertIn("tar.exe", self.ps1)
        self.assertIn("STRATA_DATA_DIR to a short folder", self.ps1)
        self.assertIn("$LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $current", self.ps1)
        self.assertIn("a program is using it", self.ps1)
        self.assertIn("Windows did not say where your user folder is", self.ps1)
        self.assertNotIn("is the disk full?", self.ps1)


@unittest.skipUnless(os.name == "posix" and shutil.which("curl") and shutil.which("tar"), "needs POSIX sh, curl and tar")
class Manifest(unittest.TestCase):
    """The manifest is read before anything is verified: its version must not name a folder outside the terminal's own."""

    def install(self, version):
        with tempfile.TemporaryDirectory() as d:
            feed, data, keep = Path(d) / "feed", Path(d) / "data", Path(d) / "keep"
            (data / "terminal").mkdir(parents=True)
            feed.mkdir()
            keep.mkdir()
            (keep / "mine.txt").write_text("mine")
            tree = Path(d) / "tree/bin"
            tree.mkdir(parents=True)
            (tree / "strata").write_text("#!/bin/sh\nexit 0\n")
            subprocess.run(["tar", "-czf", str(feed / "t.tar.gz"), "-C", str(tree.parent), "."], check=True)
            sha = hashlib.sha256((feed / "t.tar.gz").read_bytes()).hexdigest()
            machine = {"Linux": "linux-x86_64", "Darwin": "macos-arm64"}[os.uname().sysname]
            (feed / "install-manifest.txt").write_text(f"{machine} {version} t.tar.gz {sha} 100\n")
            env = dict(os.environ, STRATA_FEED=feed.as_uri(), STRATA_DATA_DIR=str(data), STRATA_BIN_DIR=str(Path(d) / "bin"))
            done = subprocess.run(["sh", str(SH)], capture_output=True, text=True, env=env, timeout=60)
            return done, (keep / "mine.txt").exists(), (data / "terminal" / version / "bin/strata").is_file()

    @unittest.skipIf(os.name == "posix" and os.uname().machine not in ("x86_64", "arm64"), "no Terminal for this processor")
    def test_a_version_that_leaves_the_folder_is_refused(self):
        for version in ("../../keep", "..", "1.0/../../../keep"):
            done, kept, _ = self.install(version)
            self.assertNotEqual(done.returncode, 0, version)
            self.assertIn("manifest is damaged", done.stderr)
            self.assertTrue(kept, version)
        done, kept, there = self.install("0.2.3-rc.1")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(kept and there)


@unittest.skipUnless(shutil.which("powershell"), "no PowerShell")
class Run(unittest.TestCase):
    def test_native_arm_stops_before_any_download(self):
        env = dict(os.environ, PROCESSOR_ARCHITECTURE="ARM64", STRATA_FEED="http://127.0.0.1:9")
        env.pop("PROCESSOR_ARCHITEW6432", None)
        done = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(PS1)],
                              capture_output=True, text=True, env=env, timeout=120)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("Windows on ARM PC", done.stderr + done.stdout)
        self.assertNotIn("Downloading", done.stdout)


if __name__ == "__main__":
    unittest.main()
