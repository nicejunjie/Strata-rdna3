"""rdna3/doctor.py: the shipped setups before run.py filled them, the card's real PCIe link, and what is named as the cause."""

import contextlib
import importlib.util
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(f"rdna3_{name}", ROOT / "rdna3" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Doctor(unittest.TestCase):
    def setUp(self):
        self.doctor = load("doctor")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def said(self, setup, **more):
        path = ROOT / "rdna3" / "configs" / f"{setup}.json"
        self.doctor.findings.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            self.doctor.check_config(json.loads(path.read_text()), path, **more)
        return self.doctor.findings

    def test_a_shipped_setup_is_read_as_what_it_is(self):
        if not Path("/proc/meminfo").exists():
            self.skipTest("Linux only")
        with mock.patch.dict("os.environ", clear=True):
            for setup in ("iq3-1gpu", "iq4-1gpu", "q4-1gpu", "iq3-2gpu", "iq4-2gpu", "q4-2gpu"):
                queues = [x for x in self.said(setup) if "GPU_MAX_HW_QUEUES" in x[1]]
                self.assertEqual([s for s, _ in queues], [0], (setup, queues))
                self.assertEqual("2-GPU" in queues[0][1], setup.endswith("2gpu"), setup)
            self.assertTrue(any("--data" in t for _, t in self.said("iq4-2gpu")))
            shard = self.dir / "models/unsloth-UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"
            shard.parent.mkdir(parents=True)
            shard.write_bytes(b"GGUF")
            self.assertTrue(any("(1 files)" in t for _, t in self.said("iq4-2gpu", data=self.dir)))

    def cards(self, slot):
        """A Radeon as sysfs shows it: root port, the card's own switch (two bridges), the chip at x16 inside the card."""
        chain = [("0000:00:01.1", slot), ("0000:01:00.0", slot), ("0000:02:00.0", (16, 16)), ("0000:03:00.0", (16, 16))]
        at = self.dir / "pci0000:00"
        for name, (speed, width) in chain:
            at = at / name
            at.mkdir(parents=True)
            (at / "current_link_speed").write_text(f"{speed:.1f} GT/s PCIe\n")
            (at / "current_link_width").write_text(f"{width}\n")
        (at / "vendor").write_text("0x1002\n")
        (at / "class").write_text("0x030000\n")
        devices = self.dir / "devices"
        devices.mkdir()
        (devices / at.name).symlink_to(at)
        return self.doctor.amd_gpus(devices)

    def test_the_link_is_the_slots_not_the_one_inside_the_card(self):
        self.assertEqual([g["link"] for g in self.cards((16, 4))], [(16.0, 4)])

    def host(self, flags, link):
        real = Path.read_text
        self.doctor.findings.clear()
        with mock.patch.object(Path, "read_text", lambda p, *a, **k: f"flags : {flags}\n" if str(p) == "/proc/cpuinfo" else real(p, *a, **k)), \
                mock.patch.object(self.doctor, "amd_gpus", lambda: [{"bdf": "x", "link": link}]), contextlib.redirect_stdout(io.StringIO()):
            self.doctor.check_host()
        return self.doctor.findings

    def test_the_measured_link_is_fine_and_a_narrower_one_is_noted(self):
        self.assertEqual(self.host("avx2", (16.0, 8))[-1][0], 0)
        self.assertEqual(self.host("avx2", (16.0, 4))[-1][0], 1)

    def test_a_virtual_machine_does_not_hide_a_measured_fault(self):
        log = self.dir / "engine.log"
        log.write_text("strata generate: PCIe probe: 3.0 GB/s host->device (best of 3.0)\n")
        self.host("avx2 hypervisor", (16.0, 8))
        with contextlib.redirect_stdout(io.StringIO()):
            self.doctor.check_log(log)
        self.assertIn("PCIe probe", next(t for s, t in self.doctor.findings if s == 2))


class ReadmeSteps(unittest.TestCase):
    def test_run_names_the_steps_the_readme_has(self):
        steps = dict(re.findall(r"^## (\d)\. (.+)$", (ROOT / "rdna3/README.md").read_text(encoding="utf-8"), re.M))
        source = (ROOT / "rdna3/run.py").read_text(encoding="utf-8")
        self.assertIn("build the engine", steps[re.search(r"no HIP engine.*step (\d)", source)[1]])
        self.assertIn("fetch the models", steps[re.search(r"missing \(rdna3/README.md, step (\d)", source)[1]])
        self.assertIn("expert file", steps[re.search(r"one prepacked file \(rdna3/README.md, step (\d)", source)[1]])


if __name__ == "__main__":
    unittest.main()
