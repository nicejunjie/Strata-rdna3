"""rdna3/run.py: the hipBLASLt table of the ROCm that is installed, not of the one the configs were written with."""

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("rdna3_run", ROOT / "rdna3" / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


class TuningTable(unittest.TestCase):
    NAMED = str(ROOT / "tools/hip/gfx1100-hipblaslt-100200.txt")

    def table(self, version):
        with tempfile.TemporaryDirectory() as d:
            if version:
                header = Path(d) / "include/hipblaslt/hipblaslt-version.h"
                header.parent.mkdir(parents=True)
                header.write_text("".join(f"#define HIPBLASLT_VERSION_{k} {v}\n" for k, v in zip(("MAJOR", "MINOR", "PATCH"), version)))
            cfg = {"env": {"STRATA_HIPBLASLT_TUNING": self.NAMED}, "lib_dirs": [str(Path(d) / "lib")]}
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                run.tuning_table(cfg)
            return Path(cfg["env"]["STRATA_HIPBLASLT_TUNING"]).name, err.getvalue()

    def test_the_pinned_rocm_keeps_its_table(self):
        self.assertEqual(self.table((1, 2, 0)), ("gfx1100-hipblaslt-100200.txt", ""))

    def test_another_rocm_gets_its_own_table(self):
        self.assertEqual(self.table((1, 4, 1)), ("gfx1100-hipblaslt-100401.txt", ""))

    def test_a_rocm_without_a_table_is_said(self):
        self.assertIn("no tuning table", self.table((9, 9, 9))[1])
        self.assertIn("could not be read", self.table(None)[1])

    def test_a_config_without_a_table_is_left_alone(self):
        run.tuning_table({"env": {}, "lib_dirs": []})


if __name__ == "__main__":
    unittest.main()
