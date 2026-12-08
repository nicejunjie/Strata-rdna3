"""The engine command line main's server builds from a run config - no GPU, no engine.

* the two Qwen4-35B-A3B configs (rel64 qwen4-run-configs) resolve to the arguments the Qwen4 worktree server (qwen4-20261206/terminal, the server of the 12-07 numbers)
  built, DFlash2 included (same flags and values, order aside: --draft dflash2 --draft-model PACK --draft-fallback none --draft-tap block-input, no --mtp DIR).  The one flag that server adds,
  --conversation-cache-mib (its RAM-sized conversation cache), is not in main and is not a drafter flag.
* the six Flash Next production configs resolve to exactly what main built before the Qwen4 work (fixtures/launch/expected_args.json "flashnext_before").
* a config that names its DFlash2 pack never starts on another drafter: a missing pack refuses the start (RuntimeError), it does not fall back to the MTP.

    python -m unittest serve.test_drafter_launch
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import server  # noqa: E402

FIX = ROOT / "serve" / "fixtures" / "launch"
EXPECTED = json.loads((FIX / "expected_args.json").read_text(encoding="utf-8"))
SERVER_ONLY = ("--conversation-cache-mib",)           # the Qwen4 worktree server's own RAM-sized conversation cache


def resolve(cfg: dict) -> list[str]:
    with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(server, "drafting_card_class", lambda: "other"):
        return [str(a) for a in server.engine_args(json.loads(json.dumps(cfg)))]


def without_flag(args: list[str], flag: str) -> list[str]:
    out, i = [], 0
    while i < len(args):
        if args[i] == flag:
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out


def groups(args: list[str]) -> list[tuple[str, ...]]:
    """The command line as (flag, values...) groups, sorted: the engine reads its flags in any order (the two servers append them in a different one)."""
    out: list[list[str]] = []
    for a in args:
        if a.startswith("--") or not out:
            out.append([a])
        else:
            out[-1].append(a)
    return sorted(tuple(g) for g in out)


class Qwen4Launch(unittest.TestCase):
    def check(self, name: str):
        cfg = json.loads((FIX / name).read_text(encoding="utf-8"))
        want = EXPECTED["qwen4_server"][name]
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp) / "dflash2.pack"
            with pack.open("wb") as f:
                f.truncate(2 << 20)                                 # a pack file that "is here" (the check is its presence and size)
            old = cfg["dflash2"]["pack"]
            cfg["dflash2"]["pack"] = str(pack)
            got = resolve(cfg)
        want = [str(pack) if a == old else a for a in want]
        for flag in SERVER_ONLY:
            want = without_flag(want, flag)
        self.assertEqual(groups(got), groups(want))
        self.assertEqual(got[got.index("--draft") + 1], "dflash2")
        self.assertIn("--draft-tap", got)
        self.assertNotIn("--mtp", got)

    def test_one_gpu_config_equals_the_qwen4_servers_command_line(self):
        self.check("strata-qwen4-best-1gpu.json")

    def test_tp_config_equals_the_qwen4_servers_command_line(self):
        self.check("strata-qwen4-best-tp.json")

    def test_a_named_pack_that_is_missing_refuses_instead_of_switching_drafter(self):
        cfg = json.loads((FIX / "strata-qwen4-best-1gpu.json").read_text(encoding="utf-8"))
        cfg["dflash2"]["pack"] = "/nonexistent/pack.pack"
        with self.assertRaises(RuntimeError) as ctx:
            resolve(cfg)
        self.assertIn("refusing to start on another drafter", str(ctx.exception))

    def test_a_named_pack_without_a_drafting_key_still_starts_dflash2(self):
        cfg = json.loads((FIX / "strata-qwen4-best-1gpu.json").read_text(encoding="utf-8"))
        cfg.pop("drafting")
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp) / "p.pack"
            with pack.open("wb") as f:
                f.truncate(2 << 20)
            cfg["dflash2"]["pack"] = str(pack)
            got = resolve(cfg)
        self.assertIn("--draft", got)
        self.assertNotIn("--mtp", got)

    def test_choosing_the_mtp_explicitly_is_not_refused(self):
        cfg = json.loads((FIX / "strata-qwen4-best-1gpu.json").read_text(encoding="utf-8"))
        cfg["drafting"] = "mtp"
        cfg["dflash2"]["pack"] = "/nonexistent/pack.pack"
        self.assertNotIn("--draft", resolve(cfg))


class FlashNextLaunch(unittest.TestCase):
    def test_flash_next_command_lines_are_byte_identical_to_before(self):
        names = sorted(p.name for p in (FIX / "flashnext").glob("*.json"))
        self.assertEqual(names, sorted(EXPECTED["flashnext_before"]))
        for name in names:
            cfg = json.loads((FIX / "flashnext" / name).read_text(encoding="utf-8"))
            self.assertEqual(resolve(cfg), EXPECTED["flashnext_before"][name], name)


if __name__ == "__main__":
    unittest.main()
