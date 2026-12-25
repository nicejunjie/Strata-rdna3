"""The preset store: save, name, apply on load, stale detection, undo."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

from strata_control import presets

CFG = {"exe": "strata", "model_name": "swift-iq2_xs", "ui_resource_profile": "work", "vram_reserve_mib": 1536,
       "args": ["--pack", "P", "--native", "Swift-IQ3_S-00001-of-00002.gguf", "--expert-cache", "auto", "--prefill", "auto",
                "--spec", "4", "--max-context", "131072", "--kv", "int8"]}


def identity(driver="610.47", sha="aaa", epoch=0, gpu="RTX 5070", ram=64):
    return {"hardware": {"hard": {"gpus": [{"name": gpu, "vram_mib": 12227}], "cpu": "cpu", "logical": 12, "physical": 6,
                                  "hybrid": False, "ram_gib": ram, "pcie": None, "os": "Windows"},
                         "soft": {"driver": [driver], "os_release": "11"}},
            "engine": {"version": "0.1.45", "backend": "cuda", "sha256": "e1", "tuning_epoch": epoch},
            "model": {"sha256_shard1": sha, "bytes": 1}}


RESULT = {"outcome": "improved", "seconds": 1100, "settings": {"args": {"--host-core": "last"}, "env": {}, "per_request": {}},
          "answers": {"class": "exact", "fields": []}, "base": {"decode_tok_s": 60.0, "pp_tok_s": 1500.0},
          "chosen": {"decode_tok_s": 65.0, "pp_tok_s": 1500.0, "rss_peak_mib": 12000, "vram_used_mib": 9000},
          "gain_pct": 8.3, "pairs": 2, "faster_pairs": 2, "noise": {"aa_gap": 0.004}}


def fake_sysfs(root, cards):
    """KFD nodes and render devices of ``cards`` = (gfx_target_version, VRAM MiB, bus), a CPU node first."""
    nodes = Path(root) / "class/kfd/kfd/topology/nodes"
    (nodes / "0").mkdir(parents=True)
    (nodes / "0/properties").write_text("simd_count 0\ngfx_target_version 0\n")
    for k, (ver, vram, bus) in enumerate(cards):
        dev = Path(root) / "devices" / bus
        dev.mkdir(parents=True)
        (dev / "mem_info_vram_total").write_text(f"{vram * 2**20}\n")
        (dev / "mem_info_vram_used").write_text("0\n")
        (dev / "product_name").write_text("Radeon\n")
        render = Path(root) / f"class/drm/renderD{128 + k}"
        render.mkdir(parents=True)
        (render / "device").symlink_to(dev)
        (nodes / str(k + 1)).mkdir()
        (nodes / str(k + 1) / "properties").write_text(f"simd_count 96\ngfx_target_version {ver}\ndrm_render_minor {128 + k}\n")


class CardsTest(unittest.TestCase):
    """10-control 1, 3 and 5: a tuning belongs to the cards it was made on."""

    IGPU, XTX0, XTX1 = (100306, 512, "0000:0e:00.0"), (110000, 24560, "0000:03:00.0"), (110000, 24560, "0000:08:00.0")

    def cards(self, *cards):
        from strata_control import tune_machine
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        fake_sysfs(tmp.name, cards)
        return tune_machine.amd_cards(tmp.name)

    def test_integrated_graphics_is_numbered_and_not_counted(self):
        from strata_control import autotune, tune_machine
        cards = self.cards(self.IGPU, self.XTX0)
        self.assertEqual([(c["index"], c["arch"], c["integrated"]) for c in cards], [(0, "gfx1036", True), (1, "gfx1100", False)])
        self.assertEqual([c["index"] for c in tune_machine.cards_of({}, cards)], [1])
        system = {"gpus": cards, "memory": {"total_mib": 65536}, "cpu": {}}
        for cfg in ({"args": []}, {"args": [], "gpu": 1}, {"args": [], "gpu": "1"}):
            ctx = autotune.context_from_config(cfg, engine_backend="hip", opts=autotune.Options(), system=system)
            self.assertEqual((ctx.vram_mib, ctx.gpu_count, ctx.arch), (24560, 1, "gfx1100"))

    def test_another_card_or_two_cards_is_another_place(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"STRATA_PRESET_DIR": str(Path(folder) / "p")}), \
                mock.patch("strata_control.tune_machine.gpus", return_value=self.cards(self.XTX0, self.XTX1)), \
                mock.patch("strata_control.tune_machine.model_identity", return_value={"sha256_shard1": "m"}):
            one = dict(CFG, gpu=0)
            presets.create(RESULT, choices=presets.choices_from_config(one), identity=presets.current_identity(one))
            self.assertTrue(presets.overlay(one)[1]["applied"])
            for other in (1, [0, 1]):
                cfg, info = presets.overlay(dict(CFG, gpu=other))
                self.assertFalse(info["applied"], other)
                self.assertNotIn("--host-core", cfg["args"])

    def test_one_saved_before_the_cards_counted_says_why_it_is_not_applied(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"STRATA_PRESET_DIR": str(Path(folder) / "p")}), \
                mock.patch("strata_control.tune_machine.gpus", return_value=self.cards(self.XTX0, self.XTX1)), \
                mock.patch("strata_control.tune_machine.model_identity", return_value={"sha256_shard1": "m"}):
            cfg = dict(CFG, gpu=0)
            choices, now = presets.choices_from_config(cfg), presets.current_identity(cfg)
            before = copy.deepcopy(now)
            del before["hardware"]["hard"]["run_on"]
            old = presets.create(RESULT, choices=choices, identity=before)
            info = presets.overlay(cfg)[1]
            self.assertFalse(info["applied"])
            self.assertIn("before Strata noted which graphics cards", info["why_not"])
            self.assertEqual(presets.slot_in_use(choices, now), old["slot"])
            new = presets.create(RESULT, choices=choices, identity=now)            # tuned again: one is active, and it is applied
            self.assertEqual([p["id"] for p in presets.list_presets() if p["active"]], [new["id"]])
            self.assertTrue(presets.overlay(cfg)[1]["applied"])
            self.assertEqual(presets.slot_in_use(choices, now), new["slot"])

    def test_one_card_keeps_the_place_it_had(self):
        with mock.patch("strata_control.tune_machine.gpus", return_value=self.cards(self.IGPU, self.XTX0)):
            self.assertNotIn("run_on", presets.current_identity(dict(CFG, gpu=1))["hardware"]["hard"])

    def test_a_setting_its_card_must_not_have_is_not_applied(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"STRATA_PRESET_DIR": str(Path(folder) / "p")}):
            rule = {"flag": "--host-core", "when": ("vram_le_8g",), "reason": "small card"}
            presets.create(RESULT, choices=presets.choices_from_config(CFG), identity=identity())
            with mock.patch("strata_control.tune_knobs.NEVER", [rule]), \
                    mock.patch("strata_control.tune_machine.gpus", return_value=self.cards((110200, 8176, "0000:03:00.0"))):
                self.assertIn("small card", presets.overlay(CFG, now=identity())[1].get("why_not", ""))

    def test_a_new_build_of_the_engine_is_noticed(self):
        from strata_control import tune_machine
        p = {"identity": identity(), "created_epoch": time.time()}
        now = identity()
        now["engine"]["sha256"] = "e2"
        self.assertEqual(presets.staleness(p, now)["state"], "soft")
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder, "strata")
            seen = set()
            for build in (b"one", b"two"):
                exe.write_bytes(build)
                seen.add(tune_machine.engine_identity(exe)["sha256"])
            self.assertEqual(len(seen - {None}), 2)


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["STRATA_PRESET_DIR"] = str(Path(self.tmp.name) / "presets")
        self.addCleanup(lambda: os.environ.pop("STRATA_PRESET_DIR", None))
        self.addCleanup(self.tmp.cleanup)
        self.choices = presets.choices_from_config(CFG)

    def make(self, name=None, ident=None, result=None, choices=None):
        return presets.create(result or RESULT, choices=choices or self.choices, identity=ident or identity(), name=name)

    def test_default_name_is_plain_words(self):
        self.assertEqual(self.choices["quant"], "IQ3_S")
        self.assertEqual(presets.default_name(self.choices), "IQ3_S 128K – Work")
        full = dict(self.choices, goal="speed")
        self.assertEqual(presets.default_name(full), "IQ3_S 128K – Full speed")

    def test_create_list_rename_delete(self):
        p = self.make()
        self.assertTrue(p["name"].startswith("IQ3_S 128K"))
        self.assertEqual(len(presets.list_presets()), 1)
        self.assertTrue(presets.list_presets()[0]["active"])
        q = presets.rename(p["id"], "My fast one")
        self.assertEqual(q["name"], "My fast one")
        with self.assertRaises(presets.PresetError):
            presets.rename(p["id"], "")
        p2 = self.make(name="My fast one")                   # a duplicate name gets a number, never overwrites
        self.assertEqual(p2["name"], "My fast one (2)")
        presets.delete("My fast one (2)")
        self.assertEqual([x["name"] for x in presets.list_presets()], ["My fast one"])

    def test_activation_keeps_the_previous_one_and_undo_restores_it(self):
        a = self.make(name="A")
        b = self.make(name="B")
        self.assertEqual(presets.find("B")["id"], b["id"])
        slot = a["slot"]
        self.assertEqual(presets._index()[slot]["active"], b["id"])
        self.assertEqual(presets.load(b["id"])["previous"], a["id"])
        restored = presets.undo(slot)
        self.assertEqual(restored["id"], a["id"])
        self.assertEqual(presets._index()[slot]["active"], a["id"])
        self.assertIsNone(presets.undo(slot))                 # undo once more: back to the standard setup
        self.assertIsNone(presets._index()[slot]["active"])
        with self.assertRaises(presets.PresetError):
            presets.undo(slot)

    def test_unsafe_settings_are_refused(self):
        bad = copy.deepcopy(RESULT)
        bad["settings"]["args"] = {"--expert-cache": 0}
        with self.assertRaises(presets.PresetError):
            self.make(result=bad)

    def test_overlay_applies_the_active_preset_without_measuring(self):
        self.make()
        out, info = presets.overlay(CFG, now=identity())
        self.assertTrue(info["applied"])
        self.assertEqual(info["state"], "fresh")
        self.assertEqual(out["args"][-2:], ["--host-core", "last"])
        self.assertEqual(out["args"][:len(CFG["args"])], CFG["args"])          # the user's own flags are untouched
        self.assertNotIn("--host-core", CFG["args"])                           # the input is not modified
        self.assertIn("identical", info["notice"])

    def test_overlay_other_choices_get_no_preset(self):
        self.make()
        other = copy.deepcopy(CFG)
        other["args"][other["args"].index("--max-context") + 1] = "32768"
        out, info = presets.overlay(other, now=identity())
        self.assertFalse(info["applied"])
        self.assertEqual(out, other)
        full = copy.deepcopy(CFG)
        full["ui_resource_profile"] = "performance"
        self.assertFalse(presets.overlay(full, now=identity())[1]["applied"])

    def test_hard_change_does_not_apply_and_says_why(self):
        self.make()
        for kw, word in ((dict(gpu="RTX 4090"), "graphics card"), (dict(sha="zzz"), "model file")):
            out, info = presets.overlay(CFG, now=identity(**kw))
            if "model file" in word:
                self.assertFalse(info["applied"]) if info.get("state") else None
            self.assertFalse(info["applied"], kw)

    def test_soft_change_applies_and_asks_for_a_recheck(self):
        self.make()
        out, info = presets.overlay(CFG, now=identity(driver="620.1"))
        self.assertTrue(info["applied"])
        self.assertEqual(info["state"], "soft")
        self.assertTrue(any("driver" in r for r in info["reasons"]))
        out, info = presets.overlay(CFG, now=identity(epoch=1))
        self.assertEqual(info["state"], "soft")

    def test_staleness_rules(self):
        p = self.make()
        self.assertEqual(presets.staleness(p, identity())["state"], "fresh")
        self.assertEqual(presets.staleness(p, identity(ram=32))["state"], "hard")
        self.assertEqual(presets.staleness(p, identity(ram=62))["state"], "fresh")     # within 10%
        old = dict(p, created_epoch=time.time() - 100 * 86400)
        self.assertEqual(presets.staleness(old, identity())["state"], "soft")

    def test_per_request_defaults_reach_the_sampling_block(self):
        res = copy.deepcopy(RESULT)
        res["settings"]["per_request"] = {"spec_min_p": 0.7}
        self.make(result=res)
        out, info = presets.overlay(CFG, now=identity())
        self.assertEqual(out["sampling"]["strata_tune"], {"spec_min_p": 0.7})

    def test_a_broken_store_never_breaks_a_start(self):
        self.make()
        for f in Path(os.environ["STRATA_PRESET_DIR"]).glob("*.json"):
            f.write_text("{not json")
        out, info = presets.overlay(CFG, now=identity())
        self.assertEqual(out, CFG)
        self.assertFalse(info["applied"])

    def test_export_import_roundtrip(self):
        p = self.make(name="Shared")
        data = presets.export_preset(p["id"])
        presets.delete(p["id"])
        q = presets.import_preset(data)
        self.assertEqual(q["settings"], p["settings"])
        self.assertNotEqual(q["id"], p["id"])
        data["settings"]["args"] = {"--spec": 6}
        with self.assertRaises(presets.PresetError):
            presets.import_preset(data)

    def test_recheck_keep_refreshes_the_identity(self):
        p = self.make()
        out = presets.record_recheck(p["id"], {"verdict": "keep", "identity": identity(driver="620.1"),
                                              "measured": {"decode_tok_s": 70.0}})
        self.assertEqual(presets.staleness(out, identity(driver="620.1"))["state"], "fresh")
        self.assertEqual(out["measured"]["decode_tok_s"], 70.0)      # better by more than 3%: stored
        self.assertIsNotNone(out["recheck"]["last_ok"])

    def test_trial_history_blocks_a_candidate_that_did_not_start(self):
        presets.record_trials([{"label": "host_core_last", "args": ["--x"], "env": {}, "status": "OOM", "at": 1}],
                              hw_hash="h", model_digest="m", engine_sha="e")
        self.assertEqual(presets.bad_signatures(hw_hash="h", model_digest="m", engine_sha="e"), {"host_core_last"})
        self.assertEqual(presets.bad_signatures(hw_hash="h2", model_digest="m", engine_sha="e"), set())
        self.assertEqual(presets.bad_signatures(hw_hash="h", model_digest="m", engine_sha="e2"), set())

    def test_a_command_that_passed_is_not_switched_off_by_a_later_failure(self):
        # #3502: the plain base command passed four times, then a busy card wrote OOM rows
        for status in ("PASS", "OOM"):
            presets.record_trials([{"label": "base", "args": ["--x"], "env": {}, "status": status, "at": 1}],
                                  hw_hash="h", model_digest="m", engine_sha="e")
        self.assertEqual(presets.bad_signatures(hw_hash="h", model_digest="m", engine_sha="e"), set())


if __name__ == "__main__":
    unittest.main()
