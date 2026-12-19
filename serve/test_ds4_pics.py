"""serve/test_ds4_pics.py - DeepSeek-V4.1's picture path: the resize plan and the DSI1 file.

The plan is compared against the checkpoint's own formulas (its inference/image_processor.py, quoted below as
`ref_plan`); the engine re-derives the grid from the pixel size it is handed, so a plan that drifts from either
side shows up as a refused request, not as a wrong answer.  The DSI1 writer is checked by reading it back the
way `read_pics` (src/dsv41/ds4_main.cpp) does: magic, count, then int64 position, two int32 sides and the RGB.

Run: .venv/bin/python serve/test_ds4_pics.py
"""
from __future__ import annotations

import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import ds4_pics  # noqa: E402

# the checkpoint's vision_config (deepseek-ai/DeepSeek-V4.1-Flash-1017, config.json)
G = {"num_hidden_layers": 32, "hidden_size": 1024, "num_attention_heads": 16, "intermediate_size": 2816,
     "patch_size": 14, "downsample_ratio": 3, "max_image_tokens": 1024, "min_pixels": 295936, "max_wh_ratio": 0,
     "image_token": 129264}


def ref_plan(width, height, p=14, m=3, max_n=1024, min_pixels=295936, max_wh_ratio=None):
    """image_processor.py's plan_image_grid + safe_resize, verbatim (its torch/PIL parts are not needed here)."""
    if max_wh_ratio is not None and width > height * max_wh_ratio:
        width = height * max_wh_ratio
    if 0 < width * height < min_pixels:
        r = (min_pixels / (width * height)) ** 0.5
        width, height = int(width * r), int(height * r)
    best_width, best_height = math.ceil(width / p) * p, math.ceil(height / p) * p

    def llm_grid(bh, bw):
        return math.ceil((bh // p) / m), math.ceil((bw // p) / m)

    n_h, n_w = llm_grid(best_height, best_width)
    if n_h * (n_w + 1) + 2 > max_n:
        r = height / width
        max_w_float = math.sqrt((max_n - 2) / r + 0.25) - 0.5
        max_h_float = max_w_float * r
        cell = p * m
        if max_w_float < 1.0:
            best_height, best_width = (max_n - 2) // 2 * cell, cell
        elif max_h_float < 1.0:
            best_height, best_width = cell, (max_n - 3) * cell
        else:
            beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
            best_height, best_width = math.floor(height * beta / p) * p, math.floor(width * beta / p) * p
        n_h, n_w = llm_grid(best_height, best_width)
        assert n_h * (n_w + 1) + 2 <= max_n
    return best_width, best_height, n_h * (n_w + 1) + 2


class Plan(unittest.TestCase):
    SIZES = [(672, 672), (1024, 768), (1920, 1080), (3840, 2160), (200, 4000), (4000, 200), (64, 64), (1, 1),
             (1280, 720), (720, 1280), (5000, 5000), (33, 17), (14, 14), (28, 14), (100000, 7)]

    def test_matches_the_checkpoint(self):
        for w, h in self.SIZES:
            with self.subTest(size=(w, h)):
                self.assertEqual(ds4_pics.plan(w, h, G), ref_plan(w, h))

    def test_sides_are_whole_patches_and_span_fits(self):
        for w, h in self.SIZES:
            bw, bh, span = ds4_pics.plan(w, h, G)
            self.assertEqual(bw % G["patch_size"], 0)
            self.assertEqual(bh % G["patch_size"], 0)
            self.assertLessEqual(span, G["max_image_tokens"])
            self.assertGreaterEqual(span, 4)          # at least start, one row, newline, end

    def test_the_672_fixture(self):
        # tools/dsv41/mkimg.py: a 672x672 picture is a 16 x 17 + 2 = 274 span
        self.assertEqual(ds4_pics.plan(672, 672, G), (672, 672, 274))


class Geometry(unittest.TestCase):
    def test_reads_a_pack(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "ds4.txt").write_text(
                "vocab_size 129280\nvision.num_hidden_layers 32\nvision.patch_size 14\n"
                "vision.downsample_ratio 3\nvision.max_image_tokens 1024\nvision.min_pixels 295936\n"
                "image_token_id 129264\nformat gguf\n", encoding="utf-8")
            g = ds4_pics.geometry(d)
            self.assertEqual(g["image_token"], 129264)
            self.assertEqual((g["patch_size"], g["downsample_ratio"], g["max_image_tokens"]), (14, 3, 1024))

    def test_no_tower_is_none(self):
        for missing in (None, "no such folder"):
            self.assertIsNone(ds4_pics.geometry(missing))
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "ds4.txt").write_text("vocab_size 129280\nformat gguf\n", encoding="utf-8")
            self.assertIsNone(ds4_pics.geometry(d))       # a pack without the tower offers no pictures


class Dsi1(unittest.TestCase):
    def read_pics(self, path):
        """read_pics (src/dsv41/ds4_main.cpp): DSI1, int32 count, then int64 start, int32 w, int32 h, RGB."""
        with open(path, "rb") as f:
            assert f.read(4) == b"DSI1", "not a pictures' file"
            n, = struct.unpack("<i", f.read(4))
            out = []
            for _ in range(n):
                start, w, h = struct.unpack("<qii", f.read(16))
                out.append((start, w, h, f.read(w * h * 3)))
            return out, f.read()

    def test_round_trip(self):
        pics = [{"start": 7, "width": 2, "height": 1, "rgb": bytes(range(6))},
                {"start": 300, "width": 1, "height": 3, "rgb": bytes(range(9, 18))}]
        with tempfile.TemporaryDirectory() as d:
            path = ds4_pics.path(Path(d), pics)           # picked before the write, as the server keeps it
            ds4_pics.write(path, pics)
            got, rest = self.read_pics(path)
            self.assertEqual([(s, w, h) for s, w, h, _ in got], [(7, 2, 1), (300, 1, 3)])
            self.assertEqual([b for *_x, b in got], [bytes(range(6)), bytes(range(9, 18))])
            self.assertEqual(rest, b"")                   # nothing past the last picture

    def test_a_picture_sent_twice_keeps_its_own_position(self):
        """positions(): the same dict twice - one tool picture prepared once and met twice in the conversation -
        must not carry the second position twice, or the engine reads both copies at one prompt place."""
        one = {"start": None, "width": 2, "height": 1, "span": 3, "rgb": bytes(6)}
        token, ids = 129264, [1, 129264, 7, 129264, 8]
        pics, out = ds4_pics.positions([one, one], ids, token)
        self.assertEqual([p["start"] for p in pics], [1, 5])     # the second copy sits after the first's span
        self.assertEqual(out.count(token), 6)                    # both spans are in the prompt
        self.assertIsNone(one["start"])                          # the caller's picture is untouched

    def test_prompt_and_images_must_match(self):
        with self.assertRaises(ValueError):
            ds4_pics.positions([{"start": None, "span": 2}], [1, 2, 3], 129264)

    def test_temp_dir_is_one_directory_for_the_process(self):
        # one mkdtemp per server start used to leave an empty directory behind for good
        self.assertEqual(ds4_pics.temp_dir(), ds4_pics.temp_dir())

    def test_a_picture_over_max_pixels_is_refused(self):
        """prepare() refuses before it decodes: Pillow only warns above ~89 MP, so a huge client picture would
        be decoded whole (hundreds of MB) only to be shrunk to the tower's span."""
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "big.png"
            Image.new("RGB", (300, 300), (1, 2, 3)).save(p)
            self.assertTrue(ds4_pics.prepare(str(p), G)["span"] > 0)     # the default cap lets this one through
            g = dict(G, max_pixels=300 * 300 - 1)         # below this picture's pixels
            with self.assertRaises(ValueError) as cm:
                ds4_pics.prepare(str(p), g)
            self.assertIn("too large", str(cm.exception))

    def test_the_engine_accepts_the_sizes(self):
        """VisionTower::encode: both sides a whole number of patches, and the span within max_image_tokens."""
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            for w, h in [(672, 672), (1920, 1080), (200, 4000)]:
                p = Path(d) / f"{w}x{h}.png"
                Image.new("RGB", (w, h), (10, 20, 30)).save(p)
                pic = ds4_pics.prepare(str(p), G)
                P, M = G["patch_size"], G["downsample_ratio"]
                self.assertEqual((pic["width"] % P, pic["height"] % P), (0, 0))
                n_h, n_w = -(-pic["height"] // P // M), -(-pic["width"] // P // M)
                self.assertEqual(pic["span"], n_h * (n_w + 1) + 2)
                self.assertEqual(len(pic["rgb"]), pic["width"] * pic["height"] * 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
