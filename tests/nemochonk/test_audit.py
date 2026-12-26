"""Fast contract checks for the NemoChonk artifact audit (no 50 GB model needed)."""
from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.nemochonk import audit  # noqa: E402

P = audit.ARCH + "."


def _meta() -> dict:
    head_kv = [0] * 40
    ffn = [0] * 40
    expert_ffn = [0] * 40
    for i in (3, 7, 12, 17, 22, 27, 32, 36):
        head_kv[i] = 1
    for i in (0, 1, 38, 39):
        ffn[i] = 12288
    for i in (3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25,
              27, 28, 29, 30, 32, 33, 34, 36, 37):
        expert_ffn[i] = 4096
    vals = {
        "block_count": 40, "embedding_length": 3072, "attention.key_length": 256,
        "attention.value_length": 256, "attention.head_count": 16,
        "attention.indexer.head_count": 4, "attention.indexer.key_length": 128,
        "attention.indexer.top_k": 2048, "expert_count": 512,
        "expert_used_count": 10, "expert_shared_count": 1, "moe_latent_size": 768,
        "ssm.conv_kernel": 4, "ssm.group_count": 24, "ssm.state_size": 128,
        "ssm.time_step_rank": 24, "ssm.inner_size": 1536, "hyper_connection.count": 3,
        "vocab_size": 262144,
    }
    meta = {P + k: v for k, v in vals.items()}
    meta[P + "attention.head_count_kv"] = head_kv
    meta[P + "feed_forward_length"] = ffn
    meta[P + "expert_feed_forward_length"] = expert_ffn
    return meta


class AuditContract(unittest.TestCase):
    def test_schedule(self):
        layers = audit.classify(_meta())
        self.assertEqual(len(layers), 40)
        self.assertEqual([x["layer"] for x in layers if x["attention"] == "attention"],
                         [3, 7, 12, 17, 22, 27, 32, 36])
        self.assertEqual(sum(x["attention"] == "recurrent" for x in layers), 32)
        self.assertEqual(sum(x["ffn"] == "moe" for x in layers), 28)
        self.assertEqual([x["layer"] for x in layers if x["ffn"] == "dense"], [0, 1, 38, 39])
        self.assertEqual([x["layer"] for x in layers if x["ffn"] == "none"],
                         [2, 6, 11, 16, 21, 26, 31, 35])

    def test_expected_tensor_counts(self):
        meta = _meta()
        layers = audit.classify(meta)
        counts = {}
        for layer in layers:
            exp = audit.expected_tensors(meta, layer)
            counts[(layer["attention"], layer["ffn"])] = len(exp)
        self.assertEqual(counts[("attention", "moe")], 30)
        self.assertEqual(counts[("recurrent", "moe")], 30)
        self.assertEqual(counts[("recurrent", "dense")], 21)
        self.assertEqual(counts[("recurrent", "none")], 15)
        total = len(audit.global_tensors(meta)) + sum(
            len(audit.expected_tensors(meta, layer)) for layer in layers)
        self.assertEqual(total, 1048)

    def test_bad_head_count_rejected(self):
        meta = _meta()
        kv = list(meta[P + "attention.head_count_kv"])
        kv[0] = 2
        meta[P + "attention.head_count_kv"] = kv
        with self.assertRaises(ValueError):
            audit.classify(meta)


if __name__ == "__main__":
    unittest.main()
