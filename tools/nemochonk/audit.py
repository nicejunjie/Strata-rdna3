#!/usr/bin/env python3
"""NemoChonk MXFP4_MOE artifact audit and layer-schedule extractor.

This is the executable architecture contract for the native `nemochonk` backend:
it parses both GGUF shards through Strata's own reader, checks every expected
tensor's name/shape/dtype, derives the mixed recurrent/attention and
dense/MoE/none layer schedule from metadata, and verifies shard extents.

Usage:
    python tools/nemochonk/audit.py /path/to/MXFP4_MOE [--json]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from gguf_reader import GGUFFile, TensorInfo  # noqa: E402

ARCH = "nemochonk"
INT_KEYS = (
    "block_count",
    "embedding_length",
    "attention.key_length",
    "attention.value_length",
    "attention.head_count",
    "attention.indexer.head_count",
    "attention.indexer.key_length",
    "attention.indexer.top_k",
    "expert_count",
    "expert_used_count",
    "expert_shared_count",
    "moe_latent_size",
    "ssm.conv_kernel",
    "ssm.group_count",
    "ssm.state_size",
    "ssm.time_step_rank",
    "ssm.inner_size",
    "hyper_connection.count",
    "vocab_size",
)


def _vec(n: int) -> list[int]:
    return [n, 1, 1, 1]


def _mat(a: int, b: int) -> list[int]:
    return [a, b, 1, 1]


def _cube(a: int, b: int, c: int) -> list[int]:
    return [a, b, c, 1]


def classify(meta: dict[str, Any]) -> list[dict[str, Any]]:
    n = int(meta[f"{ARCH}.block_count"])
    head_kv = [int(v) for v in meta[f"{ARCH}.attention.head_count_kv"]]
    ffn = [int(v) for v in meta[f"{ARCH}.feed_forward_length"]]
    expert_ffn = [int(v) for v in meta[f"{ARCH}.expert_feed_forward_length"]]
    if not (len(head_kv) == len(ffn) == len(expert_ffn) == n):
        raise ValueError("per-layer metadata arrays do not match block_count")
    layers = []
    for il in range(n):
        if head_kv[il] == 0:
            attn = "recurrent"
        elif head_kv[il] == 1:
            attn = "attention"
        else:
            raise ValueError(f"layer {il}: unexpected attention.head_count_kv={head_kv[il]}")
        if expert_ffn[il] > 0 and ffn[il] != 0:
            raise ValueError(f"layer {il}: both dense FFN and MoE experts are present")
        if expert_ffn[il] > 0:
            ffn_kind = "moe"
        elif ffn[il] > 0:
            ffn_kind = "dense"
        else:
            ffn_kind = "none"
        layers.append({"layer": il, "attention": attn, "ffn": ffn_kind,
                       "feed_forward": ffn[il], "expert_feed_forward": expert_ffn[il]})
    return layers


def expected_tensors(meta: dict[str, Any], layer: dict[str, Any]) -> dict[str, tuple[list[int], str]]:
    p = ARCH + "."
    E = int(meta[p + "embedding_length"])
    H = int(meta[p + "attention.head_count"])
    D = int(meta[p + "attention.key_length"])
    n_expert = int(meta[p + "expert_count"])
    shared = int(meta[p + "expert_shared_count"])
    latent = int(meta[p + "moe_latent_size"])
    h = int(meta[p + "ssm.group_count"])
    d = int(meta[p + "ssm.state_size"])
    r = 3  # fixed by llama.cpp's NemoChonk model contract (ssm_householder_count)
    inner = int(meta[p + "ssm.inner_size"])
    v = inner // h
    conv = int(meta[p + "ssm.conv_kernel"])
    ih = int(meta[p + "attention.indexer.head_count"])
    idim = int(meta[p + "attention.indexer.key_length"])
    out: dict[str, tuple[list[int], str]] = {}

    def add(name: str, shape: list[int], dtype: str) -> None:
        out[f"blk.{layer['layer']}.{name}"] = (shape, dtype)

    # Hyper-connection prefix and mixer input norm are present on every layer.
    add("attn_norm.weight", _vec(E), "F32")
    add("hc_attn_read.weight", _vec(int(meta[p + "hyper_connection.count"])), "F32")
    add("hc_attn_write.weight", _vec(int(meta[p + "hyper_connection.count"])), "F32")
    add("hc_attn_mix.weight", _mat(int(meta[p + "hyper_connection.count"]), int(meta[p + "hyper_connection.count"])), "F16")
    if layer["attention"] == "recurrent":
        add("attn_q.weight", _mat(E, h * d), "Q8_0")
        add("attn_k.weight", _mat(E, h * d * r), "Q8_0")
        add("attn_v.weight", _mat(E, inner * r), "Q8_0")
        add("attn_output.weight", _mat(inner, E), "Q8_0")
        add("attn_gate.weight", _mat(E, inner), "Q8_0")
        add("ssm_a.weight", _vec(h), "F32")
        add("ssm_alpha.weight", _mat(E, h), "Q8_0")
        add("ssm_beta.weight", _mat(E, h * r), "Q8_0")
        add("ssm_conv1d.weight", _mat(conv, h * (d + r * (d + v))), "F32")
        add("ssm_dt.bias", _vec(h), "F32")
        add("ssm_norm.weight", _vec(inner), "F32")
    else:
        add("attn_q.weight", _mat(E, H * D), "Q8_0")
        add("attn_k.weight", _mat(E, D), "Q8_0")
        add("attn_v.weight", _mat(E, D), "Q8_0")
        add("attn_output.weight", _mat(H * D, E), "Q8_0")
        add("indexer.attn_k.weight", _mat(E, idim), "Q8_0")
        add("indexer.attn_q_b.weight", _mat(E, idim * ih), "Q8_0")
        add("indexer.proj.weight", _mat(E, ih), "Q8_0")
        add("indexer.k_norm.weight", _vec(idim), "F32")
        add("indexer.k_norm.bias", _vec(idim), "F32")
        add("indexer.q_norm.weight", _vec(E), "F32")
        add("indexer.q_norm.bias", _vec(E), "F32")

    ffn_kind = layer["ffn"]
    if ffn_kind != "none":
        add("ffn_norm.weight", _vec(E), "F32")
        add("hc_ffn_read.weight", _vec(int(meta[p + "hyper_connection.count"])), "F32")
        add("hc_ffn_write.weight", _vec(int(meta[p + "hyper_connection.count"])), "F32")
        add("hc_ffn_mix.weight", _mat(int(meta[p + "hyper_connection.count"]), int(meta[p + "hyper_connection.count"])), "F16")
    if ffn_kind == "dense":
        ff = layer["feed_forward"]
        add("ffn_up.weight", _mat(E, ff), "Q8_0")
        add("ffn_down.weight", _mat(ff, E), "Q8_0")
    elif ffn_kind == "moe":
        ff = layer["expert_feed_forward"]
        if shared != 1:
            raise ValueError(f"expected one shared expert, metadata says {shared}")
        add("hc_moe_read.weight", _vec(int(meta[p + "hyper_connection.count"])), "F32")
        add("ffn_pre_exp_norm.weight", _vec(E), "F32")
        add("ffn_gate_inp.weight", _mat(E, n_expert), "F32")
        add("ffn_latent_down.weight", _mat(E, latent), "Q8_0")
        add("ffn_latent_up.weight", _mat(latent, E), "Q8_0")
        add("ffn_routed_norm.weight", _vec(latent), "F32")
        add("ffn_up_shexp.weight", _mat(E, ff), "Q8_0")
        add("ffn_down_shexp.weight", _mat(ff, E), "Q8_0")
        add("ffn_up_exps.weight", _cube(latent, ff, n_expert), "MXFP4")
        add("ffn_down_exps.weight", _cube(ff, latent, n_expert), "MXFP4")
        add("exp_probs_b.bias", _vec(n_expert), "F32")
    return out


def global_tensors(meta: dict[str, Any]) -> dict[str, tuple[list[int], str]]:
    p = ARCH + "."
    E = int(meta[p + "embedding_length"])
    V = int(meta[p + "vocab_size"])
    hc = int(meta[p + "hyper_connection.count"])
    return {
        "token_embd.weight": (_mat(E, V), "Q8_0"),
        "output.weight": (_mat(E, V), "Q8_0"),
        "output_norm.weight": (_vec(E), "F32"),
        "hc_head_read.weight": (_vec(hc), "F32"),
    }


def audit(path: pathlib.Path) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    files = sorted(path.glob("*.gguf")) if path.is_dir() else [path]
    if not files:
        return {}, [f"no GGUF files at {path}"]
    if len(files) != 2:
        errors.append(f"expected 2 shards for MXFP4_MOE, found {len(files)}")
    readers = []
    tensors: dict[str, tuple[pathlib.Path, TensorInfo]] = {}
    for f in files:
        try:
            g = GGUFFile(f)
        except Exception as e:  # noqa: BLE001 - report parse failure as audit failure
            errors.append(f"{f.name}: {e}")
            continue
        readers.append((f, g))
        for t in g.tensors:
            if t.name in tensors:
                errors.append(f"duplicate tensor across shards: {t.name}")
            tensors[t.name] = (f, t)
    if not readers:
        return {}, errors
    first = readers[0][1]
    meta = first.metadata
    if meta.get("general.architecture") != ARCH:
        errors.append(f"general.architecture={meta.get('general.architecture')!r}, need {ARCH!r}")
        return {}, errors
    p = ARCH + "."
    for k in INT_KEYS:
        if (p + k) not in meta:
            errors.append(f"missing metadata {p + k}")
    if errors:
        return {}, errors
    expected = dict(global_tensors(meta))
    layers = classify(meta)
    for layer in layers:
        expected.update(expected_tensors(meta, layer))
    for name, (shape, dtype) in expected.items():
        if name not in tensors:
            errors.append(f"missing tensor {name} (expected shape={shape} type={dtype})")
            continue
        _, t = tensors[name]
        if t.shape != shape:
            errors.append(f"{name}: shape {t.shape}, expected {shape}")
        if t.type_name != dtype:
            errors.append(f"{name}: type {t.type_name}, expected {dtype}")
    for name in sorted(set(tensors) - set(expected)):
        errors.append(f"unexpected tensor {name}")

    # Every layer occupies its expected tensor count and offset range fits its shard.
    for f, g in readers:
        if f.stat().st_size < g.data_start:
            errors.append(f"{f.name}: file shorter than header data start")
            continue
        ends = []
        for t in g.tensors:
            b = t.expected_bytes()
            if b is None:
                errors.append(f"{f.name}:{t.name}: unsupported type {t.type_name}")
                continue
            ends.append((t.offset + b, t.name))
        if ends:
            end, name = max(ends)
            available = f.stat().st_size - g.data_start
            if end > available:
                errors.append(f"{f.name}:{name}: extends past EOF ({end} > {available})")

    by_type: dict[str, int] = {}
    for _, t in tensors.values():
        by_type[t.type_name] = by_type.get(t.type_name, 0) + (t.expected_bytes() or 0)
    split_total = meta.get("split.tensors.count")
    if split_total is not None and int(split_total) != len(tensors):
        errors.append(f"split.tensors.count={split_total}, parsed {len(tensors)} tensors")
    summary = {
        "architecture": ARCH,
        "files": [{"name": f.name, "bytes": f.stat().st_size,
                   "tensors": len(g.tensors), "data_start": g.data_start} for f, g in readers],
        "tensor_count": len(tensors),
        "expected_tensor_count": len(expected),
        "metadata": {k: v for k, v in meta.items() if not (isinstance(v, list) and len(v) > 16)},
        "layers": layers,
        "schedule": {
            "attention": {k: [x["layer"] for x in layers if x["attention"] == k] for k in ("recurrent", "attention")},
            "ffn": {k: [x["layer"] for x in layers if x["ffn"] == k] for k in ("moe", "dense", "none")},
        },
        "weight_bytes_by_type": {k: v for k, v in sorted(by_type.items(), key=lambda kv: -kv[1])},
        "weight_bytes": sum(by_type.values()),
        "errors": errors,
    }
    return summary, errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=pathlib.Path, help="MXFP4_MOE directory containing both GGUF shards")
    ap.add_argument("--json", action="store_true", help="print machine-readable summary")
    args = ap.parse_args()
    summary, errors = audit(args.model)
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        if not summary:
            print("AUDIT FAILED", file=sys.stderr)
            for e in errors:
                print(f"  ERROR {e}", file=sys.stderr)
            return 1
        print(f"architecture: {summary['architecture']}")
        print(f"shards: {len(summary['files'])}, tensors: {summary['tensor_count']} (expected {summary['expected_tensor_count']})")
        print("layers:")
        for layer in summary["layers"]:
            print(f"  {layer['layer']:2d}  {layer['attention']:9s}  ffn={layer['ffn']:5s}")
        print("schedule:")
        print("  attention layers:", summary["schedule"]["attention"]["attention"])
        print("  recurrent layers:", len(summary["schedule"]["attention"]["recurrent"]))
        print("  MoE layers:", summary["schedule"]["ffn"]["moe"])
        print("  dense FFN layers:", summary["schedule"]["ffn"]["dense"])
        print("  mixer-only layers:", summary["schedule"]["ffn"]["none"])
        print(f"weights: {summary['weight_bytes'] / 2**30:.3f} GiB")
        for k, v in summary["weight_bytes_by_type"].items():
            print(f"  {k:8s} {v / 2**30:8.3f} GiB")
        if errors:
            print(f"AUDIT FAILED: {len(errors)} error(s)", file=sys.stderr)
            for e in errors:
                print(f"  ERROR {e}", file=sys.stderr)
        else:
            print("AUDIT PASSED")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
