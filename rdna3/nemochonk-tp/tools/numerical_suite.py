#!/usr/bin/env python3
"""Reusable teacher-forced numerical regression suite for NemoChonk TP2.

Compares a candidate binary against a saved reference binary on identical token
positions, with optional reference-repeat noise measurement, greedy token
continuations and same-seed sampling continuations.

Requires numpy (the server's .venv has it). Captures are written under
--workdir, which should be on a large tmpfs such as /tmp.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time

import numpy as np

ROCM_LD = os.environ.get("LD_LIBRARY_PATH", "/opt/rocm/lib")


def prompt_set():
    english = (
        "A modern inference engine is a layered system whose job is to turn token ids into "
        "probability distributions quickly and without changing the language model's math. "
        "At the bottom sit dense projections, routed experts and recurrent or sparse attention "
        "layers; above them sit KV cache management, batching, scheduling and sampling. "
        "Performance engineers study memory traffic, matrix-unit utilization, launch latency "
        "and synchronization between devices. A tensor-parallel deployment shards weights so "
        "that each accelerator owns part of every large matrix, then combines partial sums with "
        "all-reduce. Numerical validation matters because alternate summation orders, fused "
        "multiply-adds and reduced-precision intermediates can shift logits enough to flip a "
        "near-tied token. A good regression suite therefore checks not only top-1 agreement, "
        "but also top-k overlap, KL divergence, calibration, perplexity and long-context "
        "behaviour. Measurements must use identical prompts, positions and sampling settings, "
        "repeat runs to quantify nondeterminism, and separate loading, prefill, decode and "
        "communication costs. The goal is not merely a larger number in a benchmark table, "
        "but a faster system whose predictions remain trustworthy under realistic workloads. "
        "Engineers document every optimization, rejected experiment and hardware limit so the "
        "next person can reproduce the result and reason about the trade-offs without guessing."
    )
    russian = (
        "Современный движок вывода языковой модели должен быстро обрабатывать длинные "
        "последовательности, эффективно использовать видеопамять и сохранять численную "
        "точность распределения вероятностей. Инженер анализирует профили ядер, реальный "
        "трафик памяти, задержки синхронизации и накладные расходы планировщика. При "
        "тензорном параллелизме веса больших матриц разделяются между двумя видеокартами, "
        "а частичные суммы объединяются операцией all-reduce. Кэш ключей и значений растёт "
        "с длиной контекста, поэтому особенно важно контролировать выделение буферов и не "
        "допускать фрагментации видеопамяти. Для проверки корректности недостаточно "
        "сравнить только один жадный токен: нужно измерять расхождение логитов, KL-дивергенцию, "
        "совпадение топ-5 и топ-10, разницу кросс-энтропии и качество генерации при "
        "разных температурах. Повторные запуски одного и того же бинарника показывают "
        "собственный численный шум недетерминированного суммирования. Каждое изменение "
        "следует собирать в Release-сборке для gfx1100, проверять на реальном железе и "
        "фиксировать в истории вместе с точными измерениями и причинами отказов."
    )
    programming = (
        "Analyze the following Python code and explain its complexity, edge cases and "
        "possible optimizations. Then give a corrected implementation.\n"
        "```python\n"
        "from dataclasses import dataclass\n\n"
        "def merge_intervals(items):\n"
        "    out = []\n"
        "    for lo, hi in sorted(items):\n"
        "        if not out or lo > out[-1][1]:\n"
        "            out.append([lo, hi])\n"
        "        else:\n"
        "            out[-1][1] = max(out[-1][1], hi)\n"
        "    return out\n\n"
        "@dataclass\n"
        "class Request:\n"
        "    prompt: str\n"
        "    max_tokens: int = 128\n"
        "    temperature: float = 0.8\n\n"
        "def batched(items, size):\n"
        "    if size <= 0:\n"
        "        raise ValueError('size must be positive')\n"
        "    for i in range(0, len(items), size):\n"
        "        yield items[i:i + size]\n\n"
        "def stable_softmax(xs):\n"
        "    m = max(xs)\n"
        "    exps = [math.exp(x - m) for x in xs]\n"
        "    total = sum(exps)\n"
        "    return [e / total for e in exps]\n"
        "```\n"
        "Discuss integer overflow, empty inputs, duplicate intervals, sorting stability, "
        "memory allocation, floating point underflow and how a request scheduler could "
        "group prompts of similar length to improve cache reuse and reduce padding. "
        "Include a short unit test table covering normal, boundary and invalid cases."
    )
    mathematics = (
        "Derive the softmax cross-entropy gradient for logits z in R^V and target class y. "
        "Define p_i = exp(z_i) / sum_j exp(z_j) and L = -log p_y. Show that dL/dz_i = p_i - 1[i=y]. "
        "Then consider a mixed-precision matrix multiplication C = A B where A has shape m by k "
        "and B has shape k by n. Explain how blocking affects arithmetic intensity, why the "
        "roofline bound is min(peak_FLOPs, peak_bytes * arithmetic_intensity), and compute the "
        "intensity for FP32 accumulate with BF16 inputs and INT8 inputs. Suppose a 24 GiB GPU "
        "must hold W bytes of weights plus K bytes of KV cache and S bytes of scratch. Write "
        "the inequality W + K + S <= capacity, using a safety margin delta. Solve for the "
        "largest integer number of spilled experts per layer when each expert blob has size E "
        "and there are L layers. Finally discuss numerical stability of log-sum-exp, the "
        "variance of Monte Carlo KL estimates, and why summation order changes floating point "
        "results. Give formulas for top-k overlap, symmetric KL divergence and perplexity."
    )
    structured = "\n".join(
        ["Structured telemetry records in JSON and CSV follow. Summarize anomalies and compute totals."]
        + ["Sensor table (CSV):", "id,node,power_w,temp_c,status"]
        + [f"{i},gpu-{i % 4},{(i * 37) % 310 + 20},{(i * 13) % 45 + 35},{'active' if i % 7 else 'retired'}" for i in range(24)]
        + ["Configuration JSON:"]
        + ["{"]
        + [f'  "shard_{i:02d}": {{"rank": {i % 2}, "experts": {256}, "context": {8192 + i * 32}, "flags": ["tp2", "ep2", "resident"]}},' for i in range(12)]
        + ['  "schema": "nemochonk-validation-v1"']
        + ["}"]
    )
    long_prompt = (
        "Retrieve the final highlighted word from this list of sensor readings. "
        + " ".join(
            f"Record {i}: component {i * 17} has value {i * 31} and status active."
            for i in range(260)
        )
        + " The final highlighted word is AMBER. Reply only with the highlighted word."
    )
    return [
        ("english", english, 256),
        ("russian", russian, 256),
        ("programming", programming, 256),
        ("mathematics", mathematics, 256),
        ("structured", structured, 256),
        ("long_context_amber", long_prompt, 4096),
    ]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def base_env(force_wy=True, det=False, chunk=128, extra_env=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_NC_")}
    env.setdefault("LD_LIBRARY_PATH", ROCM_LD)
    env.update(
        HIP_VISIBLE_DEVICES="0,1",
        GPU_MAX_HW_QUEUES="8",
        STRATA_NO_ARENA_THP="1",
        STRATA_NC_DENSE_Q8="1",
        STRATA_NC_DENSE_Q4="1",
        STRATA_NC_PROGRESS="0",
        STRATA_NC_ENABLE_SPILL_STATS="0",
        STRATA_NC_Q4_WMMA_DECODE="0",
        STRATA_NC_TP_SPILL="0",
        STRATA_NC_TP_SPILL_STAGE="20",
        STRATA_NC_TP_PHASE_RESIDENT="0",
        STRATA_NC_DETERMINISTIC_VALIDATE="1" if det else "0",
    )
    if force_wy:
        env["STRATA_NC_GDP_WY_MIN_T"] = str(chunk)
        env["STRATA_NC_GDP_SCAN"] = "0"
    if extra_env:
        env.update(extra_env)
    return env


def common_args(model, chunk=128):
    return [
        "--model", str(model), "--gpus", "2", "--tp", "2", "--ctx", "8192", "--chunk", str(chunk),
        "--mtp", "0", "--cuda-graph", "0", "--cpu-threads", "32", "--kv", "bf16",
        "--reasoning", "low", "--temp", "0",
    ]


def run_teacher(binary, model, prompts, workdir, tag, force_wy=True, det=False, chunk=128, timeout=1800,
                extra_env=None):
    pfile = workdir / f"prompts_{tag}.txt"
    with open(pfile, "w", encoding="utf-8") as f:
        f.write("# Per-line prefix directives select prefill length before teacher forcing.\n")
        for label, text, prefix in prompts:
            f.write(f"@prefix {prefix}\n")
            f.write(text.replace("\n", " ") + "\n")
    cap = workdir / f"{tag}.logits"
    env = base_env(force_wy, det, chunk, extra_env)
    env["STRATA_NC_ENABLE_LOGIT_CAPTURE"] = "1"
    env["STRATA_NC_LOGIT_CAPTURE_PATH"] = str(cap)
    cmd = [str(binary)] + common_args(model, chunk) + ["--teacher-force-file", str(pfile)]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(Path(binary).resolve().parent), env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          errors="replace", timeout=timeout)
    wall = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"teacher run {tag} failed rc={proc.returncode}\n{proc.stderr[-3000:]}")
    seqs = {}
    for line in proc.stdout.splitlines():
        if line.startswith("PROMPT "):
            parts = line.split()
            idx = int(parts[1]); n = int(parts[2])
            ids = [int(x) for x in parts[3:]]
            if len(ids) != n:
                raise RuntimeError(f"bad PROMPT line count {tag}: {n} vs {len(ids)}")
            seqs[idx] = ids
    if len(seqs) != len(prompts):
        raise RuntimeError(f"{tag}: got {len(seqs)} prompts, expected {len(prompts)}")
    total_line = [l for l in proc.stdout.splitlines() if l.startswith("TOTAL ")]
    total_pos = int(total_line[-1].split()[1]) if total_line else -1
    forced_info = [l for l in proc.stderr.splitlines() if l.startswith("[teacher]")]
    print(f"[teacher {tag}] wall={wall:.1f}s positions={total_pos} capture={cap.stat().st_size/1e6:.1f} MB", flush=True)
    return {"cap": cap, "seqs": seqs, "stdout": proc.stdout, "stderr": proc.stderr, "wall": wall,
            "total_pos": total_pos, "forced_info": forced_info}


def read_record(f):
    hdr = f.read(20)
    if not hdr:
        return None
    if len(hdr) != 20:
        raise ValueError("truncated capture header")
    step, rank, lv, pos, chunk = struct.unpack("<5I", hdr)
    raw = f.read(lv * 4)
    if len(raw) != lv * 4:
        raise ValueError(f"truncated capture body at step {step} rank {rank}")
    return step, rank, lv, pos, chunk, np.frombuffer(raw, dtype="<f4")


def parse_capture_records(path):
    """Yield (record_index_in_steps, pos, chunk, merged_float32[vocab])."""
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"NCLOGIT1":
            raise ValueError(f"{path}: bad magic {magic!r}")
        while True:
            recs = []
            for _ in range(2):
                r = read_record(f)
                if r is None:
                    break
                recs.append(r)
            if not recs:
                return
            if len(recs) != 2:
                raise ValueError(f"{path}: unpaired rank record")
            # Rank records are emitted in rank order for one logical step.
            (s0, r0, lv0, p0, c0, a0), (s1, r1, lv1, p1, c1, a1) = recs
            if r0 != 0 or r1 != 1 or s0 != s1 or p0 != p1 or c0 != c1:
                raise ValueError(f"{path}: misordered shards {s0}/{s1} {r0}/{r1} {p0}/{p1}")
            yield s0, p0, c0, np.concatenate([a0, a1])


def expected_positions(teacher, prompts):
    exp = []
    for idx, (label, _text, prefix) in enumerate(prompts):
        ids = teacher["seqs"][idx]
        start = min(prefix, len(ids) - 1) if prefix > 0 else 0
        for i in range(start, len(ids) - 1):
            exp.append((idx, i, ids[i + 1]))
    return exp


def compare_captures(a_res, b_res, prompts, out_prefix):
    exp = expected_positions(a_res, prompts)
    if a_res["total_pos"] != b_res["total_pos"] or len(exp) != a_res["total_pos"]:
        raise ValueError(f"position count mismatch expected={len(exp)} a={a_res['total_pos']} b={b_res['total_pos']}")
    metrics = []
    per_prompt = {}
    steps = 0
    top1_disagreements = 0
    first_top1_divergence = None
    worst_kl = None
    for (sa, pa, ca, va), (sb, pb, cb, vb), (pidx, pos, target) in zip(
            parse_capture_records(a_res["cap"]), parse_capture_records(b_res["cap"]), exp):
        if (pa, ca) != (pos, 1) or (pb, cb) != (pos, 1):
            raise ValueError(f"metadata mismatch expected pos={pos} chunk=1, got A({pa},{ca}) B({pb},{cb})")
        if va.shape != vb.shape:
            raise ValueError(f"vocab size mismatch {va.shape} vs {vb.shape}")
        a = va.astype(np.float64)
        b = vb.astype(np.float64)
        d = a - b
        ad = np.abs(d)
        max_abs = float(ad.max())
        mean_abs = float(ad.mean())
        p95_abs = float(np.percentile(ad, 95))
        p99_abs = float(np.percentile(ad, 99))
        denom = np.abs(a) + 1.0e-6
        rel = ad / denom
        mean_rel = float(rel.mean())
        p99_rel = float(np.percentile(rel, 99))
        amax = float(a.max())
        bmax = float(b.max())
        la = a - amax - math.log(float(np.exp(a - amax).sum()))
        lb = b - bmax - math.log(float(np.exp(b - bmax).sum()))
        pa_ = np.exp(la); pb_ = np.exp(lb)
        kl_ab = float(max(0.0, np.sum(pa_ * (la - lb))))
        kl_ba = float(max(0.0, np.sum(pb_ * (lb - la))))
        topa1 = int(np.argmax(a)); topb1 = int(np.argmax(b))
        ta10 = np.argpartition(a, -10)[-10:]
        tb10 = np.argpartition(b, -10)[-10:]
        ta5 = ta10[np.argsort(-a[ta10])[:5]]
        tb5 = tb10[np.argsort(-b[tb10])[:5]]
        top5 = len(set(ta5.tolist()) & set(tb5.tolist())) / 5.0
        top10 = len(set(ta10.tolist()) & set(tb10.tolist())) / 10.0
        ce_a = float(-la[target]); ce_b = float(-lb[target])
        m = {
            "prompt": pidx, "pos": pos, "target": int(target),
            "max_abs": max_abs, "mean_abs": mean_abs, "p95_abs": p95_abs, "p99_abs": p99_abs,
            "mean_rel": mean_rel, "p99_rel": p99_rel,
            "kl_ab": kl_ab, "kl_ba": kl_ba, "kl_sym": kl_ab + kl_ba,
            "top1": int(topa1 == topb1), "top5": top5, "top10": top10,
            "ce_a": ce_a, "ce_b": ce_b, "ce_delta": ce_b - ce_a,
        }
        metrics.append(m)
        per_prompt.setdefault(pidx, []).append(m)
        steps += 1
        if topa1 != topb1:
            top1_disagreements += 1
            if first_top1_divergence is None:
                first_top1_divergence = {
                    "prompt_index": pidx, "prompt": prompts[pidx][0], "pos": pos,
                    "target": int(target), "ref_top1": topa1, "cand_top1": topb1,
                    "kl_sym": float(kl_ab + kl_ba), "max_abs": max_abs,
                }
        if worst_kl is None or (kl_ab + kl_ba) > worst_kl["kl_sym"]:
            worst_kl = {
                "prompt_index": pidx, "prompt": prompts[pidx][0], "pos": pos,
                "kl_sym": float(kl_ab + kl_ba), "kl_ab": kl_ab, "kl_ba": kl_ba,
                "max_abs": max_abs,
            }
    def agg(ms):
        if not ms:
            return {}
        n = len(ms)
        def col(k):
            return np.array([x[k] for x in ms], dtype=np.float64)
        kl_ab = col("kl_ab"); kl_ba = col("kl_ba"); kl_sym = col("kl_sym")
        max_abs = col("max_abs"); mean_abs = col("mean_abs"); mean_rel = col("mean_rel")
        ce_a = col("ce_a"); ce_b = col("ce_b"); ce_d = col("ce_delta")
        perplexity_a = float(math.exp(float(ce_a.mean())))
        perplexity_b = float(math.exp(float(ce_b.mean())))
        return {
            "positions": n,
            "top1_agreement": float(col("top1").mean()),
            "top5_overlap_mean": float(col("top5").mean()),
            "top10_overlap_mean": float(col("top10").mean()),
            "kl_ab_mean": float(kl_ab.mean()), "kl_ab_p95": float(np.percentile(kl_ab, 95)),
            "kl_ab_p99": float(np.percentile(kl_ab, 99)), "kl_ab_max": float(kl_ab.max()),
            "kl_ba_mean": float(kl_ba.mean()), "kl_ba_max": float(kl_ba.max()),
            "kl_sym_mean": float(kl_sym.mean()), "kl_sym_p95": float(np.percentile(kl_sym, 95)),
            "kl_sym_p99": float(np.percentile(kl_sym, 99)), "kl_sym_max": float(kl_sym.max()),
            "abs_mean": float(mean_abs.mean()), "abs_p95": float(np.percentile(mean_abs, 95)),
            "abs_max": float(max_abs.max()), "abs_max_mean": float(max_abs.mean()),
            "rel_mean": float(mean_rel.mean()),
            "ce_a_mean": float(ce_a.mean()), "ce_b_mean": float(ce_b.mean()),
            "ce_delta_mean": float(ce_d.mean()),
            "ce_delta_abs_max": float(np.abs(ce_d).max()),
            "perplexity_a": perplexity_a, "perplexity_b": perplexity_b,
            "perplexity_delta": perplexity_b - perplexity_a,
        }
    result = {
        "total": agg(metrics), "per_prompt": {},
        "top1_disagreements": top1_disagreements,
        "first_top1_divergence": first_top1_divergence,
        "worst_kl_position": worst_kl,
    }
    for pidx, ms in sorted(per_prompt.items()):
        label = prompts[pidx][0]
        result["per_prompt"][label] = agg(ms)
    return result


def run_generate(binary, model, prompt_file, tag, workdir, temp, top_p, seed, gen_n,
                 force_wy=True, det=False, chunk=128, timeout=1800, extra_env=None):
    env = base_env(force_wy, det, chunk, extra_env)
    cmd = [str(binary)] + common_args(model, chunk) + [
        "--batch-generate-file", str(prompt_file), "--gen", str(gen_n),
        "--temp", str(temp), "--top-p", str(top_p), "--min-p", "0.005", "--seed", str(seed),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(Path(binary).resolve().parent), env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          errors="replace", timeout=timeout)
    wall = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"generate {tag} failed rc={proc.returncode}\n{proc.stderr[-3000:]}")
    gens = {}
    for line in proc.stdout.splitlines():
        if line.startswith("GEN "):
            parts = line.split()
            idx = int(parts[1]); n = int(parts[2])
            ids = [int(x) for x in parts[3:]]
            if len(ids) != n:
                raise RuntimeError(f"bad GEN line {tag}")
            gens[idx] = ids
    print(f"[generate {tag}] wall={wall:.2f}s sequences={len(gens)}", flush=True)
    return gens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--no-force-wy", action="store_true")
    ap.add_argument("--det", action="store_true")
    ap.add_argument("--skip-candidate-repeat", action="store_true")
    ap.add_argument("--reference-repeat", action="store_true", default=True)
    ap.add_argument("--no-reference-repeat", dest="reference_repeat", action="store_false")
    ap.add_argument("--skip-generation", action="store_true")
    ap.add_argument("--keep-captures", action="store_true")
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="extra environment for both binaries (repeatable)")
    ap.add_argument("--extra-reference-repeats", type=int, default=0)
    ap.add_argument("--reference-env", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--candidate-env", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    def parse_env(items):
        out = {}
        for item in items:
            if "=" not in item:
                ap.error(f"env expects KEY=VALUE, got {item!r}")
            k, v = item.split("=", 1)
            out[k] = v
        return out
    extra_env = parse_env(args.env)
    ref_env = dict(extra_env)
    ref_env.update(parse_env(args.reference_env))
    cand_env = dict(extra_env)
    cand_env.update(parse_env(args.candidate_env))
    prompts = prompt_set()
    for key in ("workdir", "reference", "candidate", "model"):
        setattr(args, key, getattr(args, key).resolve())
    args.workdir.mkdir(parents=True, exist_ok=False)
    force_wy = not args.no_force_wy
    report = {
        "reference": str(args.reference), "candidate": str(args.candidate),
        "reference_sha256": sha256(args.reference), "candidate_sha256": sha256(args.candidate),
        "model": str(args.model), "force_wy": force_wy, "det": args.det, "chunk": args.chunk,
        "extra_env": extra_env,
        "prompts": [{"label": l, "prefix": p} for l, _t, p in prompts],
    }
    ref = run_teacher(args.reference, args.model, prompts, args.workdir, "reference", force_wy, args.det, args.chunk, extra_env=ref_env)
    copy_candidate = args.reference if (args.skip_candidate_repeat and args.candidate.resolve() == args.reference.resolve()) else args.candidate
    cand = run_teacher(copy_candidate, args.model, prompts, args.workdir, "candidate", force_wy, args.det, args.chunk, extra_env=cand_env)
    report["reference_positions"] = ref["total_pos"]
    report["candidate_positions"] = cand["total_pos"]
    report["candidate_vs_reference"] = compare_captures(ref, cand, prompts, "cand_ref")
    if args.reference_repeat:
        ref2 = run_teacher(args.reference, args.model, prompts, args.workdir, "reference_repeat", force_wy, args.det, args.chunk, extra_env=ref_env)
        report["reference_repeat_vs_reference"] = compare_captures(ref, ref2, prompts, "ref_repeat")
        extra_refs = []
        for ri in range(args.extra_reference_repeats):
            rr = run_teacher(args.reference, args.model, prompts, args.workdir,
                             f"reference_repeat{ri + 2}", force_wy, args.det, args.chunk, extra_env=ref_env)
            extra_refs.append(compare_captures(ref, rr, prompts, f"ref_repeat{ri + 2}"))
        if extra_refs:
            report["extra_reference_repeats_vs_reference"] = extra_refs
    if not args.skip_generation:
        gen_file = args.workdir / "generation_prompts.txt"
        with open(gen_file, "w", encoding="utf-8") as f:
            for _label, text, _prefix in prompts:
                f.write(text.replace("\n", " ") + "\n")
        gen_report = {}
        modes = [
            ("greedy", 0.0, 1.0, 42, args.gen_tokens),
            ("sample_t08_p095_s42", 0.8, 0.95, 42, min(32, args.gen_tokens)),
            ("sample_t10_p100_s123", 1.0, 1.0, 123, min(24, args.gen_tokens)),
        ]
        for name, temp, top_p, seed, ntok in modes:
            rag = run_generate(args.reference, args.model, gen_file, f"ref_{name}", args.workdir,
                               temp, top_p, seed, ntok, force_wy, args.det, args.chunk, extra_env=ref_env)
            cag = run_generate(args.candidate, args.model, gen_file, f"cand_{name}", args.workdir,
                               temp, top_p, seed, ntok, force_wy, args.det, args.chunk, extra_env=cand_env)
            per = {}
            exact = 0
            total_tokens = 0
            matched_tokens = 0
            for idx in sorted(set(rag) | set(cag)):
                a = rag.get(idx, []); b = cag.get(idx, [])
                label = prompts[idx][0] if idx < len(prompts) else str(idx)
                eq = sum(1 for x, y in zip(a, b) if x == y)
                total_tokens += max(len(a), len(b))
                matched_tokens += eq
                if a == b:
                    exact += 1
                first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
                per[label] = {"reference_len": len(a), "candidate_len": len(b), "exact": a == b,
                              "token_agreement": eq / max(1, max(len(a), len(b))),
                              "first_mismatch": first,
                              "reference": a, "candidate": b}
            gen_report[name] = {
                "temperature": temp, "top_p": top_p, "seed": seed, "gen_tokens": ntok,
                "sequences": len(per), "exact_sequences": exact,
                "token_agreement": matched_tokens / max(1, total_tokens),
                "per_prompt": per,
            }
        report["generation"] = gen_report
    report_path = args.report or (args.workdir / "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({
        "report": str(report_path),
        "positions": report["candidate_vs_reference"]["total"]["positions"],
        "cand_vs_ref": report["candidate_vs_reference"]["total"],
        "ref_repeat": report.get("reference_repeat_vs_reference", {}).get("total"),
        "generation": {k: {"exact_sequences": v["exact_sequences"], "token_agreement": v["token_agreement"]}
                       for k, v in report.get("generation", {}).items()},
    }, indent=2))
    if not args.keep_captures:
        for p in args.workdir.glob("*.logits"):
            try:
                p.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    main()
