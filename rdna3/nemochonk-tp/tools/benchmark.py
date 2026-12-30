#!/usr/bin/env python3
"""Reproducible NemoChonk TP=2 benchmarks on two gfx1100 GPUs.

Subcommands:
  decode   persistent --serve run over six short prompts with optional MTP
  prefill  fresh process run over the 24,287-token Hamburg prompt

The tools directory carries the prompts and hot-expert profile used for the
reported numbers. Models and the optional external MTP head are caller-supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ENGINE = TOOLS.parent / "engine" / "src" / "nemochonk"
PROMPTS = TOOLS / "fixtures" / "krater" / "prompts"
RENDER_SRC = TOOLS / "render_prompt.cpp"
DEFAULT_EPROF = TOOLS / "nemochonk.eprof.mixed"
HAMBURG = PROMPTS / "hamburg_prompt.txt"

DECODE_TASKS = (
    "write_reasoning_1", "write_reasoning_2", "write_new_code",
    "write_edit_a_file", "write_json", "write_prose",
)

DECODE_ENV = {
    "HIP_VISIBLE_DEVICES": "0,1",
    "STRATA_NC_TP_SPILL": "32",
    "STRATA_NC_TP_SPILL_STAGE": "16",
    "STRATA_NC_SPILL_DECODE_RING": "1",
    "STRATA_NC_DRAFT_TP": "3",
    "STRATA_NC_FUSED_AR_VERIFY": "1",
    "STRATA_NC_LOGIT_SCREEN": "1",
    "STRATA_NC_VERIFY_SHORTCUT": "1",
    "STRATA_NC_AR_VECTOR_READ": "1",
    "STRATA_NC_DRAFT_SEG_GRAPH": "1",
    "STRATA_NC_VERIFY_MOE_GRAPH": "1",
    "STRATA_NC_DRAFT_MAPPED_RESULT": "1",
}
DECODE_MTP_ENV = {"STRATA_NC_EAGLE3": "1", "STRATA_NC_VERIFY_DIRECT": "1"}

PREFILL_ENV = {
    "HIP_VISIBLE_DEVICES": "0,1",
    "STRATA_NC_TP_SPILL": "46",
    "STRATA_NC_TP_SPILL_STAGE": "16",
    "STRATA_NC_SPILL_DECODE_RING": "1",
    "STRATA_NC_TP_PHASE_RESIDENT": "1",
    "STRATA_NC_TP_PHASE_POLICY": "krater",
    "STRATA_NC_TP_FAST_RELOAD": "1",
    "STRATA_NC_GPU_PLAN": "1",
    "STRATA_NC_TP_PREFILL_OVERLAP": "1",
}

PP_RE = re.compile(
    r"\[nc\] pp: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\) \| "
    r"tg: (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\)")
TR_RE = re.compile(r"prefill->decode resident:? total_ms=([0-9.]+)")
FATAL = ("device lost", "ring timeout", "gpu reset", "gpu recovery failed",
         "hiperror", "cuda error", "out of memory", "cannot allocate",
         "segmentation fault", "aborted")


def sha256_file(path: Path, chunk=8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(chunk):
            digest.update(data)
    return digest.hexdigest()


def parse_env(items: list[str]) -> dict[str, str]:
    result = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"expected KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        if not key:
            raise ValueError(f"empty environment name in {item!r}")
        result[key] = value
    return result


def profile_arg(value: str) -> str:
    if value in ("off", "auto", "none", "0"):
        return value
    return str(Path(value).resolve())


def check_fatal(log_path: Path) -> None:
    text = log_path.read_text(errors="replace").lower()
    for pattern in FATAL:
        if pattern in text:
            raise RuntimeError(f"engine log contains {pattern!r}: {log_path}")


class ServeClient:
    """Small stdio client for the engine's existing `--serve` protocol."""

    def __init__(self, cmd: list[str], env: dict[str, str], cwd: Path, err_path: Path):
        self.err_path = err_path
        self.log_file = err_path.open("wb")
        self.proc = subprocess.Popen(
            cmd, cwd=str(cwd), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log_file, text=True, bufsize=1)
        self.q: queue.Queue[tuple[str | None, float]] = queue.Queue()
        self.reader = threading.Thread(target=self._read_stdout, daemon=True)
        self.reader.start()
        self.info: dict[str, str] = {}
        deadline = time.perf_counter() + 600
        while time.perf_counter() < deadline:
            try:
                line, _ = self.q.get(timeout=0.5)
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"engine exited before READY rc={self.proc.returncode}; see {err_path}")
                continue
            if line is None:
                raise RuntimeError(f"engine EOF before READY; see {err_path}")
            if line.startswith("INFO "):
                self.info = dict(part.split("=", 1) for part in line[5:].split() if "=" in part)
            if line.startswith("READY "):
                self.ready_line = line
                return
        self.stop()
        raise RuntimeError(f"engine did not become READY; see {err_path}")

    def _read_stdout(self) -> None:
        try:
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                self.q.put((line.rstrip("\r\n"), time.perf_counter()))
        finally:
            self.q.put((None, time.perf_counter()))

    def _wait_line(self, timeout: float) -> tuple[str | None, float]:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            try:
                return self.q.get(timeout=min(0.5, max(0.01, deadline - time.perf_counter())))
            except queue.Empty:
                if self.proc.poll() is not None:
                    return None, time.perf_counter()
        raise TimeoutError("serve response timeout")

    def reset(self, timeout: float = 60) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write("RESET\n")
        self.proc.stdin.flush()
        line, _ = self._wait_line(timeout)
        if line != "OK RESET":
            raise RuntimeError(f"RESET failed: {line!r}")

    def generate(self, ids: list[int], gen: int, temp: float, top_p: float,
                 min_p: float, top_k: int, seed: int, timeout: float = 600) -> dict:
        assert self.proc.stdin is not None
        options = (f"temperature={temp:.9g} top_p={top_p:.9g} min_p={min_p:.9g} "
                   f"top_k={top_k} seed={seed} fresh=1 stats=1")
        self.proc.stdin.write(f"GEN {gen} {options} {','.join(map(str, ids))}\n")
        self.proc.stdin.flush()
        tokens: list[int] = []
        done_line = None
        stats_line = None
        first_received = None
        started = time.perf_counter()
        deadline = started + timeout
        while time.perf_counter() < deadline:
            line, ts = self._wait_line(max(1.0, deadline - time.perf_counter()))
            if line is None:
                raise RuntimeError(f"engine EOF during GEN rc={self.proc.poll()}; see {self.err_path}")
            if line.startswith("T "):
                if first_received is None:
                    first_received = ts
                tokens.append(int(line.split()[1]))
            elif line.startswith("RESUME "):
                raise RuntimeError(f"unexpected prefix reuse: {line}")
            elif line.startswith("ERR "):
                return {"error": line, "tokens": tokens, "started": started,
                        "first_received": first_received, "done": None, "stats": None}
            elif line.startswith("DONE "):
                done_line = line.split()
                if stats_line is not None:
                    break
            elif line.startswith("STATS "):
                stats_line = dict(part.split("=", 1) for part in line[6:].split() if "=" in part)
                if done_line is not None:
                    break
        if done_line is None:
            raise TimeoutError("DONE timeout")
        if stats_line is None:
            line, _ = self._wait_line(5)
            if line and line.startswith("STATS "):
                stats_line = dict(part.split("=", 1) for part in line[6:].split() if "=" in part)
        return {"error": None, "tokens": tokens, "started": started, "first_received": first_received,
                "done": done_line, "stats": stats_line}

    def stop(self, timeout: float = 30) -> None:
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=timeout)
        except Exception:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
        finally:
            try:
                self.log_file.close()
            except Exception:
                pass


def render_inputs(out: Path, model: Path, tasks: tuple[str, ...]) -> tuple[Path, dict[str, list[int]]]:
    renderer = out / "render_prompt"
    subprocess.run([
        os.environ.get("CXX", "g++"), "-O2", "-std=c++17", "-I", str(ENGINE),
        str(RENDER_SRC), "-o", str(renderer)], check=True)
    rendered = {}
    for task in tasks:
        text = subprocess.check_output(
            [str(renderer), str(model), "chat", "low", str(PROMPTS / f"{task}.txt")],
            text=True, timeout=180).strip()
        rendered[task] = [int(token) for token in text.split()]
        if not rendered[task]:
            raise RuntimeError(f"renderer returned no token IDs for {task}")
    return renderer, rendered


def print_report(rows: list[dict], title: str) -> None:
    print(title)
    for name in sorted({row["id"] for row in rows}) + ["total"]:
        chosen = [row for row in rows if name == "total" or row["id"] == name]
        tokens = sum(row["gen_tokens"] - 1 for row in chosen)
        milliseconds = sum(row["engine_decode_ms"] for row in chosen)
        accepted = sum(row["mtp_accepted"] or 0 for row in chosen)
        drafted = sum(row["mtp_drafted"] or 0 for row in chosen)
        rate = tokens * 1000.0 / milliseconds if milliseconds else 0.0
        print(f"{name:20s} {tokens:6d} tok {milliseconds:10.2f} ms {rate:8.2f} tok/s "
              f"accepted={accepted}/{drafted}")


def make_row(task: str, ids: list[int], seed: int, request: dict, response: dict) -> dict:
    done = response.get("done") or []
    stats = response.get("stats") or {}
    tokens = response.get("tokens") or []
    if response.get("error"):
        raise RuntimeError(f"{task} seed {seed}: {response['error']}")
    if not done or not stats or len(tokens) != int(done[1]):
        raise RuntimeError(f"{task} seed {seed}: incomplete response")
    if stats.get("fresh") != "1" or stats.get("reused") != "0":
        raise RuntimeError(f"{task} seed {seed}: request was not fresh")
    finish = done[5]
    if finish not in ("length", "stop") or int(done[1]) <= 0:
        raise RuntimeError(f"{task} seed {seed}: invalid finish {finish!r}")
    gen_tokens = int(done[1])
    accepted = int(done[6]) if len(done) > 6 else None
    drafted = int(done[7]) if len(done) > 7 else None
    if request["mtp"] and gen_tokens > 2 and int(stats.get("mtp_steps", 0)) == 0:
        raise RuntimeError(f"{task} seed {seed}: MTP counters missing")
    tg_ms = float(done[4])
    return {
        "id": task, "seed": seed, "valid": True,
        "request": request, "request_ids_sha256": hashlib.sha256(
            ",".join(map(str, ids)).encode()).hexdigest(),
        "request_ids_count": len(ids), "prompt_tokens": int(done[2]),
        "gen_tokens": gen_tokens, "finished": finish, "tokens": tokens,
        "output_sha256": hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest(),
        "internal_prefill_ms": float(done[3]), "engine_decode_ms": tg_ms,
        "mtp_accepted": accepted, "mtp_drafted": drafted,
        "stats": stats,
    }


def compare_rows(rows: list[dict], path: Path) -> None:
    baseline = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    def key(row: dict) -> tuple:
        return row["request_ids_sha256"], row["request"]["seed"]
    expected = {key(row): row for row in baseline}
    if len(expected) != len(baseline) or set(expected) != {key(row) for row in rows}:
        raise ValueError("reference must contain the same prompt IDs and seeds")
    for row in rows:
        other = expected[key(row)]
        for field in ("valid", "request", "tokens", "finished", "mtp_accepted", "mtp_drafted"):
            if other.get(field) != row.get(field):
                raise ValueError(
                    f"mismatch on {row['id']} seed {row['seed']} field {field}")
    print(f"Matched {len(rows)} responses and acceptance counters")


def cmd_decode(args: argparse.Namespace) -> int:
    binary = Path(args.binary).resolve()
    model = Path(args.model).resolve()
    out = Path(args.out).resolve()
    if not binary.is_file():
        raise ValueError(f"engine binary not found: {binary}")
    if not (model.is_dir() or model.is_file()):
        raise ValueError(f"model not found: {model}")
    mtp = Path(args.mtp_gguf).resolve() if args.mtp_gguf else None
    if mtp is not None and not mtp.is_file():
        raise ValueError(f"MTP head not found: {mtp}")
    tasks = tuple(args.tasks) if args.tasks else DECODE_TASKS
    unknown = [task for task in tasks if task not in DECODE_TASKS]
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("duplicate seed")
    out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("LD_LIBRARY_PATH", "/opt/rocm/lib")
    _, rendered = render_inputs(out, model, tasks)
    overrides = parse_env(args.env)
    env = dict(os.environ)
    env.update(DECODE_ENV)
    if mtp is not None:
        env.update(DECODE_MTP_ENV)
    if args.round_timing:
        env["STRATA_NC_MTP_ROUND_TIMING"] = "1"
    env.update(overrides)
    cmd = [str(binary), "--model", str(model), "--gpus", "2", "--tp", "2",
           "--ctx", str(args.ctx), "--chunk", str(args.chunk), "--kv", "bf16",
           "--profile", args.profile, "--expert-profile", profile_arg(args.expert_profile),
           "--reasoning", "none", "--temp", "0", "--top-p", "1.0", "--min-p", "0.005",
           "--top-k", "0", "--seed", "42", "--cuda-graph", "0",
           "--cpu-threads", str(args.cpu_threads)]
    if mtp is not None:
        cmd += ["--mtp", "1", "--mtp-gguf", str(mtp), "--mtp-depth", "2",
                "--mtp-adaptive", "0", "--mtp-sample", "1"]
    else:
        cmd += ["--mtp", "0"]
    cmd += ["--serve"]
    saved_env = {k: v for k, v in env.items()
                 if k.startswith(("STRATA_", "NCX_", "HIP_"))}
    config = {
        "kind": "decode", "binary": str(binary), "binary_sha256": sha256_file(binary),
        "model": str(model), "mtp_gguf": str(mtp) if mtp else None,
        "expert_profile": profile_arg(args.expert_profile), "args": cmd,
        "tasks": list(tasks), "seeds": args.seeds, "gen": args.gen,
        "warmup_gen": args.warmup_gen, "settings": saved_env,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    rows: list[dict] = []
    client = ServeClient(cmd, env, binary.parent, out / "run.err")
    try:
        for seed in [None, *args.seeds]:
            for index, task in enumerate(tasks):
                if seed is None and index > 0:
                    continue
                request = {"prompt_label": task, "reasoning": "low", "gen": args.gen,
                           "temp": 1.0, "top_p": 0.95, "min_p": 0.005, "top_k": 0,
                           "seed": 41 if seed is None else seed, "mtp": mtp is not None}
                gen = args.warmup_gen if seed is None else args.gen
                if seed is None:
                    request["gen"] = gen
                client.reset()
                response = client.generate(rendered[task], gen, 1.0, 0.95, 0.005, 0, request["seed"])
                if seed is None:
                    if response.get("error") or not response.get("done"):
                        raise RuntimeError(f"warmup failed: {response.get('error') or 'missing DONE'}")
                    continue
                row = make_row(task, rendered[task], seed, request, response)
                rows.append(row)
                with (out / "rows.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            if seed is not None:
                print_report(rows[-len(tasks):], f"seed {seed}")
    finally:
        client.stop()
    check_fatal(out / "run.err")
    print_report(rows, "all measured runs")
    if args.compare:
        ref = Path(args.compare)
        compare_rows(rows, ref if ref.is_file() else ref / "rows.jsonl")
    return 0


def cmd_prefill(args: argparse.Namespace) -> int:
    binary = Path(args.binary).resolve()
    model = Path(args.model).resolve()
    prompt_path = Path(args.prompt).resolve()
    out = Path(args.out).resolve()
    if not binary.is_file():
        raise ValueError(f"engine binary not found: {binary}")
    if not (model.is_dir() or model.is_file()):
        raise ValueError(f"model not found: {model}")
    if not prompt_path.is_file():
        raise ValueError(f"prompt not found: {prompt_path}")
    out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("LD_LIBRARY_PATH", "/opt/rocm/lib")
    overrides = parse_env(args.env)
    env = dict(os.environ)
    env.update(PREFILL_ENV)
    env.update(overrides)
    prompt_text = prompt_path.read_text(encoding="utf-8")
    cmd = [str(binary), "--model", str(model), "--chat", prompt_text,
           "--gen", str(args.gen), "--gpus", "2", "--tp", "2",
           "--ctx", str(args.ctx), "--chunk", str(args.chunk),
           "--mtp", "0", "--cuda-graph", "0", "--cpu-threads", str(args.cpu_threads),
           "--reasoning", "high", "--temp", "0", "--top-p", "1.0",
           "--min-p", "0.005", "--top-k", "0", "--seed", "42", "--kv", "bf16",
           "--expert-profile", profile_arg(args.expert_profile)]
    if args.profile != "none":
        cmd += ["--profile", args.profile]
    config = {
        "kind": "prefill", "binary": str(binary), "binary_sha256": sha256_file(binary),
        "model": str(model), "prompt": str(prompt_path),
        "prompt_sha256": sha256_file(prompt_path), "expect": args.expect,
        "expert_profile": profile_arg(args.expert_profile), "args": cmd,
        "settings": {k: v for k, v in env.items()
                     if k.startswith(("STRATA_", "NCX_", "HIP_"))},
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    started = time.perf_counter()
    result = subprocess.run(cmd, cwd=str(out), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=args.timeout)
    wall = time.perf_counter() - started
    (out / "run.out").write_bytes(result.stdout)
    (out / "run.err").write_bytes(result.stderr)
    err = result.stderr.decode("utf-8", "replace")
    stdout = result.stdout.decode("utf-8", "replace")
    match = PP_RE.search(err)
    transition = TR_RE.search(err)
    answer = stdout.rsplit("[/THINK]", 1)[-1].strip() if "[/THINK]" in stdout else None
    record = {
        "rc": result.returncode, "wall_s": round(wall, 3),
        "prompt_tokens": int(match.group(1)) if match else None,
        "internal_prefill_s": float(match.group(2)) if match else None,
        "prefill_tps": float(match.group(3)) if match else None,
        "tg_tokens": int(match.group(4)) if match else None,
        "tg_s": float(match.group(5)) if match else None,
        "decode_tps": float(match.group(6)) if match else None,
        "transition_ms": float(transition.group(1)) if transition else None,
        "answer": answer, "strict_answer": (answer == args.expect) if args.expect else None,
        "stdout_sha256": hashlib.sha256(result.stdout).hexdigest(),
    }
    (out / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))
    check_fatal(out / "run.err")
    if result.returncode != 0 or match is None:
        return 1
    if args.expect and answer != args.expect:
        return 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    decode = sub.add_parser("decode", help="six-write persistent serve benchmark")
    decode.add_argument("--binary", required=True)
    decode.add_argument("--model", required=True)
    decode.add_argument("--mtp-gguf")
    decode.add_argument("--out", required=True, help="new output directory")
    decode.add_argument("--expert-profile", default=str(DEFAULT_EPROF))
    decode.add_argument("--tasks", nargs="+", choices=DECODE_TASKS)
    decode.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    decode.add_argument("--gen", type=int, default=400)
    decode.add_argument("--warmup-gen", type=int, default=64)
    decode.add_argument("--ctx", type=int, default=8192)
    decode.add_argument("--chunk", type=int, default=192)
    decode.add_argument("--profile", choices=("A", "C"), default="C")
    decode.add_argument("--cpu-threads", type=int, default=32)
    decode.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    decode.add_argument("--round-timing", action="store_true")
    decode.add_argument("--compare", help="reference rows.jsonl or run directory")
    decode.set_defaults(func=cmd_decode)

    prefill = sub.add_parser("prefill", help="fresh-process 24k-token prompt")
    prefill.add_argument("--binary", required=True)
    prefill.add_argument("--model", required=True)
    prefill.add_argument("--out", required=True, help="new output directory")
    prefill.add_argument("--prompt", default=str(HAMBURG))
    prefill.add_argument("--expect")
    prefill.add_argument("--gen", type=int, default=256)
    prefill.add_argument("--ctx", type=int, default=32768)
    prefill.add_argument("--chunk", type=int, default=8192)
    prefill.add_argument("--profile", choices=("A", "C", "none"), default="C")
    prefill.add_argument("--cpu-threads", type=int, default=32)
    prefill.add_argument("--expert-profile", default=str(DEFAULT_EPROF))
    prefill.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    prefill.add_argument("--timeout", type=int, default=600)
    prefill.set_defaults(func=cmd_prefill)

    args = parser.parse_args(argv)
    if args.command == "prefill" and args.prompt == str(HAMBURG) and args.expect is None:
        args.expect = "34236"
    try:
        return args.func(args)
    except (RuntimeError, ValueError, subprocess.CalledProcessError, TimeoutError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
