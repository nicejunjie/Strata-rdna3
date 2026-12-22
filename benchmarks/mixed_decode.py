"""Measure one warmed server run. See docs/MIXED_DECODE_BENCHMARK.md."""

import concurrent.futures as cf
import hashlib
import json
import os
import pathlib
import time
import urllib.request

root = pathlib.Path(__file__).resolve().parents[1]
base = "http://127.0.0.1:8999/v1/"
model = json.load(urllib.request.urlopen(base + "models"))["data"][0]["id"]
clock = time.monotonic


def run(i, prompt, limit):
    req = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": limit,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    r = urllib.request.Request(
        base + "chat/completions",
        json.dumps(req).encode(),
        {"Content-Type": "application/json"},
    )
    start = clock()
    first = last = usage = None
    gaps = []
    out = ""
    with urllib.request.urlopen(r, timeout=180) as resp:
        for line in resp:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            item = json.loads(line[5:])
            if item.get("error"):
                raise ValueError(item["error"])
            usage = item.get("usage") or usage
            for c in item.get("choices", []):
                d = c.get("delta", {})
                s = (
                    d.get("content")
                    or d.get("reasoning_content")
                    or d.get("reasoning")
                    or ""
                )
                if s:
                    now = clock()
                    if last and now - last > 0.2:
                        gaps.append(round(now - last, 4))
                    last = now
                    first = first or last
                    out += s
    if not usage or first is None or first == last:
        raise RuntimeError(f"Request {i} needs streamed usage and timed deltas")
    n = usage["completion_tokens"]
    row = {
        "id": i,
        "tin": usage["prompt_tokens"],
        "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "n": n,
        "ttft": round(first - start, 4),
        "tps": round((n - 1) / (last - first), 2),
        "elapsed": round(clock() - start, 4),
        "gaps": gaps,
        "output_sha256": hashlib.sha256(out.encode()).hexdigest(),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }
    print(json.dumps(row), flush=True)
    return n


tasks = [
    "Implement a thread-safe Python LRU cache with expiry and unit tests.",
    "Write a Go HTTP server with graceful shutdown and tests.",
    "Explain how to debug a memory leak in a Python API. Include an example.",
    "Write a Rust CSV parser that handles quoted fields and Unicode.",
    "Implement a concurrent queue in C++ and explain its memory ordering.",
    "Write a PostgreSQL query for monthly retention with a working fixture.",
    "Implement a TypeScript function for stable topological sorting and test it.",
    "Give a Python script that streams large JSONL files and validates each record.",
]


def short(i):
    return run(i, f"Task {i}. " + tasks[i % 8], 512)


def long(size, r):
    p = pathlib.Path(f"{root}/benchmarks/prompts/Qwen4-v2/code/{size}-r{r}.json")
    return run(
        f"L{size}-{r}", f"Case {size}-{r}. " + json.loads(p.read_text())["text"], 64
    )


short(0)
for i in range(1, 9):
    short(i)
with cf.ThreadPoolExecutor(4) as pool:
    for j in range(4):
        t = clock()
        n = sum(pool.map(short, range(20 + 4 * j, 24 + 4 * j)))
        print(
            json.dumps({"group": j, "throughput": round(n / (clock() - t), 2)}),
            flush=True,
        )
    for size in (4096, 16384, 65024, 131072):
        long(size, 0)
    for j in (1, 2):
        job = pool.submit(long, 65024, j)
        time.sleep(0.3)
        short(40 + j)
        job.result()
    if os.environ.get("MIX_LIMIT_PROBES") == "1":
        for cap in (128, 1024):
            p = pathlib.Path(f"{root}/benchmarks/prompts/Qwen4-v2/code/65024-r1.json")
            text = f"Probe {cap}. " + json.loads(p.read_text())["text"]
            job = pool.submit(run, f"probe-long-{cap}", text, 64)
            time.sleep(0.3)
            run(f"probe-short-{cap}", f"Probe {cap}. " + tasks[0], cap)
            job.result()
