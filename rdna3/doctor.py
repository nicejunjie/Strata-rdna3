#!/usr/bin/env python3
"""Why is my setup slower than the README, and what to attach to a bug report. A read-only self-check of one run config,
this host and (optionally) an engine log.

    python3 rdna3/doctor.py --config docs/qwen4/strata-qwen4-best-1gpu.json
    python3 rdna3/doctor.py --config my-config.json --log engine.log      # the engine's stderr of one start + a request
    python3 rdna3/doctor.py --config rdna3/configs/iq4-2gpu.json --data ../Strata-data      # a shipped setup, with setup.py's data folder
    python3 rdna3/doctor.py --report --config my-config.json --log engine.log      # one text file to attach to a bug report

--report writes strata-report-<date>.txt: the system's facts, this check and the log without names, keys, addresses, home
paths or text.  It also works afterwards, on the log of an earlier run or on a file that --debug wrote.

It starts nothing and touches no GPU: it reads the config, /proc, the PCI tree in /sys and the log.  Each check prints
OK / NOTE / WARN, and the end names the most likely cause.  The README's numbers were measured with: every Qwen4 expert
in VRAM (the engine prints "expert cache 10240 slots" on one card), the model files in RAM's file cache, a hipBLASLt
tuning table that matches the runtime, both cards at PCIe 4.0 x8, no display on the measured card.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30
REFERENCE_LINK = (16.0, 8)   # GT/s, lanes: the cards of the README ran at PCIe 4.0 x8 (the probe reads 14.2 GB/s there)
findings: list[tuple[int, str]] = []   # (severity 0 OK / 1 NOTE / 2 WARN, text)


def say(sev: int, text: str) -> None:
    findings.append((sev, text))
    print(f"  {('OK  ', 'NOTE', 'WARN')[sev]}  {text}")


def arg(args: list[str], name: str, default=None):
    return args[args.index(name) + 1] if name in args[:-1] else default


def meminfo() -> dict:
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        out[k] = int(v.split()[0]) * 1024
    return out


def model_files(args: list[str], cwd: Path) -> list[Path]:
    files = []
    for flag in ("--native", "--native-dense-gguf", "--ple-gguf"):
        v = arg(args, flag)
        if v:
            p = Path(v) if Path(v).is_absolute() else cwd / v
            files += sorted(p.parent.glob(re.sub(r"-0000\d-of-", "-*-of-", p.name))) if "-of-" in p.name else [p]
    pack = arg(args, "--pack")
    if pack:
        p = Path(pack) if Path(pack).is_absolute() else cwd / pack
        if p.is_dir():
            files += [f for f in p.iterdir() if f.is_file()]
    seen, out = set(), []
    for f in files:
        if f.exists() and f.resolve() not in seen:
            seen.add(f.resolve())
            out.append(f)
    return out


def slowest_link(device: Path) -> tuple[float, int] | None:
    """(GT/s, lanes) of the slowest link between the card and the processor.  A Radeon card has a PCIe switch of its own: the chip's own
    entry shows the link inside the card (always x16), and the slot's link is some bridges further up."""
    links = []
    p = device.resolve()
    while re.fullmatch(r"[0-9a-f]{4,}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", p.name):
        try:
            speed = float((p / "current_link_speed").read_text().split()[0])
            width = int((p / "current_link_width").read_text())
            if speed > 0 and width > 0:
                links.append((speed, width))
        except (OSError, ValueError, IndexError):   # a bridge without a link of its own
            pass
        p = p.parent
    return min(links, key=lambda x: x[0] * x[1]) if links else None


def amd_gpus(devices: Path = Path("/sys/bus/pci/devices")) -> list[dict]:
    gpus = []
    for d in sorted(devices.glob("*")):
        try:
            if (d / "vendor").read_text().strip() != "0x1002" or not (d / "class").read_text().startswith("0x03"):
                continue
            gpus.append(dict(bdf=d.name, link=slowest_link(d)))
        except OSError:
            continue
    return gpus


def filled(value, subst: dict):
    if isinstance(value, str):
        for k, v in subst.items():
            value = value.replace(k, v)
        return value
    if isinstance(value, list):
        return [filled(v, subst) for v in value]
    return {k: filled(v, subst) for k, v in value.items()} if isinstance(value, dict) else value


def check_config(cfg: dict, cfg_path: Path, data: Path | None = None) -> None:
    cfg = filled(cfg, {"@STRATA@": str(ROOT), **({"@DATA@": str(data.resolve())} if data else {})})
    args = [str(a) for a in cfg.get("args", [])]
    env = {**{k: v for k, v in os.environ.items() if k.startswith(("STRATA_", "GPU_", "HSA_"))}, **cfg.get("env", {})}
    cwd = Path(cfg.get("cwd") or ROOT)
    print(f"config {cfg_path}")
    files = model_files(args, cwd)
    total = sum(f.stat().st_size for f in files)
    mi = meminfo()
    if files:
        sev = 0 if mi["MemTotal"] > total * 1.15 else 2
        say(sev, f"RAM {mi['MemTotal'] / GIB:.0f} GiB vs model files {total / GIB:.1f} GiB ({len(files)} files): "
                 + ("they fit in the file cache" if sev == 0 else "they do NOT fit: experts are read from the SSD while decoding"))
    elif any("@DATA@" in a for a in args):
        say(1, "this is a shipped setup without your paths, so the model files were not checked: add --data <setup.py's data folder>, "
               "or give the file run.py wrote (rdna3/state/<setup>-<port>.json)")
    else:
        say(1, "no model files found from --native / --pack / --ple-gguf (paths relative to the config's cwd?)")
    ple = arg(args, "--ple-io", "direct")
    if arg(args, "--ple-gguf"):
        say(0 if ple in ("direct", "ram") else 1, f"--ple-io {ple}" + ("" if ple != "mmap" else
            ": mmap reads the n-gram table through the page cache; 'direct' (default) or 'ram' were measured"))
    res = int(arg(args, "--vram-reserve-mib", "0") or 0)
    if res:
        say(0 if res <= 1024 else 2, f"--vram-reserve-mib {res}" + ("" if res <= 1024 else
            ": every MiB reserved is taken from the expert cache; the Qwen4 numbers used 512"))
    q = env.get("GPU_MAX_HW_QUEUES")
    gpu = cfg.get("gpu")   # a list, or "@GPUS@" in a shipped setup
    multi = (isinstance(gpu, list) and len(gpu) > 1) or "--tensor-parallel" in args or cfg.get("layer_split", "auto") != "auto"
    say(0 if (q == "8") == multi or q is None else 1,
        f"GPU_MAX_HW_QUEUES {q or 'unset (ROCm default 4)'}" + (" (the 2-GPU configs set 8)" if multi else ""))
    t = env.get("STRATA_HIPBLASLT_TUNING")
    if t and t not in ("0", "off"):
        p = Path(t.replace("@STRATA@", str(ROOT)))
        say(0 if p.exists() else 2, f"STRATA_HIPBLASLT_TUNING {p}" + ("" if p.exists() else ": file missing"))


def check_host() -> None:
    print("host")
    cpus = os.cpu_count() or 0
    flags = ""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("flags"):
            flags = line
            break
    say(0 if cpus >= 16 else 1, f"{cpus} CPU threads, " + ("AVX-512" if " avx512f" in flags else "AVX2" if " avx2" in flags else "no AVX2"))
    if " hypervisor" in flags:
        # a NOTE: it is a fact about the host, not a measured fault, and must not hide one (the end names the first WARN)
        say(1, "running in a virtual machine: tensor parallel over VFIO passthrough is unproven (issue #30)")
    gpus = amd_gpus()
    if not gpus:
        say(1, "no AMD GPU found in /sys/bus/pci")
    for g in gpus:
        if g["link"] is None:
            say(1, f"GPU {g['bdf']}: the PCIe link could not be read")
            continue
        speed, width = g["link"]
        full = speed * width >= REFERENCE_LINK[0] * REFERENCE_LINK[1]
        say(0 if full else 1, f"GPU {g['bdf']}: PCIe {speed:g} GT/s x{width}, the slowest link on the way to the processor"
            + ("" if full else f" (measured with {REFERENCE_LINK[0]:g} GT/s x{REFERENCE_LINK[1]}; an idle card may train down: check again under load)"))


def check_log(path: Path) -> None:
    print(f"engine log {path}")
    text = path.read_text(errors="replace")
    m = re.search(r"expert cache (\d+) slots", text)
    if m:
        part = re.search(r"WARNING: the expert cache holds (\d+) of the model's (\d+) experts", text)
        say(2 if part else 0, f"expert cache {m.group(1)} slots" + (f" of {part.group(2)}: the rest are computed from RAM" if part else ""))
    if "hipBLASLt tuning enabled" in text:
        say(0, re.search(r"hipBLASLt tuning enabled[^\n]*", text).group(0))
    elif "using hipBLASEx" in text:
        say(2, "hipBLASLt tuning table rejected: " + re.search(r"prefill gemm: [^\n]*using hipBLASEx", text).group(0)
            + " (a table for another hipBLASLt version is skipped; prefill is slower)")
    for pm in re.finditer(r"PCIe probe[^\n]*", text):
        gb = re.search(r"([\d.]+) GB/s", pm.group(0))
        if gb:
            v = float(gb.group(1))   # the maintainer's cards, 4.0 x8, probe 14.2 GB/s; a card far below is suspect
            say(0 if v >= 12 else 2 if v < 8 else 1, pm.group(0) + ("" if v >= 12 else " (the measured cards, PCIe 4.0 x8, probe 14.2)"))
    for w in sorted(set(re.findall(r"WARNING: [^\n]{0,160}", text)))[:8]:
        say(1, w)


def write_report(out: Path | None, cfg: dict, cfg_path: Path | None, log: Path | None, data: Path | None = None) -> int:
    """One text file for a bug report, from what is there now and (after the fact) from an old log."""
    sys.path.insert(0, str(ROOT))
    from serve import debugreport as dr
    clean = dr.Redactor()
    clean.secret(*dr.secrets_of(cfg, {k: v for k, v in os.environ.items() if dr.SECRET_NAME.search(k)}))
    check = io.StringIO()
    with contextlib.redirect_stdout(check):
        for step in ([lambda: check_config(cfg, cfg_path, data)] if cfg else []) + [check_host] + ([lambda: check_log(log)] if log else []):
            try:
                step()
            except Exception as e:   # noqa: BLE001 - a file that cannot be read must not cost the rest of the report
                print(f"  WARN  this check stopped: {type(e).__name__}")
    args = [str(x) for x in cfg.get("args", [])] if isinstance(cfg.get("args"), list) else []
    env = {**os.environ, **{k: str(v) for k, v in (cfg.get("env") or {}).items()}}
    parts = [("date", lambda: [time.strftime("%Y-%m-%d %H:%M:%S"), *dr.code_facts()]),
             ("this computer", lambda: [*dr.host_facts(), *dr.driver_facts(cfg.get("lib_dirs") or [])]),
             ("graphics cards", dr.gpu_facts)]
    if cfg:
        cwd = cfg.get("cwd") or str(ROOT)
        exe = str(cfg.get("exe") or "")
        parts += [("run config", lambda: dr.config_facts(cfg)),
                  ("engine", lambda: ["engine options: " + dr._args_words(args), *(dr.engine_facts(os.path.join(cwd, exe)) if exe else [])]),
                  ("switches (a config's or your own)", lambda: dr.env_facts(env, dict(os.environ), cfg)),
                  ("model files", lambda: dr.model_facts(args, cwd))]
    parts += [("self-check", lambda: check.getvalue().splitlines()), ("kernel log", dr.kernel_lines)]
    if log:
        def log_lines():
            size = log.stat().st_size
            with open(log, "rb") as f:   # a long log: its start (the start-up lines) and its end
                head = f.read(dr.HEAD_BYTES)
                skipped = max(0, size - len(head) - dr.TAIL_BYTES)
                f.seek(len(head) + skipped)
                tail = f.read(dr.TAIL_BYTES + (1 << 20))
            text = head.decode("utf-8", "replace") + (f"\n== {skipped} bytes left out here ==\n" if skipped else "") + tail.decode("utf-8", "replace")
            if text.startswith(dr.TITLE):   # written by --debug: clean already (and cleaned once more below)
                return text.splitlines()
            lines, left = dr.old_log_lines(text)
            kinds: dict = {}
            for x in lines:
                k = dr.kind_of(x)
                if k:
                    fam = (k, dr.family(clean(x)))
                    kinds[fam] = kinds.get(fam, 0) + 1
            top = [f"{n} x {k}: {f}" for (k, f), n in sorted(kinds.items(), key=lambda x: -x[1])[:40]]
            return [f"{len(lines)} lines; {left} lines that Strata did not write, or that can hold text, are left out", *top, "", *lines]
        parts.append((f"log {log.name}", log_lines))
    text = f"{dr.TITLE} (format 1, made by rdna3/doctor.py --report)\n" + "=" * 72 + "\n" + \
        dr.ABOUT.replace("This file was written because Strata was started with --debug. It", "This file") + "\n"
    for title, make in parts:
        try:
            lines = make()
        except Exception as e:   # noqa: BLE001
            lines = [f"not available ({type(e).__name__})"]
        text += f"\n== {clean(title)} ==\n" + "".join(clean(x) + "\n" for x in lines)
    try:
        f = dr.ReportFile([out or Path.cwd() / f"strata-report-{time.strftime('%Y%m%d-%H%M%S')}.txt"], max_bytes=2 * dr.MAX_BYTES)
    except OSError:
        print("the report could not be written there; name another file: --report /tmp/strata-report.txt")
        return 1
    f.write(text)
    f.close()
    print(f"written: {f.path}\nPlease look through it, then attach it to your bug report.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path)
    ap.add_argument("--data", type=Path, help="setup.py's data folder, for the shipped setups of rdna3/configs")
    ap.add_argument("--log", type=Path)
    ap.add_argument("--report", nargs="?", const="", metavar="FILE", help="write one text file to attach to a bug report")
    a = ap.parse_args()
    if a.report is None and a.config is None:
        ap.error("--config is needed (or --report)")
    cfg = json.loads(a.config.read_text(encoding="utf-8-sig")) if a.config else {}
    if a.report is not None:
        if a.log is None and isinstance(cfg.get("log"), str) and (p := Path(cfg.get("cwd") or ROOT) / cfg["log"]).is_file():
            a.log = p
        return write_report(Path(a.report) if a.report else None, cfg, a.config, a.log, a.data)
    check_config(cfg, a.config, a.data)
    check_host()
    if a.log:
        check_log(a.log)
    warns = [t for s, t in findings if s == 2]
    print("\nmost likely cause: " + (warns[0] if warns else "nothing found here; compare the engine log's startup lines with the README's"))
    return 1 if warns else 0


if __name__ == "__main__":
    raise SystemExit(main())
