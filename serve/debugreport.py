"""serve/debugreport.py - `--debug`: one report file a user can attach to a bug report.

The server writes `strata-debug-<date>-<time>.txt` as the run goes: facts about the build, the settings, the computer,
the cards and the model first, then the engine's log lines, the requests' figures and every failure as they happen.
Every batch of lines is flushed, so a crash, a hang or a kill leaves what was written until then.

What must never be in the file: prompt or reply text, token ids, API keys, host and user names, home paths, IP
addresses, serial numbers and unique card ids.  Three layers keep it so: the hooks pass only figures, `Redactor` cleans
every line that is written, and lines of the server window are taken from known kinds only (`console_line`).

Off (the default) nothing here runs: `ACTIVE` is None and every hook returns at once.  On, the hooks only append to a
queue; one thread formats, reads the engine log and writes.  A report that cannot be written never stops a run.

`rdna3/doctor.py --report` uses the same fact collectors and the same cleaning on an old log.
"""
from __future__ import annotations

import atexit
import collections
import getpass
import ipaddress
import json
import os
import platform
import queue
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TITLE = "Strata debug report"
MAX_BYTES = 4 << 20            # above this the middle is dropped: the first HEAD_BYTES and the last TAIL_BYTES stay
HEAD_BYTES = 1 << 20
TAIL_BYTES = 3 << 19
FAMILY_MAX = 20                # a warning is written this many times, then only counted
ENV_PREFIXES = ("STRATA_", "GPU_", "HSA_", "HIP_", "ROC_", "ROCR_", "AMD_", "CUDA_", "OMP_")
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASS|CREDENTIAL|ALLOWED_HOSTS", re.I)
OWN_ENV = ("STRATA_DEBUG", "STRATA_DEBUG_PARENT", "STRATA_DEBUG_SET", "STRATA_DEBUG_FILE", "STRATA_DEBUG_TEXT")
# --debug=2: what the engine measures per window and per prompt phase (each one is an existing switch)
LEVEL2_ENV = {"STRATA_TRACE": "1", "STRATA_VERIFY_TRACE": "1", "STRATA_DECODE_TIMING": "1", "STRATA_PREFILL_TIMING": "1",
              "STRATA_TP_TIMING": "1", "STRATA_OWN_DISPATCH_LOG": "1", "STRATA_KFDQ_LOG": "1"}

ABOUT = """\
This file was written because Strata was started with --debug. It is meant to be attached to a bug report.
Please look through it first; it is plain text.

It holds: the Strata version and how it was built, the options and switches of this start, the operating system, CPU,
memory and graphics cards, the model's file names, sizes and number formats, the engine's own messages, and for each
request its length, times, speeds and how it ended.
It does not hold: what you wrote or what the model answered, token numbers, API keys, your user name, the computer's
name, your home folder's path (shown as ~), network addresses, serial numbers or card ids. If you find any of these,
remove it and please tell us."""


# ------------------------------------------------------------------------------------------------ level
def level_of(flag=None, env=None, cfg=None) -> int:
    """The debug level asked for: the command line, else the environment, else the config ("debug", or its env block)."""
    env = os.environ if env is None else env
    cfg = cfg if isinstance(cfg, dict) else {}
    cenv = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
    args = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    in_args = next(("1" if a == "--debug" else a[8:] for a in args if isinstance(a, str) and (a == "--debug" or a.startswith("--debug="))), None)
    for v in (flag, env.get("STRATA_DEBUG"), cfg.get("debug"), cenv.get("STRATA_DEBUG"), in_args):
        if v is None or v == "":
            continue
        if isinstance(v, bool):
            return int(v)
        s = str(v).strip().lower()
        if s in ("0", "off", "false", "no"):
            return 0
        return 2 if s == "2" else 1
    return 0


# ------------------------------------------------------------------------------------------------ redaction
_HOMES = re.compile(r"(?i)(?:/home/|/Users/|/run/media/|/media/|[A-Z]:[\\/]+Users[\\/]+)[^/\\\s:;,'\"]+")
_IPV4 = re.compile(r"(?<![\w.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![\w.]*\w)")
_IPV6 = re.compile(r"(?<![\w:.])[0-9A-Fa-f:]*:[0-9A-Fa-f:]*:[0-9A-Fa-f:.]*(?:%\w+)?(?![\w:])")
_MAC = re.compile(r"(?<![\w:])(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}(?![\w:])")
_UUID = re.compile(r"(?i)\b(?:GPU-)?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b|\bGPU-[0-9a-f]{8,}\b")
_SERIAL = re.compile(r"(?i)\b(serial(?:[ _-]?(?:number|no))?|unique[ _-]?id|uuid)(\s*[:=]\s*)(\S+)")
_KEYISH = re.compile(r"(?i)\b(api[_-]?key|x-api-key|authorization|password|passwd|secret|bearer)(\s*[:=]\s*|\s+)"
                     r"(?!is\b|in\b|the\b|required\b|was\b|\()(?:bearer\s+)?([^\s,;\"')]{4,})")
_TOKENISH = re.compile(r"(?i)\b((?:access|auth|hf|api)[_-]?token)(\s*[:=]\s*)(\S+)")
_KNOWN_KEYS = re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{8,}|\bhf_[A-Za-z0-9]{8,}|\bgh[pousr]_[A-Za-z0-9]{8,}|\bgithub_pat_\w{8,}")
_MAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL_HOST = re.compile(r"(?i)\b((?:https?|wss?)://)(?:[^/\s@]*@)?([^/\s:'\"]+)")
_NUMBERS = re.compile(r"(?<![\w.])(?:\d{1,7}[,\s]\s*){11,}\d{1,7}(?![\w.])")
_NUMBERS_OK = ("logical processors", "CPUs ", "checkpoints at")
# account and machine names that say nothing about a person, and are ordinary words of the log
_COMMON = {"root", "user", "strata", "admin", "administrator", "ubuntu", "debian", "arch", "nobody", "docker", "localhost", "gpu", "cpu",
           "amd", "linux", "windows", "engine", "server", "app", "test", "model", "models", "main", "runner", "data", "home"}


class Redactor:
    """Cleans one line of text. Secrets known by value (API keys) are added with `secret`."""

    def __init__(self, home=None, user=None, hosts=None):
        self.secrets: list[str] = []
        homes = {str(home or os.path.expanduser("~")).rstrip("/\\")}
        try:
            homes.add(os.path.realpath(next(iter(homes))))
        except OSError:
            pass
        self.homes = sorted((h for h in homes if len(h) > 3), key=len, reverse=True)
        if user is None:
            try:
                user = getpass.getuser()
            except Exception:                    # noqa: BLE001 - no account name (a container): nothing to hide
                user = ""
        if hosts is None:
            hosts = [socket.gethostname(), platform.node()]
        names = {str(user): "<user>"}
        for h in hosts:
            names.setdefault(str(h), "<host>")
            names.setdefault(str(h).split(".")[0], "<host>")
        names = {n: v for n, v in names.items() if len(n) >= 2 and n.lower() not in _COMMON}
        self.names = [(re.compile(r"(?i)(?<![A-Za-z0-9_])" + re.escape(n) + r"(?![A-Za-z0-9_])"), v)
                      for n, v in sorted(names.items(), key=lambda x: -len(x[0]))]

    def secret(self, *values) -> None:
        for v in values:
            for one in (v if isinstance(v, (list, tuple, set)) else [v]):
                if isinstance(one, str) and len(one.strip()) >= 4 and one.strip() not in self.secrets:
                    self.secrets.append(one.strip())
        self.secrets.sort(key=len, reverse=True)

    @staticmethod
    def _v4(m) -> str:
        n = [int(x) for x in m.groups()]
        if any(x > 255 for x in n) or n[0] == 127 or (n[0] == 0):       # loopback, "any", and versions like 0.1.49.1
            return m.group(0)
        return "<ip>"

    @staticmethod
    def _v6(m) -> str:
        s = m.group(0)
        tail = "." if s.endswith(".") else ""
        try:
            a = ipaddress.ip_address(s[:len(s) - len(tail)].split("%")[0])
        except ValueError:
            return s
        return s if a.is_loopback or a.is_unspecified else "<ip>" + tail

    def __call__(self, text: str) -> str:
        t = str(text)
        for s in self.secrets:
            t = t.replace(s, "<key>")
        t = _KNOWN_KEYS.sub("<key>", t)
        t = _KEYISH.sub(lambda m: f"{m.group(1)}{m.group(2)}<key>", t)
        t = _TOKENISH.sub(lambda m: f"{m.group(1)}{m.group(2)}<key>", t)
        t = _URL_HOST.sub(lambda m: m.group(0) if m.group(2) in ("127.0.0.1", "localhost", "github.com", "[")
                          else m.group(1) + "<host>", t)
        for h in self.homes:
            t = re.sub(re.escape(h) + r"(?![A-Za-z0-9_.-])", "~", t)
        t = _HOMES.sub("~", t)
        t = _MAIL.sub("<mail>", t)
        t = _UUID.sub("<id>", t)
        t = _SERIAL.sub(lambda m: f"{m.group(1)}{m.group(2)}<id>", t)
        t = _MAC.sub("<mac>", t)
        t = _IPV4.sub(self._v4, t)
        if t.count(":") >= 2:
            t = _IPV6.sub(self._v6, t)
        for rx, word in self.names:
            t = rx.sub(word, t)
        if not any(k in t for k in _NUMBERS_OK):
            t = _NUMBERS.sub(lambda m: f"<{len(re.findall(r'[0-9]+', m.group(0)))} numbers>", t)
        return t


# ------------------------------------------------------------------------------------------------ which lines
_MAPS = re.compile(r"^[0-9a-f]{6,}-[0-9a-f]{6,} [rwxps-]{4} ")
_REPR = re.compile(r"(^|[\s(\[{=:,])(b?)('(?:[^'\\\n]|\\.)*'|\"(?:[^\"\\\n]|\\.)*\")(?=$|[\s)\]},.:;])")
# quoted words of the server's own messages that are settings, not something a request said
_WORDS = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+|parallel|sampling|vision|images|args|env|gpu|length|stop|batch")
# server window lines left out: they name hosts, web pages, tools, files, or quote what the model wrote
_CONSOLE_DROP = re.compile(r"\] (?:raw|raw ids): |\[mcp|MCP server|other apps use the Chat settings|model aliases|answers to the host names|"
                           r"from other devices|CORS on|before_load|before loading|refused (?:a|an) |shared settings|API request monitor|"
                           r"\] tool |a picture a tool returned|hosted tools|\] reading the prompt: |\] \S[^:]*: \d+ of \d+ tokens, ")


def engine_line(line: str) -> str | None:
    """An engine log line for the report (None: left out). The engine has no text: it only sees token numbers."""
    line = line.rstrip()
    if not line or _MAPS.match(line):
        return None
    return line[:2000]


def console_line(line: str) -> str | None:
    """A server window line for the report: only Strata's own, without anything a request could have said."""
    line = line.rstrip()
    if not line.startswith("[strata]") or _CONSOLE_DROP.search(line):
        return None
    line = re.sub(r"(the engine reported an error): .*", r"\1 (the engine's own line has it)", line)
    line = re.sub(r"repeated one token \(.*\) (\d+ times)", r"repeated one token (left out) \1", line)
    m = re.match(r"(\[strata\] 400 (?:invalid|malformed) request)(?: \((\w+): )?", line)
    if m:
        why = m.group(2) if "malformed" in m.group(1) else None
        nums = re.search(r"the prompt .{0,40}?(\d+) tokens.*?context.*?(\d+)", line)
        return m.group(1) + (f" ({why})" if why else "") + \
            (f": {nums.group(1)} tokens, context {nums.group(2)}" if nums else ": reason left out (it can quote the request)")

    def quoted(q):
        inner = q.group(3)[1:-1]
        return q.group(0) if _WORDS.fullmatch(inner) else f"{q.group(1)}'...'"
    return _REPR.sub(quoted, line)[:2000]


# a line of an old log that Strata, its GPU runtime or the kernel wrote (doctor --report); other lines are only counted
_KNOWN_LINE = re.compile(r"(?:strata\b|strata-vision|\[strata\]|\[kfdq|ERR |INFO |READY|terminate called|what\(\):|:\d:\w+\.cpp|HW Exception|"
                         r"Memory access fault|Aborted|Segmentation fault|HSA|hsa|rocr|amdgpu|\s*#\d+ |== |\.\.\. |\S*\([^()\s]*\)\s?\[0x[0-9a-f]+\]$)")
_SYSLOG = re.compile(r"^(?:\w{3} +\d+ [\d:.]+|\d{4}-\d\d-\d\dT[\d:.+Z-]+) \S+ [^\s:]+(?:\[\d+\])?: ")


def old_log_lines(text: str):
    """The lines of a log file of unknown origin that may go into a report, and how many were left out."""
    out, dropped, kept = [], 0, False
    for raw in text.splitlines():
        line = _SYSLOG.sub("", raw)
        if not line.strip():
            continue
        if line.startswith("[strata]") and not re.match(r"\[strata\] \d{4}-\d\d-\d\d ", line):
            line = console_line(line)
            kept = line is not None
        elif _KNOWN_LINE.match(line) or (kept and line[0].isspace()):
            line = engine_line(line)
            kept = line is not None
        else:
            kept, line = False, None
        if line is None:
            dropped += 1
        else:
            out.append(line)
    return out, dropped


WARN = re.compile(r"\bWARNING\b|\bERR\b|\berror\b|\bfailed\b|\bfailure\b|timed out|not landed|non-finite|no progress for|GPU Hang|\bfault\b|"
                  r"did not (?:fit|land|start)|stopped unexpectedly|does not fit|could not", re.I)
NOT_WARN = re.compile(r"\bno error\b|\b0 failures\b|sync no error|0 failed", re.I)
FALLBACK = re.compile(r"fall(?:s|ing)? back|fallback|stays? on |instead of|using hipBLASEx|turned off|not used|leaves no|smaller|one at a time|"
                      r"streamed from (?:RAM|host)|will be computed from RAM|refused", re.I)


def kind_of(line: str) -> str | None:
    if WARN.search(NOT_WARN.sub("", line)):
        return "warning"
    return "fallback" if FALLBACK.search(line) else None


def family(line: str) -> str:
    return re.sub(r"0x[0-9a-f]+|\d+(?:\.\d+)?", "#", line)[:110]


# ------------------------------------------------------------------------------------------------ facts
def _read(path, limit=4096) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(limit).strip()
    except (OSError, ValueError):
        return ""


def _run(cmd: list[str], timeout=5.0) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)
        return p.stdout if p.returncode == 0 else ""
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""


def code_facts() -> list[str]:
    """Which Strata this is: the checkout's commit."""
    out = []
    commit = _run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).strip()
    if commit:
        changed = [x for x in _run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"]).splitlines() if x]
        date = _run(["git", "-C", str(ROOT), "log", "-1", "--format=%cs"]).strip()
        out.append(f"server code: commit {commit} of {date}" + (f", {len(changed)} file(s) changed by hand" if changed else ""))
    else:
        out.append("server code: no git checkout (" + (_read(ROOT / "BUILD_ID", 100) or "commit unknown") + ")")
    out.append(f"python: {platform.python_version()}")
    return out


def engine_facts(exe) -> list[str]:
    """The engine file and what its build recorded beside it."""
    p, out = Path(exe), []
    try:
        st = p.stat()
        out.append(f"engine file: {p.name}, {st.st_size} bytes, built {time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime))}")
    except OSError as e:
        out.append(f"engine file: {p.name}: {e.strerror}")
    try:
        meta = json.loads((p.parent / "BUILD.json").read_text(encoding="utf-8"))
        keep = {k: v for k, v in meta.items() if k in ("version", "commit", "backend", "archs", "built", "rocm", "cuda", "compiler",
                                                       "hipblaslt", "source", "geometry", "vision_archs")}
        out.append("engine BUILD.json: " + json.dumps(keep, ensure_ascii=False))
    except (OSError, ValueError, AttributeError):
        out.append("engine BUILD.json: none (built by hand)")
    cache = p.parent / "CMakeCache.txt"
    if cache.is_file():
        want = re.compile(r"^(STRATA_\w+|CMAKE_BUILD_TYPE|CMAKE_HIP_ARCHITECTURES|CMAKE_HIP_FLAGS|CMAKE_CXX_FLAGS|CMAKE_HIP_COMPILER|"
                          r"CMAKE_CXX_COMPILER):\w+=(.+)$", re.M)
        try:
            found = want.findall(cache.read_text(encoding="utf-8", errors="replace"))
            out.append("engine build options: " + " ".join(f"{k}={v}" for k, v in found if not k.endswith("_LIB"))[:3000])
        except OSError:
            pass
    return out


def _meminfo() -> dict:
    out = {}
    for line in _read("/proc/meminfo", 1 << 16).splitlines():
        k, _, v = line.partition(":")
        if v.split() and v.split()[0].isdigit():
            out[k] = int(v.split()[0]) << 10
    return out


def _limit(v: int) -> str:
    import resource
    return "unlimited" if v == resource.RLIM_INFINITY else f"{v / (1 << 20):.0f} MiB"


def host_facts() -> list[str]:
    out = []
    osr = dict(x.split("=", 1) for x in _read("/etc/os-release").splitlines() if "=" in x)
    name = osr.get("PRETTY_NAME", "").strip('"') or f"{platform.system()} {platform.release()} {platform.version()}"
    out.append(f"system: {name}; kernel {platform.release()}; {platform.machine()}")
    if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv"):
        out.append("container: yes (Docker or Podman)")
    cpu = _read("/proc/cpuinfo", 1 << 14)
    model = re.search(r"^model name\s*:\s*(.+)$", cpu, re.M)
    flags = (re.search(r"^flags\s*:\s*(.+)$", cpu, re.M) or [None, ""])[1].split()
    has = [f for f in ("avx", "avx2", "fma", "f16c", "avx512f", "avx512_vnni", "avx512_bf16") if f in flags]
    out.append(f"cpu: {model.group(1) if model else platform.processor() or '?'}; {os.cpu_count()} threads; {' '.join(has)}")
    try:
        out.append(f"cpus this process may use: {len(os.sched_getaffinity(0))}; load {' '.join(f'{x:.1f}' for x in os.getloadavg())}")
    except (AttributeError, OSError):
        pass
    if "hypervisor" in flags:
        out.append(f"virtual machine: yes ({_read('/sys/class/dmi/id/sys_vendor', 80) or 'vendor unknown'})")
    nodes = [d for d in Path("/sys/devices/system/node").glob("node[0-9]*")] if os.path.isdir("/sys/devices/system/node") else []
    if nodes:
        out.append(f"numa: {len(nodes)} node(s); kernel.numa_balancing={_read('/proc/sys/kernel/numa_balancing') or '?'}")
    m = _meminfo()
    if m:
        g = lambda k: f"{m.get(k, 0) / (1 << 30):.1f}"                                          # noqa: E731
        out.append(f"ram: {g('MemTotal')} GiB, {g('MemAvailable')} GiB available, {g('Mlocked')} GiB locked; swap {g('SwapTotal')} GiB, "
                   f"{g('SwapFree')} GiB free")
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        out.append(f"memlock limit: {_limit(soft)} (hard {_limit(hard)})")
        core, _ = resource.getrlimit(resource.RLIMIT_CORE)
        if hasattr(resource, "RLIMIT_RTTIME"):
            out.append(f"other limits: core {_limit(core)}, rttime {resource.getrlimit(resource.RLIMIT_RTTIME)[0]}")
    except (ImportError, OSError, ValueError):
        pass
    cg = _read("/sys/fs/cgroup" + (_read("/proc/self/cgroup").split("::", 1)[-1].splitlines() or [""])[0] + "/memory.max")
    if cg and cg != "max":
        out.append(f"cgroup memory.max: {cg}")
    vm = {k: _read("/proc/sys/vm/" + k, 40) for k in ("compact_unevictable_allowed", "compaction_proactiveness", "swappiness",
                                                     "overcommit_memory", "max_map_count")}
    if any(vm.values()):
        out.append("vm settings: " + " ".join(f"{k}={v}" for k, v in vm.items() if v))
    thp = re.search(r"\[(\w+)\]", _read("/sys/kernel/mm/transparent_hugepage/enabled"))
    if thp:
        out.append(f"transparent hugepages: {thp.group(1)}")
    boot = [x for x in _read("/proc/cmdline").split() if re.match(r"(amdgpu|ttm|amdkfd|iommu|amd_iommu|intel_iommu|pci|pcie_\w+|transparent_hugepage|"
                                                                r"preempt|mitigations|isolcpus)[.=]", x)]
    if boot:
        out.append("kernel options: " + " ".join(boot))
    iommu = sorted(x.name for x in Path("/sys/class/iommu").glob("*")) if os.path.isdir("/sys/class/iommu") else []
    if os.name != "nt":
        out.append("iommu: " + (f"on ({', '.join(iommu)})" if iommu else "off or not present"))
    out.append(compaction_facts() or "")
    return [x for x in out if x]


def compaction_facts() -> str:
    """The kernel's page-moving counters: read at the start and at the end, their growth explains GPU queue stops."""
    v = dict(x.split() for x in _read("/proc/vmstat", 1 << 16).splitlines() if len(x.split()) == 2)
    keys = ("compact_stall", "compact_migrate_scanned", "compact_daemon_wake", "numa_pages_migrated", "pswpin", "pswpout", "pgmajfault", "oom_kill")
    return "kernel counters: " + " ".join(f"{k}={v[k]}" for k in keys if k in v) if v else ""


def driver_facts(lib_dirs=()) -> list[str]:
    out = []
    if os.path.isdir("/sys/module/amdgpu"):
        ver = _read("/sys/module/amdgpu/version")
        out.append("amdgpu driver: " + (f"DKMS {ver}" if ver else "the kernel's own"))
        par = Path("/sys/module/amdgpu/parameters")
        vals = {n: _read(par / n, 40) for n in ("runpm", "ppfeaturemask", "sched_policy", "hws_max_conc_proc", "mes", "mes_kiq", "vm_fault_stop",
                                                "no_system_mem_limit", "gttsize", "lockup_timeout", "gpu_recovery", "pcie_p2p", "bapm")}
        out.append("amdgpu options: " + " ".join(f"{k}={v}" for k, v in vals.items() if v))
        out.append(f"kfd topology generation: {_read('/sys/class/kfd/kfd/topology/generation_id') or '?'}")
    seen = set()
    for d in [*lib_dirs, os.environ.get("ROCM_PATH") or "", "/opt/rocm"]:
        for base in (Path(d), Path(d).parent) if d else ():
            ver = _read(base / ".info" / "version", 60)
            if ver and ver not in seen:
                seen.add(ver)
                out.append(f"ROCm: {ver} ({base})")
        if d and os.path.isdir(d):
            for lib in ("libamdhip64.so", "libhipblaslt.so", "libhsa-runtime64.so", "librocblas.so"):
                for p in (Path(d) / lib, Path(d) / "lib" / lib):
                    if p.exists() and (lib, d) not in seen:
                        seen.add((lib, d))
                        out.append(f"library: {os.path.basename(os.path.realpath(p))}")
    nv = _read("/proc/driver/nvidia/version", 300).splitlines()
    if nv:
        out.append("NVIDIA driver: " + nv[0])
    return out


PCI = Path("/sys/bus/pci/devices")


def _kfd_nodes() -> list[dict]:
    nodes = []
    base = Path("/sys/class/kfd/kfd/topology/nodes")
    for d in sorted(base.glob("*"), key=lambda p: int(p.name) if p.name.isdigit() else 0) if base.is_dir() else []:
        p = dict(x.split(None, 1) for x in _read(d / "properties", 1 << 14).splitlines() if len(x.split(None, 1)) == 2)
        if int(p.get("simd_count", 0) or 0) <= 0:
            continue
        loc, dom = int(p.get("location_id", 0)), int(p.get("domain", 0))
        p["bdf"] = f"{dom:04x}:{loc >> 8 & 255:02x}:{loc >> 3 & 31:02x}.{loc & 7}"
        p["p2p"] = len(list((d / "p2p_links").glob("*"))) if (d / "p2p_links").is_dir() else 0
        nodes.append(p)
    return nodes


def _amd_cards() -> list[dict]:
    """The AMD display devices of the PCI list.  (Not taken from rdna3/doctor.py: the server also runs from a copy of this folder alone.)"""
    cards = []
    for d in sorted(PCI.glob("*")):
        if _read(d / "vendor") == "0x1002" and _read(d / "class").startswith("0x03"):
            cards.append(dict(bdf=d.name, **{k: _read(d / f) or "?" for k, f in (
                ("speed", "current_link_speed"), ("width", "current_link_width"), ("max_speed", "max_link_speed"), ("max_width", "max_link_width"))}))
    return cards


def gpu_facts() -> list[str]:
    """Every AMD card as the kernel sees it (sysfs: no GPU call). NVIDIA cards: nvidia-smi, when it is there."""
    out = []
    kfd = {n["bdf"]: n for n in _kfd_nodes()}
    if PCI.is_dir():
        for i, c in enumerate(_amd_cards()):
            dev = PCI / c["bdf"]
            k = kfd.get(c["bdf"], {})
            v = int(k.get("gfx_target_version", 0) or 0)
            gfx = f"gfx{v // 10000}{v // 100 % 100}{v % 100:x}" if v else "gfx ?"
            cu = int(k.get("simd_count", 0) or 0) // max(1, int(k.get("simd_per_cu", 2) or 2))
            total, used = _read(dev / "mem_info_vram_total"), _read(dev / "mem_info_vram_used")
            mem = f"VRAM {int(total) >> 20} MiB, {(int(total) - int(used)) >> 20} MiB free" if total.isdigit() and used.isdigit() else "VRAM ?"
            out.append(f"card {i}: pci {c['bdf']}, device {_read(dev / 'device')} rev {_read(dev / 'revision')}, {gfx}, {cu} compute units, {mem}")
            out.append(f"  PCIe now {c['speed']} x{c['width']} (card's max {c['max_speed']} x{c['max_width']}; an idle card lowers it); "
                       f"iommu {_read(dev / 'iommu_group/type') or 'none'}; numa node {_read(dev / 'numa_node') or '?'}")
            fw = {n: _read(dev / "fw_version" / f"{n}_fw_version", 40) for n in ("smc", "mec", "mes", "mes_kiq", "rlc", "sdma", "imu", "sos")}
            out.append(f"  vbios {_read(dev / 'vbios_version', 60) or '?'}; firmware " + " ".join(f"{n}={v}" for n, v in fw.items() if v))
            cap = next((_read(p) for p in sorted(dev.glob("hwmon/hwmon*/power1_cap"))), "")
            out.append(f"  power cap {int(cap) // 1000000 if cap.isdigit() else '?'} W; runtime power {_read(dev / 'power/control') or '?'}; "
                       f"level {_read(dev / 'power_dpm_force_performance_level') or '?'}; compute queue slots {k.get('num_cp_queues', '?')}; "
                       f"peer links {k.get('p2p', '?')}; display {'on' if _display_on(dev) else 'off'}")
    smi = _run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.free,pcie.link.gen.current,pcie.link.width.current",
                "--format=csv,noheader"]) if os.path.exists("/proc/driver/nvidia") or os.name == "nt" else ""
    out += ["NVIDIA card " + x for x in smi.splitlines()]
    return out or ["no graphics card found in the system's list"]


def _display_on(dev: Path) -> bool:
    return any(_read(p, 20) == "connected" for p in dev.glob("drm/card*/card*-*/status"))


def _args_words(args: list) -> str:
    """The engine's options on one line; the values of options that carry text or numbers of a prompt are left out."""
    out, skip = [], False
    for a in map(str, args):
        out.append("<left out>" if skip else a)
        skip = a in ("--tokens", "--tokens-file", "--api-key")
    return " ".join(out)


_CFG_TEXT = {"backend", "arch", "layer_split", "drafting", "draft_vocab", "effort_position", "anthropic_thinking", "reasoning_effort", "quant",
             "model", "model_name", "size", "gpu", "context", "reasoning_loop_recovery", "log", "exe", "cwd", "tokenizer", "kv", "family",
             "elastic", "mmproj", "device"}


def config_facts(cfg: dict) -> list[str]:
    """The run config: numbers and yes/no as they are, a few known texts, and of anything else only that it is set."""
    def words(k, v):
        if v is None or isinstance(v, (bool, int, float)):
            return json.dumps(v)
        if k in _CFG_TEXT and isinstance(v, (str, list)) and len(json.dumps(v)) < 300:
            return json.dumps(v, ensure_ascii=False)
        if isinstance(v, dict):
            return "{" + ", ".join(f"{kk}: {words(kk, vv)}" for kk, vv in v.items() if not SECRET_NAME.search(str(kk))) + "}"
        return f"set ({len(v)} entries)" if isinstance(v, list) else "set"
    out = []
    for k, v in (cfg or {}).items():
        if k in ("args", "env"):
            continue
        if k == "host":
            v = "this PC only" if v in ("127.0.0.1", "localhost", "::1") else "every address" if v in ("0.0.0.0", "::", "") else "one address"
            out.append(f"{k}: {v}")
        elif k in ("sampling", "vision", "images"):
            out.append(f"{k}: {words(k, v)}")
        elif SECRET_NAME.search(k) or isinstance(v, dict):
            n = f" ({len(v)} entries)" if isinstance(v, dict) else ""
            out.append(f"{k}: " + (f"set{n}" if v else "empty"))
        else:
            out.append(f"{k}: {words(k, v)}")
    return out


def env_facts(env: dict, base: dict | None = None, cfg: dict | None = None) -> list[str]:
    """The switches the engine starts with and where each one comes from."""
    cenv = (cfg or {}).get("env") if isinstance((cfg or {}).get("env"), dict) else {}
    out = []
    for k in sorted(env):
        if not k.startswith(ENV_PREFIXES) or k in OWN_ENV:
            continue
        v = str(env[k])
        src = "config" if k in cenv and str(cenv[k]) == v else "your environment" if base is not None and base.get(k) == v else "set by the server"
        out.append(f"{k}={'<set>' if SECRET_NAME.search(k) else v}  ({src})")
    return out or ["no switch is set"]


def _model_files(args: list[str], cwd: Path) -> list[Path]:
    """The files the engine's options name: every part of a split GGUF, every file of the pack's folder.  A named file that is not there stays in
    the list: the report says so."""
    def value(flag):
        return next((args[i + 1] for i in range(len(args) - 1) if args[i] == flag), None)
    files: list[Path] = []
    for flag in ("--native", "--native-dense-gguf", "--ple-gguf"):
        if v := value(flag):
            p = cwd / v                          # (an absolute path stays as it is)
            m = re.fullmatch(r"(.*)-\d{5}-of-(\d{5})\.gguf", p.name)
            parts = sorted(q for q in p.parent.glob("*.gguf") if m and re.fullmatch(re.escape(m[1]) + r"-\d{5}-of-" + m[2] + r"\.gguf", q.name))
            files += parts or [p]
    for flag in ("--pack", "--mtp"):
        if v := value(flag):
            p = cwd / v
            files += sorted(f for f in p.iterdir() if f.is_file()) if p.is_dir() else [p]
    seen, out = set(), []
    for f in files:
        if (r := f.resolve()) not in seen:
            seen.add(r)
            out.append(f)
    return out


def model_facts(args: list, cwd=None, extra=()) -> list[str]:
    out = []
    files = _model_files([str(a) for a in args], Path(cwd or "."))
    for f in [*files, *(Path(x) for x in extra if x)]:
        try:
            out.append(f"{f.name}: {f.stat().st_size} bytes")
        except OSError as e:
            out.append(f"{f.name}: {e.strerror}")
            continue
        if f.suffix == ".gguf":
            out += ["  " + x for x in gguf_facts(f)]
    return out or ["no model files found from the options"]


def gguf_facts(path: Path) -> list[str]:
    """Architecture, the numbers of its shape, and how many bytes each number format has: from the header only."""
    try:
        from tools.gguf_reader import BLOCK_GEOMETRY, GGML_TYPES
        from strata_control.gguf_preflight import _Reader
        with open(path, "rb") as f:
            r = _Reader(f, os.fstat(f.fileno()).st_size)
            if r.take(4) != b"GGUF":
                return ["not a GGUF file"]
            ver, tensors, keys = r.u32(), r.u64(), r.u64()
            if ver != 3 or tensors > 100000 or keys > 4096:
                return [f"GGUF version {ver}, {tensors} tensors"]
            arch, shape = "?", {}
            for _ in range(keys):
                key, typ = r.string(capture=True) or "", r.u32()
                val = r.value(typ, capture=key == "general.architecture" or (typ <= 12 and typ not in (8, 9)))
                if key == "general.architecture":
                    arch = val
                elif isinstance(val, (int, float)) and not isinstance(val, bool) and not key.startswith("tokenizer"):
                    shape[key.split(".", 1)[-1]] = round(val, 4) if isinstance(val, float) else val
            types: dict = {}
            for _ in range(tensors):
                r.string(capture=False)
                n = 1
                for _ in range(min(8, r.u32())):
                    n *= r.u64()
                t = GGML_TYPES.get(r.u32(), "?")
                r.u64()
                g = BLOCK_GEOMETRY.get(t)
                c = types.setdefault(t, [0, 0])
                c[0] += 1
                c[1] += n // g[0] * g[1] if g else 0
        out = [f"architecture {arch}, {tensors} tensors"]
        if shape:
            out.append("shape: " + " ".join(f"{k}={v}" for k, v in shape.items())[:1500])
        if types:
            out.append("number formats: " + ", ".join(f"{t} x{c} ({b / (1 << 30):.2f} GiB)" for t, (c, b) in
                                                       sorted(types.items(), key=lambda x: -x[1][1])))
        return out
    except Exception as e:                       # noqa: BLE001 - a fact that cannot be read must not stop anything
        return [f"header not read ({type(e).__name__})"]


_KLOG = re.compile(r"amdgpu|amdkfd|\bkfd\b|segfault|general protection|out of memory|oom-kill|Killed process|Bad page|AMD-Vi|IO_PAGE_FAULT|"
                   r"pcieport.*(?:error|AER)|GPU reset|ring .* timeout|NVRM|Xid|restore_userptr|\bMES\b", re.I)


def kernel_lines(limit=80, since: float | None = None) -> list[str]:
    """What the kernel said about the cards and crashes, when it can be read without root (never asks for it)."""
    if os.name == "nt":
        return ["the kernel log is not read on Windows"]
    text = _run(["dmesg", "--time-format", "iso"]) or _run(["dmesg"])
    if not text:
        cmd = ["journalctl", "-k", "-b", "-o", "short-iso", "-q", "--no-pager", "-n", "20000"]
        if since:
            cmd += ["--since", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(since))]
        text = re.sub(r"(?m)^(\S+) \S+ kernel: ", r"\1 ", _run(cmd))
        if not text and since and _run(["journalctl", "-k", "-b", "-q", "--no-pager", "-n", "1"]):
            return ["the kernel said nothing since the start"]
    if not text:
        return ["the kernel log cannot be read without root; if the engine crashed or hung, please add the output of: "
                "sudo dmesg | grep -iE 'amdgpu|kfd|segfault|killed process' | tail -80"]
    out, seen = [], collections.Counter()
    for line in text.splitlines():
        if _KLOG.search(line):
            line = re.sub(r"\((?!strata|python)[^()]{1,40}\)(?=,? (?:total-vm|score|uid))", "(another program)", line)
            line = re.sub(r"\b((?:task|comm|process|Process)[ =:]+)(?!strata|python|name)[^\s,]+", r"\1<program>", line)
            line = re.sub(r"\b(thread )(?!strata|python)\S+( pid )", r"\1<program>\2", line)
            line = re.sub(r"^(\d{4}-\d\d-\d\dT[\d:]+)(?:[.,]\d+)?[+-]\d\d:?\d\d", r"\1", line)
            fam = family(line[20:])
            seen[fam] += 1
            if seen[fam] <= 6:                   # (one fault repeats the same eight lines a hundred times)
                out.append(line[:400])
    more = [f"(repeated) {n} x {f}" for f, n in seen.most_common(10) if n > 6]
    return [*out[-limit:], *more] or ["nothing about the graphics cards or crashes in the kernel log"]


# ------------------------------------------------------------------------------------------------ the file
def report_path(cfg: dict | None) -> list[Path]:
    """Where the report may go, best place first: STRATA_DEBUG_FILE, beside the engine log, the current folder, the temp folder."""
    name = f"strata-debug-{time.strftime('%Y%m%d-%H%M%S')}.txt"
    asked = os.environ.get("STRATA_DEBUG_FILE")
    log = (cfg or {}).get("log")
    base = (cfg or {}).get("cwd") or "."
    out = [Path(asked).expanduser()] if asked else []
    if isinstance(log, str) and log:
        out.append(Path(os.path.join(base, log)).parent / name)
    return [*out, Path.cwd() / name, Path(tempfile.gettempdir()) / name]


class ReportFile:
    """The bounded text file: append and flush; past MAX_BYTES the middle goes, the start and the latest lines stay."""

    def __init__(self, places: list[Path], max_bytes=MAX_BYTES, head=HEAD_BYTES, tail=TAIL_BYTES):
        self.max, self.head, self.tail = max_bytes, head, tail
        self.f, self.path, self.cut_at, self.dropped = None, None, None, 0
        for p in places:
            for k in range(1, 10):
                q = p if k == 1 else p.with_name(f"{p.stem}-{k}{p.suffix}")
                try:
                    fd = os.open(q, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                except FileExistsError:
                    continue
                except OSError:
                    break
                self.f, self.path = os.fdopen(fd, "r+b", buffering=0), Path(os.path.abspath(q))
                self.size = 0
                return
        raise OSError("no folder to write the report in")

    def write(self, text: str) -> None:
        data = text.encode("utf-8", "replace")
        self.f.write(data)
        self.size += len(data)
        if self.size > self.max:
            self._compact()

    def _compact(self) -> None:
        self.f.seek(0)
        data = self.f.read(self.size)
        cut = self.cut_at if self.cut_at is not None else data.rfind(b"\n", 0, self.head) + 1
        start = data.find(b"\n", len(data) - self.tail) + 1
        body = data[cut:start]
        old = re.match(rb"\.\.\. (\d+) lines left out here", body)      # the marker of the last time
        self.dropped = body.count(b"\n") + (int(old.group(1)) - 1 if old else 0)
        new = data[:cut] + b"... %d lines left out here to keep this file small ...\n" % self.dropped + data[start:]
        self.cut_at = cut
        tmp = self.path.with_name(self.path.name + ".tmp")
        fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600)
        f = os.fdopen(fd, "r+b", buffering=0)
        f.write(new)
        if os.name == "nt":                      # an open file cannot be replaced there
            self.f.close()
            f.close()
            os.replace(tmp, self.path)
            f = open(self.path, "r+b", buffering=0)
            f.seek(0, 2)
        else:
            os.replace(tmp, self.path)
            self.f.close()
        self.f, self.size = f, len(new)

    def close(self) -> None:
        if self.f is not None:
            self.f.close()
            self.f = None


class Report:
    """The running report. Every public method is safe to call from any thread and never raises."""

    def __init__(self, level: int, places: list[Path], redact: Redactor | None = None, **size):
        self.level, self.redact = level, redact or Redactor()
        self.file = ReportFile(places, **size)
        self.path = self.file.path
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self.tails: dict[str, list] = {}                 # log path -> [position, unfinished line, open file or None]
        self.families: collections.Counter = collections.Counter()
        self.kinds: dict[str, str] = {}
        self.counts: collections.Counter = collections.Counter()
        self.low: dict[str, int] = {}                    # card -> least free VRAM seen, MiB
        self.cfg: dict = {}
        self.models_said = False
        self.pending: list[threading.Thread] = []        # failures still being looked at
        self.next_state = 0.0
        self.live = None                                 # () -> is a request running
        self.state = None                                # () -> lines: every slot and request now
        self.recent: collections.deque = collections.deque(maxlen=200)
        self.started = time.time()
        self.closed = False
        self.error = None
        self.cards = [d for d in (Path("/sys/bus/pci/devices") / n["bdf"] for n in _kfd_nodes()) if (d / "mem_info_vram_used").exists()]
        self._raw(f"{TITLE} (format 1, level {level})\n{'=' * 72}\n{ABOUT}\n")
        if level >= 2:
            self._raw("\nLevel 2: the engine also times every window and prompt phase. This makes it slower: do not read speeds from this file.\n")
        self.thread = threading.Thread(target=self._loop, daemon=True, name="strata-debug-report")
        self.thread.start()

    # ---- called by the hooks
    def event(self, kind: str, text: str) -> None:
        if not self.closed:
            self.q.put((time.time(), kind, text))

    def section(self, title: str, lines) -> None:
        """`lines`: a list, or a function that makes it (run on the report's thread, so a slow fact holds nothing up)."""
        if not self.closed:
            self.q.put((time.time(), "=section", (title, lines)))

    def follow(self, log: str | None, offset: int = 0, fileobj=None) -> None:
        """Copy the engine log's new lines from `offset` on; the same log is followed once, across engine restarts."""
        if not self.closed and (log or fileobj):
            self.q.put((time.time(), "=follow", (os.path.abspath(log) if log else f"fd{id(fileobj)}", offset, fileobj)))

    def sync(self, timeout=5.0) -> bool:
        """Wait until everything said so far is in the file."""
        done = threading.Event()
        self.q.put((time.time(), "=sync", done))
        return done.wait(timeout)

    def close(self, reason: str) -> None:
        if self.closed:
            return
        for t in self.pending:
            t.join(timeout=5)
        self.event("end", reason)
        self.section("end of the run", self.summary)
        self.sync()
        self.closed = True
        self.q.put((0, "=quit", None))
        self.thread.join(timeout=5)

    # ---- the report's own thread
    def _raw(self, text: str) -> None:
        if self.error is not None:
            return
        try:
            self.file.write(text)
        except Exception as e:                   # noqa: BLE001 - a full disk ends the report, not the run
            self.error = e
            print(f"[strata] debug report: cannot write it any more ({type(e).__name__}); the server goes on", flush=True)

    def _line(self, at: float, kind: str, text: str) -> None:
        clock = time.strftime("%H:%M:%S", time.localtime(at)) + f".{int(at * 1000) % 1000:03d}"
        for one in str(text).splitlines() or [""]:
            self._raw(f"{clock} {kind:<8} {self.redact(one)}\n")

    def _say(self, at: float, kind: str, line: str) -> None:
        """A log line: warnings and fallbacks are counted by kind, and written FAMILY_MAX times at most."""
        k = kind_of(line)
        if k is not None:
            fam = family(self.redact(line))
            self.families[fam] += 1
            self.kinds[fam] = k
            n = self.families[fam]
            if n > FAMILY_MAX:
                return
            if n == FAMILY_MAX:
                line += f"   [said {n} times: from here on only counted]"
        self._line(at, kind, line)

    def _loop(self) -> None:
        next_poll = next_vram = time.monotonic() + 0.25
        while True:
            try:
                try:
                    item = self.q.get(timeout=max(0.0, next_poll - time.monotonic()))
                except queue.Empty:
                    item = None
                if item is not None and not self._handle(*item):
                    return
                now = time.monotonic()
                if now >= next_poll:
                    self._poll()
                    next_poll = now + 0.25
                if now >= next_vram:
                    self._vram()
                    next_vram = now + 1.0
            except Exception as e:               # noqa: BLE001 - never let a bad line end the report
                self._raw(f"(debug report: {type(e).__name__} while writing)\n")

    def _handle(self, at, kind, what) -> bool:
        if kind == "=quit":
            for t in self.tails.values():
                if t[2] is not None:
                    t[2].close()
            self.file.close()
            return False
        if kind == "=sync":
            self._poll()
            what.set()
        elif kind == "=follow":
            name, offset, fileobj = what
            if name not in self.tails:
                self.tails[name] = [offset, b"", fileobj]
        elif kind == "=section":
            title, lines = what
            self._poll()
            try:
                lines = lines() if callable(lines) else lines
            except Exception as e:               # noqa: BLE001
                lines = [f"not available ({type(e).__name__})"]
            self._raw(f"\n== {title} ==\n" + "".join(self.redact(x) + "\n" for x in lines) + "\n")
        elif kind == "engine-out":               # the engine's answers that say why (ERR ...)
            self._say(at, "engine", what)
        elif kind == "console":
            self._say(at, "server", what)
        else:
            self._line(at, kind, what)
        return True

    def _poll(self) -> None:
        for name, t in self.tails.items():
            while True:
                try:
                    if t[2] is not None:
                        t[2].seek(t[0])
                        data = t[2].read(1 << 20)
                    else:
                        size = os.path.getsize(name)
                        if size < t[0]:                  # emptied or replaced
                            t[0], t[1] = 0, b""
                        if size == t[0]:
                            break
                        with open(name, "rb") as f:
                            f.seek(t[0])
                            data = f.read(1 << 20)
                except (OSError, ValueError):
                    break
                if not data:
                    break
                t[0] += len(data)
                *lines, t[1] = (t[1] + data).split(b"\n")
                now = time.time()
                for raw in lines:
                    line = engine_line(raw.decode("utf-8", "replace"))
                    if line is not None:
                        self.recent.append(line)
                        self._say(now, "engine", line)

    def _vram(self) -> None:
        """Once a second, only while a request runs (an idle card is left alone): the least free VRAM; once a minute what
        every request and slot is doing, so a run that hangs and is killed says where it was."""
        try:
            if self.live is None or not self.live():
                return
        except Exception:                        # noqa: BLE001
            return
        now = time.monotonic()
        if self.state is not None and now >= self.next_state:
            if self.next_state:
                self._line(time.time(), "state", " | ".join(self.state()))
            self.next_state = now + 60
        for d in self.cards:
            total, used = _read(d / "mem_info_vram_total", 32), _read(d / "mem_info_vram_used", 32)
            if total.isdigit() and used.isdigit():
                free = (int(total) - int(used)) >> 20
                old = self.low.get(d.name)
                if old is None or free < old:
                    self.low[d.name] = free
                    if old is None or free < old - 64:
                        self._line(time.time(), "vram", f"card {d.name}: least free so far {free} MiB")

    def summary(self) -> list[str]:
        out = [f"ran for {time.time() - self.started:.0f} s"]
        out += [f"{k}: {v}" for k, v in sorted(self.counts.items())]
        out += [f"least free VRAM on {k} while a request ran: {v} MiB" for k, v in self.low.items()]
        for want in ("warning", "fallback"):
            rows = [(n, f) for f, n in self.families.most_common() if self.kinds[f] == want]
            out += [f"{want}s: {sum(n for n, _ in rows)} of {len(rows)} kinds"] + [f"  {n} x {f}" for n, f in rows[:40]]
        c = compaction_facts()
        return out + ([c] if c else [])

    def failure(self, title: str, extra=()) -> None:
        """Everything known at this moment about a failure."""
        self.counts["failures"] += 1

        def lines():
            out = list(extra)
            if self.state is not None:
                try:
                    out += ["", "the server at this moment:", *self.state()]
                except Exception as e:           # noqa: BLE001
                    out.append(f"server state not available ({type(e).__name__})")
            m = _meminfo()
            if m:
                out.append(f"RAM available {m.get('MemAvailable', 0) >> 20} MiB, swap free {m.get('SwapFree', 0) >> 20} MiB")
            for d in self.cards:
                t, u = _read(d / "mem_info_vram_total", 32), _read(d / "mem_info_vram_used", 32)
                if t.isdigit() and u.isdigit():
                    out.append(f"card {d.name}: {(int(t) - int(u)) >> 20} MiB of VRAM free")
            c = compaction_facts()
            out += [c] if c else []
            out += ["", "the engine's last lines:", *("  " + x for x in list(self.recent)[-40:])]
            return out + ["", "the kernel log:", *("  " + x for x in kernel_lines(since=self.started))]
        self.section(f"FAILURE: {title}", lines)


# ------------------------------------------------------------------------------------------------ the server's hooks
ACTIVE: Report | None = None


def event(kind: str, text: str) -> None:
    if ACTIVE is not None:
        ACTIVE.event(kind, text)


class _Tee:
    """sys.stdout / sys.stderr that also hands Strata's own lines to the report."""

    def __init__(self, stream, report: Report):
        self._stream, self._report, self._part = stream, report, threading.local()

    def write(self, text):
        n = self._stream.write(text)
        try:
            buf = getattr(self._part, "s", "") + text
            *lines, rest = buf.split("\n")
            self._part.s = rest[-8192:]
            for line in lines:
                line = console_line(line.lstrip("\r"))
                if line is not None:
                    self._report.event("console", line)
        except Exception:                        # noqa: BLE001 - printing must work whatever happens here
            pass
        return n

    def __getattr__(self, name):
        return getattr(self._stream, name)


def safe_exception(typ, tb) -> list[str]:
    """An exception for the report: its type and where it was raised. Not its text: that can quote a request."""
    import traceback
    out = [f"{typ.__name__} (text left out)"]
    for fr in traceback.extract_tb(tb)[-25:]:
        try:
            name = str(Path(fr.filename).resolve().relative_to(ROOT))
        except (ValueError, OSError):
            name = os.path.basename(fr.filename)
        out.append(f"  {name}:{fr.lineno} in {fr.name}")
    return out


def secrets_of(*sources) -> list[str]:
    """Every value in these dicts whose name says it is a key, also inside (MCP servers' env blocks and headers)."""
    out: list[str] = []

    def walk(o, secret=False):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, secret or (bool(SECRET_NAME.search(str(k))) and str(k) != "allowed_hosts"))
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v, secret)
        elif secret and isinstance(o, str) and len(o.strip()) >= 6 and o.strip().lower() not in ("not-needed", "strata"):
            out.append(o)
    for s in sources:
        walk(s)
    return out


def start(level: int, cfg: dict, argv: list[str], keys=()) -> Report | None:
    """Open the report and say where it is. None (and the server goes on) when it cannot be written."""
    global ACTIVE
    if level <= 0 or ACTIVE is not None:
        return ACTIVE
    try:
        redact = Redactor()
        redact.secret(*keys, *secrets_of(cfg, {k: v for k, v in os.environ.items() if SECRET_NAME.search(k)}))
        r = Report(level, report_path(cfg), redact)
    except Exception as e:                       # noqa: BLE001
        print(f"[strata] --debug: the report could not be opened ({type(e).__name__}); the server starts without it", flush=True)
        return None
    print(f"[strata] debug report (level {level}): {r.path}\n"
          "[strata]   reproduce the problem, stop the server, look through that file and attach it to your report", flush=True)
    if level >= 2:
        print("[strata]   level 2 times every step and makes the engine slower: do not measure speed with it", flush=True)
    r.section("Strata", lambda: [f"date: {time.strftime('%Y-%m-%d %H:%M:%S')}", "server options: " + _args_words(argv), *code_facts()])
    r.section("run config", lambda: config_facts(cfg))
    r.section("this computer", lambda: [*host_facts(), *driver_facts(cfg.get("lib_dirs") or [])])
    r.section("graphics cards", gpu_facts)
    ACTIVE = r
    r.cfg = cfg
    r.streams = (sys.stdout, sys.stderr)
    r.tees = (_Tee(sys.stdout, r), _Tee(sys.stderr, r))
    sys.stdout, sys.stderr = r.tees
    old, old_thread = sys.excepthook, threading.excepthook

    def hook(t, v, tb):
        if not issubclass(t, KeyboardInterrupt):
            r.failure("the server stopped on an error", safe_exception(t, tb))
        old(t, v, tb)

    def thread_hook(a):
        r.event("server", "\n".join(["error in a thread of the server:", *safe_exception(a.exc_type, a.exc_traceback)]))
        old_thread(a)
    sys.excepthook, threading.excepthook = hook, thread_hook
    r.hooks = (old, old_thread, hook, thread_hook)
    atexit.register(stop, "the server process ended")
    return r


def stop(reason: str) -> None:
    global ACTIVE
    r, ACTIVE = ACTIVE, None
    if r is None:
        return
    r.close(reason)
    if sys.stdout is r.tees[0]:
        sys.stdout = r.streams[0]
    if sys.stderr is r.tees[1]:
        sys.stderr = r.streams[1]
    if sys.excepthook is r.hooks[2]:
        sys.excepthook = r.hooks[0]
    if threading.excepthook is r.hooks[3]:
        threading.excepthook = r.hooks[1]
    try:
        print(f"[strata] debug report: {r.path}" + (" (incomplete: it could not be written to the end)" if r.error else ""), flush=True)
    except (OSError, ValueError):
        pass


def engine_env(env: dict | None) -> dict | None:
    """The environment of the engine process: as it is without --debug."""
    if ACTIVE is None:
        return env
    out = dict(os.environ if env is None else env)
    asked = [k for k in LEVEL2_ENV if k not in out] if ACTIVE.level >= 2 else []
    out.update({k: LEVEL2_ENV[k] for k in asked})
    out.update(STRATA_DEBUG=str(ACTIVE.level), STRATA_DEBUG_PARENT="1", STRATA_DEBUG_SET=",".join(asked))
    return out


def engine_log():
    """For an engine whose config names no log file: a temporary one, so its messages reach the report. (writer, reader)"""
    if ACTIVE is None:
        return None
    try:
        fd, name = tempfile.mkstemp(prefix="strata-engine-", suffix=".log")
        w, rd = os.fdopen(fd, "a", encoding="utf-8"), open(name, "rb", buffering=0)
        try:
            os.unlink(name)                      # nothing is left behind; Windows keeps it until the server ends
        except OSError:
            atexit.register(lambda: Path(name).unlink(missing_ok=True))
        ACTIVE.follow(None, 0, rd)
        return w
    except OSError:
        return None


def engine_starting(exe: str, args: list, cwd, log, offset: int, env: dict | None) -> None:
    r = ACTIVE
    if r is None:
        return
    r.follow(log, offset)
    e = dict(os.environ if env is None else env)
    r.section("engine start", lambda: ["engine options: " + _args_words(args), *engine_facts(exe), "switches:",
                                       *("  " + x for x in env_facts(e, dict(os.environ), r.cfg))])
    if not r.models_said:
        r.models_said = True
        r.section("model files", lambda: model_facts(args, cwd))


def engine_ready(info: dict, max_context: int, seconds: float) -> None:
    if ACTIVE is not None:
        ACTIVE.counts["engine starts"] += 1
        ACTIVE.event("engine", f"READY after {seconds:.1f} s: context {max_context}; " +
                     " ".join(f"{k}={v}" for k, v in info.items() if v is not None))


def engine_gone(engine, proc, words, why: str = "") -> None:
    """The engine's output closed although nobody asked it to end: wait for its exit status, then write what is known."""
    r = ACTIVE
    if r is None or getattr(proc, "_strata_closing", False):
        return

    def go():
        try:
            rc = proc.wait(timeout=60)           # a core dump of a large process takes a while
        except Exception:                        # noqa: BLE001
            rc = None
        if getattr(proc, "_strata_closing", False):
            return
        time.sleep(0.3)
        r.failure("the engine ended", [words(rc) or "it has not exited: hung, or still writing a core dump", *([f"its last answer: {why}"] if why else [])])
    t = threading.Thread(target=go, daemon=True, name="strata-debug-gone")
    r.pending.append(t)
    t.start()


def engine_closing(proc) -> None:
    """The server is about to end this engine itself: its end is not a failure (unless it has ended already)."""
    if ACTIVE is not None and proc.poll() is None:
        proc._strata_closing = True
        ACTIVE.event("engine", "the server ends the engine")


def engine_start_failed(why: str, words: str) -> None:
    if ACTIVE is not None:
        ACTIVE.failure("the engine did not start", [why, words])


def request_started(rid: str, prompt: int, max_new, thinking, tools, sampling, images: bool, budget) -> None:
    if ACTIVE is None:
        return
    ACTIVE.counts["requests"] += 1
    keep = ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty", "presence_penalty", "frequency_penalty", "pcie_frac")
    s = " ".join(f"{k}={v}" for k in keep if isinstance(v := (sampling or {}).get(k), (int, float)))
    ACTIVE.event("request", f"{rid} asked: prompt {prompt} tokens, up to {max_new}, thinking {'on' if thinking else 'off'}"
                 f"{f' (budget {budget})' if budget else ''}, {len(tools or [])} tools{', images' if images else ''}; {s or 'default sampling'}")


def request_event(rid: str, what: str, outcome: str | None, queued: int, running: int) -> None:
    if ACTIVE is not None:
        ACTIVE.event("request", f"{rid} {what}{f' ({outcome})' if outcome else ''}; {queued} waiting, {running} running")


def request_done(row: dict) -> None:
    if ACTIVE is None:
        return
    ACTIVE.counts[f"requests ended: {row.get('finish')}"] += 1
    pm, dm, read = row.get("prompt_ms"), row.get("decode_ms"), row.get("prompt_read")
    off, acc = row.get("drafts_offered"), row.get("drafts_accepted")
    parts = [f"prompt {row.get('prompt_total')} tokens ({row.get('reused') or 0} from the cache, {read if read is not None else '?'} read)",
             f"read in {pm:.0f} ms" + (f" = {1000 * read / pm:.0f} tok/s" if read else "") if pm else "",
             f"first token after {row['first_engine_token_s']:.3f} s" if row.get("first_engine_token_s") is not None else "no token",
             f"{row.get('output_tokens')} tokens" + (f" in {dm:.0f} ms = {row.get('decode_tok_s')} tok/s" if dm else ""),
             f"drafts accepted {acc} of {off} ({100 * acc / off:.0f} %)" if off and acc is not None else "no drafts",
             f"expert cache hits {100 * row['hit_rate']:.1f} %" if row.get("hit_rate") is not None else "",
             f"over PCIe {100 * row['pcie_share']:.1f} %" if row.get("pcie_share") else "",
             f"experts from RAM {row.get('ram_blobs')}, from files {row.get('file_blobs')}" if row.get("ram_blobs") or row.get("file_blobs") else "",
             f"{row.get('duration_s')} s in all"]
    ACTIVE.event("request", f"{row.get('id')} done ({row.get('finish')}): " + ", ".join(p for p in parts if p))


_PATHS = {"/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses", "/v1/images/generations", "/v1/models", "/v1/vram",
          "/load", "/unload", "/settings", "/config", "/v1/completions", "/v1/embeddings"}


def http_error(path: str, code: int) -> None:
    if ACTIVE is not None:
        p = path.split("?")[0]
        ACTIVE.counts[f"HTTP {code} answers"] += 1
        ACTIVE.event("http", f"answered {code} on {p if p in _PATHS else 'another path'}")


def service_state(svc) -> list[str]:
    """Every request and slot of the server: states, counts and ages, no text."""
    out, now = [], time.time()
    with svc.status_lock:
        rows = [dict(r) for r in svc.terminal_requests.values()]
        s = svc.status
        out.append(f"busy {s.get('busy')}, waiting {s.get('queued')}, phase {s.get('phase') if s.get('busy') else 'idle'}, "
                   f"generated {s.get('generated')} of {s.get('max_tokens')}")
    for r in rows:
        out.append(f"request {r['id']}: {r['state']}, prompt {r.get('prompt_tokens')} tokens, since {now - r['queued_at']:.1f} s"
                   + (f", replica {r['replica']}" if "replica" in r else ""))
    eng = svc.engine
    p = getattr(eng, "progress", None)
    if p:
        out.append(f"prompt being read: {p[0]} of {p[1]} tokens")
    if getattr(eng, "batch", 0):
        out += ["slot " + " ".join(f"{k}={v}" for k, v in row.items()) for row in eng.slots_view()]
        out.append(f"slots busy {eng.slot_busy}, waiting for the control lines {eng.waiting}, for a slot {eng.admitting}")
    return out


def attach(svc) -> None:
    """The report follows this service from now on."""
    if ACTIVE is not None:
        ACTIVE.live = lambda: bool(svc.status.get("busy"))
        ACTIVE.state = lambda: service_state(svc)
