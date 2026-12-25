"""Shared plumbing: stream a chat request, start / stop a Strata server from a run config, wait for it."""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from .protocol import REPO


def stream_chat(base, body, key='', timeout=3600):
    """One streamed request -> dict(ttft_s, wall_s, content, timings, usage).  ttft = first non-empty content or reasoning piece."""
    t = time.monotonic(); first = None; content = []; timings = {}; usage = {}
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    r = urllib.request.Request(base.rstrip('/') + '/v1/chat/completions', data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith('data:'):
                continue
            d = line[5:].strip()
            if d == '[DONE]':
                break
            e = json.loads(d)
            if 'error' in e:
                raise RuntimeError(e)
            timings = e.get('timings', timings); usage = e.get('usage') or usage
            for ch in e.get('choices', []):
                dl = ch.get('delta', {}); txt = (dl.get('content') or '') + (dl.get('reasoning_content') or '')
                if txt:
                    if first is None:
                        first = time.monotonic() - t
                    content.append(dl.get('content') or '')
    return dict(ttft_s=first, wall_s=time.monotonic() - t, content=''.join(content), timings=timings, usage=usage)


def server_python(cfg):
    """[claude 12-18] the Python that runs serve/server.py when none is given: this one if it has the server's modules (regex),
    else the venv of the config's `cwd` (the engine's source checkout).  A system Python without `regex` made the server exit at
    load ("server exited during load")."""
    import importlib.util
    if importlib.util.find_spec('regex') is not None:
        return sys.executable
    for base in [cfg.get('cwd'), str(Path(__file__).resolve().parents[2])]:
        if base:
            v = Path(base) / '.venv' / 'bin' / 'python'
            if v.exists():
                return str(v)
    return sys.executable


class Server:
    """`with Server(config_dict, port, out_dir, python=...) as base:` starts serve/server.py of this repo with the run config and stops it."""

    def __init__(self, cfg, port, out, python=None, src=None):
        self.cfg, self.port, self.out, self.python = cfg, port, Path(out), python or server_python(cfg)
        self.src = Path(src) if src else REPO   # the Strata source whose serve/server.py runs the model (a model family may need a newer one)
        self.proc = None

    def __enter__(self):
        self.cfg.setdefault('log', str(self.out / 'engine.log'))   # the engine's own log next to the results
        # [claude 12-21] the config's "gpu" becomes the engine's --gpu, which overrides the caller's HIP/CUDA_VISIBLE_DEVICES: a
        # one-card run started on card 1 (a GPU lock exporting HIP_VISIBLE_DEVICES=1) silently ran on card 0 next to
        # another job.  One visible card named by the caller wins over a one-card "gpu" in the config.
        vis = os.environ.get('HIP_VISIBLE_DEVICES') or os.environ.get('CUDA_VISIBLE_DEVICES') or ''
        g = self.cfg.get('gpu')
        if vis.strip().isdigit() and isinstance(g, list) and len(g) == 1 and g[0] != int(vis):
            print(f'runner: config gpu {g} -> [{int(vis)}] (the caller made only card {int(vis)} visible)', flush=True)
            self.cfg['gpu'] = [int(vis)]
        path = self.out / 'resolved-config.json'
        path.write_text(json.dumps(self.cfg, indent=1) + '\n')
        with (self.out / 'server.log').open('w') as log:
            self.proc = subprocess.Popen([self.python, str(self.src / 'serve/server.py'), '--engine', 'strata', '--config', str(path), '--port', str(self.port)],
                                         cwd=str(self.src), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return self._loaded()
        except BaseException:   # `with` does not call __exit__ when __enter__ raises: the engine would keep the card
            self.__exit__()
            raise

    def _loaded(self, limit_s=900):
        base = f'http://127.0.0.1:{self.port}'
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError('server exited during load (see server.log)')
            if time.time() - t0 > limit_s:
                raise TimeoutError('server load')
            try:
                h = json.load(urllib.request.urlopen(base + '/health', timeout=5))
                if h.get('service') == 'strata' and h.get('loaded'):
                    break
            except Exception:
                pass
            time.sleep(3)
        self.load_s = time.time() - t0
        return base

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)   # the server is gone: whatever is left of its group (the engine) goes too
            except (ProcessLookupError, PermissionError):
                pass
        elif self.proc:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL); self.proc.wait()


def resolve_config(path, exe=None, port=None, extra_args=(), no_conversation_cache=True):
    """The run config as the sweep starts it: exe override, port, no prompt reuse of any kind (the protocol is 'no prompt cache'):
    the conversation cache off AND the live session's prompt checkpoints off (--prompt-cache 0).  --conversation-cache-mib 0
    alone only drops parked conversations: a 1-GPU engine still resumed a longer prompt from its mid-prompt checkpoint of the
    previous one (frozen prompts of different lengths share their first records), e.g. 196608 after 98304 = 32768 reused."""
    cfg = json.loads(Path(path).read_text())
    if exe:
        cfg['exe'] = str(exe)
    if port:
        cfg['port'] = port
    if no_conversation_cache and '--conversation-cache-mib' not in cfg['args']:
        cfg['args'] = list(cfg['args']) + ['--conversation-cache-mib', '0']
    if no_conversation_cache and '--prompt-cache' not in cfg['args']:
        cfg['args'] = list(cfg['args']) + ['--prompt-cache', '0']
    for x in extra_args:
        cfg['args'] = list(cfg['args']) + x.split(None, 1)
    return cfg
