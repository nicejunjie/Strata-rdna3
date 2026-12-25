"""Provenance block recorded in every result JSON: protocol id, tool git sha, prompt/corpus sha256, engine sha256, config."""
import datetime
import hashlib
import subprocess
from pathlib import Path

PKG = Path(__file__).resolve().parent
BENCH = PKG.parent                       # <repo>/benchmarks
REPO = BENCH.parent


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def tool_git_sha():
    """HEAD of the repo holding this package (+modified-tool-files when benchmarks/ has uncommitted changes; in a vendored copy this is the host repo's HEAD and tool_pinned_source names the Strata-rdna3 commit)."""
    try:
        run = lambda *a: subprocess.run(['git', '-C', str(REPO), *a], capture_output=True, text=True, timeout=15).stdout.strip()
        sha = run('rev-parse', 'HEAD')
        if not sha:
            return 'unknown'
        dirty = run('status', '--porcelain', '--', 'benchmarks')
        return sha + ('+modified-tool-files' if dirty else '')
    except Exception:
        return 'unknown'


def pinned_source():
    p = BENCH / 'PINNED.txt'
    return p.read_text().strip().splitlines()[0] if p.exists() else None


def texts_sha256(texts):
    """One digest over a set of prompt texts (order-independent)."""
    h = hashlib.sha256()
    for t in sorted(hashlib.sha256(x.encode()).hexdigest() for x in texts):
        h.update(t.encode())
    return h.hexdigest()


def tree_sha256(folder):
    """Digest of a folder's files (relative path + content), for the agent corpus."""
    h = hashlib.sha256()
    for p in sorted(Path(folder).rglob('*')):
        if p.is_file():
            h.update(str(p.relative_to(folder)).encode()); h.update(sha256_file(p).encode())
    return h.hexdigest()


def meta(suite, protocol, *, family, engine=None, config=None, inputs_sha256=None, **extra):
    exe = Path(engine) if engine else None
    return dict(measured=datetime.date.today().isoformat(), protocol=protocol, suite=suite, family=family, tool_git_sha=tool_git_sha(), tool_pinned_source=pinned_source(),
                inputs_sha256=inputs_sha256, engine=str(exe) if exe else None,
                engine_sha256=sha256_file(exe) if exe and exe.exists() else None, config=config, **extra)


def measured(metas, date=None):
    """The date a chart is stamped with: `date` when given, else the newest one in the results.  Results without one (before it was
    recorded) need it given: today is when the chart is drawn, not when it was measured."""
    dates = [m.get('measured') for m in metas]
    if not date and not all(dates):
        raise SystemExit('these results do not say when they were measured: give --date YYYY-MM-DD')
    return date or max(dates)


def validate(m):
    """AssertionError when a result's metadata block lacks a required field."""
    for k in ('protocol', 'suite', 'family', 'tool_git_sha', 'inputs_sha256', 'config'):
        assert m.get(k), k
    assert 'engine_sha256' in m
    return m
