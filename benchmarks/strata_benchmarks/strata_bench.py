"""Suite `strata-bench`: Strata's own tools/strata_bench.py (chat, 4K / 16K prompt, agent session, optional --clients / --long) with the pinned
nonce STRATA_BENCH_NONCE=std1 and the frozen agent corpus benchmarks/corpus (STRATA_BENCH_AGENT_TEXT), so runs of different builds send the same
prompts and the same agent text.  Arguments after `strata-bench` go to tools/strata_bench.py unchanged (--config FILE, --out DIR, --gpu 0, --long ...).
A meta.json (protocol stdbench-v1, tool sha, corpus sha256, engine sha256, config) is written into --out."""
import json
import os
import subprocess
import sys
from pathlib import Path
from . import PROTOCOLS, protocol

NONCE = 'std1'


def main(rest):
    rest = [x for x in rest if x != '--']
    env = dict(os.environ, STRATA_BENCH_NONCE=NONCE, STRATA_BENCH_AGENT_TEXT=str(protocol.BENCH / 'corpus'))
    cmd = [sys.executable, str(protocol.REPO / 'tools/strata_bench.py')] + rest
    rc = subprocess.call(cmd, env=env, cwd=str(protocol.REPO))
    opt = lambda f: rest[rest.index(f) + 1] if f in rest and rest.index(f) + 1 < len(rest) else None
    out, cfgp = opt('--out'), opt('--config')
    if out:
        cfg = json.loads(Path(cfgp).read_text()) if cfgp and Path(cfgp).exists() else None
        Path(out).mkdir(parents=True, exist_ok=True)
        m = protocol.meta('strata-bench', PROTOCOLS['strata-bench'], family=(cfg or {}).get('dflash2', {}).get('family', 'unknown'),
                          engine=(cfg or {}).get('exe'), config=cfg or dict(args=rest), inputs_sha256=protocol.tree_sha256(protocol.BENCH / 'corpus'),
                          nonce=NONCE, corpus='benchmarks/corpus', command=cmd[2:], rc=rc)
        (Path(out) / 'meta.json').write_text(json.dumps(m, indent=1) + '\n')
    return rc
