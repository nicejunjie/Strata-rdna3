"""Social charts from context-sweep results: ONE image, columns prefill | decode on English prose | decode on Python code, 1 GPU and 2 GPUs as two lines.

  python -m strata_benchmarks chart --dir SWEEPS --out OUTDIR --release claude-20261207e-main [--hardware TEXT] [--source-note TEXT] [--panel-label TEXT]
SWEEPS holds <gpus>-<text> folders (1gpu-english, 1gpu-code, tp-english, tp-code: any <1gpu|tp>) written by `context-sweep`.  The model name, quant,
family, engine and lengths come from the results' meta.json, so the chart needs no per-model code.  Writes OUT/<name>.png/.svg, source-data.csv and
summary.md.  Style rules: quant name on top of every panel; draft acceptance shown once above each decode panel (pooled over 1 and 2 GPUs)."""
import argparse
import csv
import glob
import json
import statistics
import textwrap
from pathlib import Path
from . import chart_style as st, prompts, protocol
from .chart_style import BG, FG, MUTED, GRID, BLUE, GREEN, plt, Line2D

GPUS = (('1gpu', 1, BLUE, 'o'), ('tp', 2, GREEN, 's'))


def status(r):
    """pass / refusal / retrieval_error of one request (older result files: from the saved reply, else from retrieval_pass)."""
    if r.get('retrieval_status'):
        return r['retrieval_status']
    if 'content' in r:
        return prompts.classify_retrieval(r['content'])
    return 'pass' if r.get('retrieval_pass') else 'retrieval_error'


def retrieval_totals(cells):
    """(requests, retrieval ok, refusals, retrieval errors) over all cells."""
    cs = [c for v in cells.values() for c in v.values()]
    return tuple(sum(c[k] for c in cs) for k in ('trials', 'retrieval_ok', 'refusals', 'retrieval_errors'))


def short_note(cells):
    """', 1 reply ended early (233 of 256 tokens)' when the model stopped before the output length (the sweep keeps and flags it)."""
    sh = [x for v in cells.values() for c in v.values() for x in c['short']]
    return f', {len(sh)} repl{"y" if len(sh) == 1 else "ies"} ended early ({", ".join(sh)})' if sh else ''


def length_note(cells):
    """'all exact-length', or how many requests were not read at the length they stand for."""
    bad = sum(c['inexact'] for v in cells.values() for c in v.values())
    return f'{bad} NOT read at the exact length' if bad else 'all exact-length'


def acceptance_text(cells, key, lengths):
    """One text type's draft acceptance: the range of its cells, and accepted / proposed of all their drafts together."""
    cs = [cells[(key, gk)][n] for gk, *_ in GPUS for n in lengths]
    off = sum(c['offered'] for c in cs)
    acc = [c['acceptance'] for c in cs]
    return f'draft acceptance {min(acc):.0f}–{max(acc):.0f}% (pooled {100 * sum(c["accepted"] for c in cs) / off if off else 0:.0f}%)'


def drafter(folder):
    """[claude 12-21] the drafter a sweep folder really ran: the engine's own start line in engine.log (the server rewrites the
    config's args - a profile's drafting key replaced --mtp --spec 3 with DFlash2 spec 8), else meta.json's args."""
    a = []
    log = Path(folder) / 'engine.log'
    if log.exists():
        for line in log.read_text(errors='replace').splitlines():
            if 'engine started:' in line:
                a = line.split('engine started:', 1)[1].split(); break
    if not a:
        c = json.loads((Path(folder) / 'meta.json').read_text()).get('config') or {}
        a = (c.get('args') or []) + (c.get('user_args') or [])
    val = lambda k: a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else None
    spec, d = val('--spec'), val('--draft')
    name = 'DFlash2' if d == 'dflash2' else 'MTP' if '--mtp' in a else (d or 'none')
    return f'{name} ({spec} draft tokens)' if spec else name


def drafter_text(meta):
    """The drafter of one sweep folder, for each GPU count when they differ."""
    root = meta.get('_root')
    if not root:
        return 'see release notes'
    t = [drafter(Path(root) / f'{k}-english') for k, *_ in GPUS]
    return t[0] if len(set(t)) == 1 else ', '.join(f'{n} GPU{"s" if n > 1 else ""} {d}' for (_, n, *_), d in zip(GPUS, t))


def footer_retrieval(cells):
    n, ok, ref, err = retrieval_totals(cells)
    return f'retrieval {ok}/{n} (refusals {ref}, retrieval errors {err})'


def load(root):
    """{(text, gpus_key): {length: cell dict}} + meta of the first folder."""
    cells, meta = {}, None
    for text in ('english', 'code'):
        for key, *_ in GPUS:
            d = Path(root) / f'{key}-{text}'
            rows = {}
            for f in sorted(d.glob('n*-r*.json')):
                r = json.loads(f.read_text()); rows.setdefault(r['target'], []).append(r)
            if not rows:
                raise SystemExit(f'missing results in {d}')
            meta = meta or json.loads((d / 'meta.json').read_text())
            out = {}
            for n, rs in sorted(rows.items()):
                st_ = [status(r) for r in rs]
                s = [r['summary'] for r in rs]; med = lambda k: statistics.median(x[k] for x in s)
                off = sum(x['draft_offered'] or 0 for x in s); acc = sum(x['draft_accepted'] or 0 for x in s)
                out[n] = dict(prefill=med('prefill_tps'), pmin=min(x['prefill_tps'] for x in s), pmax=max(x['prefill_tps'] for x in s),
                              decode=med('decode_tps'), dmin=min(x['decode_tps'] for x in s), dmax=max(x['decode_tps'] for x in s),
                              ttft=med('ttft_s'), offered=off, accepted=acc, acceptance=100 * acc / off if off else 0.0,
                              tokens_per_window=med('tokens_per_window'), ms_per_window=med('ms_per_window'), trials=len(rs),
                              retrieval_ok=sum(x == 'pass' for x in st_), refusals=sum(x == 'refusal' for x in st_),
                              retrieval_errors=sum(x == 'retrieval_error' for x in st_),
                              short=[f"{r['usage']['completion_tokens']} of {r['meta']['output_tokens']} tokens at {klabel(n)}" for r in rs if not r['output_length_pass']],
                              inexact=sum(not r['exact_input_pass'] for r in rs),
                              ok=all(x == 'pass' for x in st_) and all(r['exact_input_pass'] and r['output_length_pass'] for r in rs))
            cells[(text, key)] = out
    return cells, dict(meta, _root=str(root))


def klabel(n):
    if n >= 1000 * 1024:   # a million-token prompt: 1M (exact 1,048,576) or ≈1M (a little under, to leave room for the answer)
        return '1M' if n == 1024 * 1024 else f'≈{n / 1024 / 1024:.0f}M'
    return f'{n // 1024}K' if n % 1024 == 0 else f'≈{round(n / 1024)}K'


def tick(n, lengths):
    """x tick at 1K, 4K, 16K, ... (powers of 4 within 1 %) and at the longest length."""
    q = n / 1024
    return n == lengths[-1] or any(abs(q / 4 ** k - 1) < .01 for k in range(12))


def axis(fig, W, x0, y, w, h, lengths, top, step, fmt):
    ax = fig.add_axes([x0 / W, y, w / W, h], facecolor=BG)
    ax.set_xscale('log', base=2)
    ax.set_xlim(lengths[0] * .88, lengths[-1] * 1.45)
    ax.set_ylim(0, top)
    ax.yaxis.set_major_locator(st.MultipleLocator(step))
    ts = [n for n in lengths if tick(n, lengths) and (n == lengths[-1] or n < lengths[-1] / 2.5)]   # no tick crowding the last one
    ax.set_xticks(ts, [klabel(n) for n in ts])
    ax.xaxis.set_minor_locator(st.NullLocator())
    ax.tick_params(length=0, pad=6, labelsize=12.5)
    ax.yaxis.set_major_formatter(st.FuncFormatter(fmt))
    ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    return ax


def nice_top(v, step):
    return step * -(-v * 1.12 // step)


def render(cells, meta, out, release, hardware, source_note, name, panel_label=None, note=None, date=None):
    lengths = sorted(cells[('english', '1gpu')])
    label, quant = meta['model'], meta.get('quant') or ''
    short = label.split()[-1] if quant else label
    W, H = 21.0, 8.6
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    fig.text(.052, .925, f'{label} · 1× / 2× RX 7900 XTX', size=30, weight='bold')
    fig.text(.052, .865, f'Engine Strata-rdna3 (release {release}) · prefill and decode, {klabel(lengths[0])} to {klabel(lengths[-1])} tokens of input · English prose vs Python code',
             size=16, color=MUTED)
    fig.text(.052, .825, hardware, size=13.5, color=MUTED)
    if date:  # every published chart carries its measurement date
        fig.text(.975, .955, f'Measured {date}', size=15, weight='bold', color=FG, ha='right', va='top',
                 bbox=dict(boxstyle='round,pad=0.4', fc='#1e293b', ec='#5eead4', lw=1.5))
    fig.legend(handles=[Line2D([0], [0], color=GREEN, lw=3, marker='s', label='2 GPUs (tensor parallel)'),
                        Line2D([0], [0], color=BLUE, lw=3, marker='o', label='1 GPU')],
               loc='center', bbox_to_anchor=(.5, .78), ncol=2, frameon=False, fontsize=15, labelcolor=FG, handlelength=2.2)
    y, h = .23, .43
    cols = (('prefill', 'Prefill · tokens / s', 1.25, 5.6), ('english', 'Decode · English prose · tokens / s', 7.95, 5.6),
            ('code', 'Decode · Python code · tokens / s', 14.65, 5.6))
    dmax = max(c['dmax'] for k, v in cells.items() for c in v.values())
    pmax = max(c['pmax'] for k, v in cells.items() for c in v.values())
    dstep = 50 if dmax > 150 else 25; pstep = 2000 if pmax > 9000 else 1000
    for key, head, x0, w in cols:
        fig.text(x0 / W, y + h + .085, head, size=15, weight='bold', color=FG)
        fig.text(x0 / W, y + h + .03, panel_label or quant or label, size=15, weight='bold', color=FG)
        if key == 'prefill':
            ax = axis(fig, W, x0, y, w, h, lengths, nice_top(pmax, pstep), pstep, lambda v, p: f'{v / 1000:.0f}K' if v else '0')
            ser = {g: [(cells[('english', gk)][n]['prefill'] + cells[('code', gk)][n]['prefill']) / 2 for n in lengths] for gk, g, *_ in GPUS}
        else:
            ax = axis(fig, W, x0, y, w, h, lengths, nice_top(dmax, dstep), dstep, lambda v, p: f'{v:,.0f}')
            ser = {g: [cells[(key, gk)][n]['decode'] for n in lengths] for gk, g, *_ in GPUS}
            for gk, g, color, _ in GPUS:
                ax.fill_between(lengths, [cells[(key, gk)][n]['dmin'] for n in lengths], [cells[(key, gk)][n]['dmax'] for n in lengths], color=color, alpha=.18, lw=0)
            acc_text = acceptance_text(cells, key, lengths)
            if panel_label:   # a long panel label fills the label row: the acceptance line goes into the panel's top right corner
                ax.text(.98, .97, acc_text, transform=ax.transAxes, size=12, color=MUTED, weight='bold', ha='right', va='top',
                        bbox=dict(facecolor=BG, edgecolor='none', alpha=.8, pad=1), zorder=7)
            else:
                fig.text((x0 + w) / W, y + h + .03, acc_text, size=12, color=MUTED, weight='bold', ha='right')
        for gk, g, color, marker in GPUS:
            ax.plot(lengths, ser[g], color=color, lw=2.6, marker=marker, ms=5)
        for gk, g, color, marker in GPUS:
            st.label_extremes(ax, lengths, ser[g], color, lambda v: f'{v:,.0f}', ser[3 - g])
    n_req = retrieval_totals(cells)[0]
    tr = sorted({c['trials'] for v in cells.values() for c in v.values()}, reverse=True)
    one = sorted({n for v in cells.values() for n, c in v.items() if c['trials'] < tr[0]})
    trials = f'medians of {tr[0]} trials' + (f' ({", ".join(klabel(n) for n in one)}: {"/".join(map(str, tr[1:]))} trial{"s" if tr[-1] > 1 else ""})' if one else '')
    thing = 'audit reference numbers' if meta.get('prompt_set') == 'v2' else 'codes'   # [claude 12-20] the footer names the prompt set's task
    notes = [f'Strata-rdna3 {release} · all experts computed (no expert skipping) · INT8 KV · no prompt cache · {trials} · band: trial range · '
             f'{meta["output_tokens"]} output tokens · speculative drafting: {drafter_text(meta)}',
             f'{n_req} requests: {length_note(cells)}{short_note(cells)}; {footer_retrieval(cells)}; a refusal is the model declining to repeat the {thing}, not an engine error',
             f'Prompts: N tokens of synthetic warehouse records + 3 hidden {thing}. Task: return the {thing}, then write an inventory-auditing guide (English prose) or a Python module (code).',
             'Prefill = mean of the two prompt types. Draft acceptance = accepted / proposed over 1 and 2 GPUs and all lengths; code is more predictable, so decode is faster · '
             + source_note]
    if note:   # a long note wraps; each line of it is one footer line
        notes[2:2] = textwrap.wrap(note, 170)
    ys = [.02 + .025 * k for k in range(len(notes))][::-1]
    for yy, t in zip(ys, notes):
        fig.text(.052, yy, t, size=11.5, color=MUTED)
    fig.text(.5, max(.145, ys[0] + .028), 'INPUT LENGTH · TOKENS', ha='center', size=13, color=MUTED)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for ext in ('png', 'svg'):
        p = out / f'{name}.{ext}'; fig.savefig(p, dpi=150, facecolor=BG); files.append(p)
    plt.close(fig)
    return files, lengths


def write_tables(cells, meta, out, lengths):
    with (out / 'source-data.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['text', 'gpus', 'input_tokens', 'prefill_tps', 'prefill_min', 'prefill_max', 'decode_tps', 'decode_min', 'decode_max', 'ttft_s',
                    'draft_offered', 'draft_accepted', 'acceptance_pct', 'tokens_per_window', 'ms_per_window', 'trials', 'checks_pass', 'retrieval_ok', 'refusals', 'retrieval_errors'])
        for text in ('english', 'code'):
            for gk, g, *_ in GPUS:
                for n in lengths:
                    c = cells[(text, gk)][n]
                    w.writerow([text, g, n, round(c['prefill'], 1), round(c['pmin'], 1), round(c['pmax'], 1), round(c['decode'], 1), round(c['dmin'], 1),
                                round(c['dmax'], 1), round(c['ttft'], 3), c['offered'], c['accepted'], round(c['acceptance'], 1), round(c['tokens_per_window'], 2),
                                round(c['ms_per_window'], 2), c['trials'], c['ok'], c['retrieval_ok'], c['refusals'], c['retrieval_errors']])
    md = [f'# {meta["model"]} context sweep ({meta["protocol"]}, engine sha256 {(meta["engine_sha256"] or "?")[:16]})', '']
    for text in ('english', 'code'):
        md += [f'## {text}', '', '| input | ' + ' | '.join(f'{g} GPU {m}' for gk, g, *_ in GPUS for m in ('decode', 'prefill', 'TTFT s', 'tok/window')) + ' |',
               '|---|' + '---|' * 8]
        for n in lengths:
            md.append(f'| {n} | ' + ' | '.join(f'{cells[(text, gk)][n][k]:.{d}f}' for gk, g, *_ in GPUS
                                                for k, d in (('decode', 1), ('prefill', 0), ('ttft', 2), ('tokens_per_window', 2))) + ' |')
        md.append('')
    (out / 'summary.md').write_text('\n'.join(md) + '\n')


def main(rest):
    ap = argparse.ArgumentParser(prog='strata_benchmarks chart', description=__doc__)
    ap.add_argument('--dir', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--release', default='unknown'); ap.add_argument('--name', default='context-sweep-combined')
    ap.add_argument('--hardware', default='2× / 1× RX 7900 XTX · 24 GiB/card · Ryzen 9 9950X3D2 · 128 GB DDR5-6000 · PCIe 4.0 x8')
    ap.add_argument('--source-note', default='github.com/nicejunjie/Strata-rdna3')
    ap.add_argument('--panel-label', help='text above every panel (default: the quant name, else the model label), e.g. "Qwen4-35B-A3B UD-Q4_K_M"')
    ap.add_argument('--date', help='measurement date stamped on the chart (default: the one in the results; needed when they have none)')
    ap.add_argument('--note', help='one more footer line (e.g. the run configs of the long cells)')
    a = ap.parse_args(rest)
    cells, meta = load(a.dir)
    files, lengths = render(cells, meta, a.out, a.release, a.hardware, a.source_note, a.name, a.panel_label, a.note, protocol.measured([meta], a.date))
    write_tables(cells, meta, a.out, lengths)
    print('\n'.join(str(p) for p in files + [a.out / 'source-data.csv', a.out / 'summary.md']))
    return 0
