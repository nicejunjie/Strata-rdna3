"""Social charts from context-sweep results: ONE image, columns prefill | decode on English prose | decode on Python code, 1 GPU and 2 GPUs as two lines.

  python -m strata_benchmarks chart --dir SWEEPS --out OUTDIR --release claude-20261207e-main [--hardware TEXT] [--source-note TEXT]
SWEEPS holds <gpus>-<text> folders (1gpu-english, 1gpu-code, tp-english, tp-code: any <1gpu|tp>) written by `context-sweep`.  The model name, quant,
family, engine and lengths come from the results' meta.json, so the chart needs no per-model code.  Writes OUT/<name>.png/.svg, source-data.csv and
summary.md.  Style rules: quant name on top of every panel; draft acceptance shown once above each decode panel (pooled over 1 and 2 GPUs)."""
import argparse
import csv
import glob
import json
import statistics
from pathlib import Path
from . import chart_style as st
from .chart_style import BG, FG, MUTED, GRID, BLUE, GREEN, plt, Line2D

GPUS = (('1gpu', 1, BLUE, 'o'), ('tp', 2, GREEN, 's'))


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
                s = [r['summary'] for r in rs]; med = lambda k: statistics.median(x[k] for x in s)
                off = sum(x['draft_offered'] or 0 for x in s); acc = sum(x['draft_accepted'] or 0 for x in s)
                out[n] = dict(prefill=med('prefill_tps'), pmin=min(x['prefill_tps'] for x in s), pmax=max(x['prefill_tps'] for x in s),
                              decode=med('decode_tps'), dmin=min(x['decode_tps'] for x in s), dmax=max(x['decode_tps'] for x in s),
                              ttft=med('ttft_s'), offered=off, accepted=acc, acceptance=100 * acc / off if off else 0.0,
                              tokens_per_window=med('tokens_per_window'), ms_per_window=med('ms_per_window'), trials=len(rs),
                              ok=all(r['retrieval_pass'] for r in rs) and all(r['exact_input_pass'] and r['output_length_pass'] for r in rs))
            cells[(text, key)] = out
    return cells, meta


def klabel(n):
    return f'{n // 1024}K' if n % 1024 == 0 else f'≈{round(n / 1024)}K'


def axis(fig, W, x0, y, w, h, lengths, top, step, fmt):
    ax = fig.add_axes([x0 / W, y, w / W, h], facecolor=BG)
    ax.set_xscale('log', base=2)
    ax.set_xlim(lengths[0] * .88, lengths[-1] * 1.15)
    ax.set_ylim(0, top)
    ax.yaxis.set_major_locator(st.MultipleLocator(step))
    ax.set_xticks([n for n in lengths if n in (1024, 4096, 16384) or n == lengths[-1]], [klabel(n) for n in lengths if n in (1024, 4096, 16384) or n == lengths[-1]])
    ax.xaxis.set_minor_locator(st.NullLocator())
    ax.tick_params(length=0, pad=6, labelsize=12.5)
    ax.yaxis.set_major_formatter(st.FuncFormatter(fmt))
    ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    return ax


def nice_top(v, step):
    return step * -(-v * 1.12 // step)


def render(cells, meta, out, release, hardware, source_note, name):
    lengths = sorted(cells[('english', '1gpu')])
    label, quant = meta['model'], meta.get('quant') or ''
    short = label.split()[-1] if quant else label
    W, H = 21.0, 8.6
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    fig.text(.052, .925, f'{label} on RX 7900 XTX', size=30, weight='bold')
    fig.text(.052, .865, f'Prefill and decode, {klabel(lengths[0])} to {klabel(lengths[-1])} tokens of input · decode with speculative drafting: English prose vs Python code',
             size=16, color=MUTED)
    fig.text(.052, .825, hardware, size=13.5, color=MUTED)
    fig.legend(handles=[Line2D([0], [0], color=GREEN, lw=3, marker='s', label='2 GPUs (tensor parallel)'),
                        Line2D([0], [0], color=BLUE, lw=3, marker='o', label='1 GPU')],
               loc='center', bbox_to_anchor=(.5, .765), ncol=2, frameon=False, fontsize=15, labelcolor=FG, handlelength=2.2)
    y, h = .2, .45
    cols = (('prefill', 'Prefill · tokens / s', 1.25, 5.6), ('english', 'Decode · English prose · tokens / s', 7.95, 5.6),
            ('code', 'Decode · Python code · tokens / s', 14.65, 5.6))
    dmax = max(c['dmax'] for k, v in cells.items() for c in v.values())
    pmax = max(c['pmax'] for k, v in cells.items() for c in v.values())
    dstep = 50 if dmax > 150 else 25; pstep = 2000 if pmax > 9000 else 1000
    for key, head, x0, w in cols:
        fig.text(x0 / W, y + h + .085, head, size=15, weight='bold', color=FG)
        fig.text(x0 / W, y + h + .03, quant or label, size=15, weight='bold', color=FG)
        if key == 'prefill':
            ax = axis(fig, W, x0, y, w, h, lengths, nice_top(pmax, pstep), pstep, lambda v, p: f'{v / 1000:.0f}K' if v else '0')
            ser = {g: [cells[('english', gk)][n]['prefill'] for n in lengths] for gk, g, *_ in GPUS}
            ser = {g: [(cells[('english', gk)][n]['prefill'] + cells[('code', gk)][n]['prefill']) / 2 for n in lengths] for gk, g, *_ in GPUS}
        else:
            ax = axis(fig, W, x0, y, w, h, lengths, nice_top(dmax, dstep), dstep, lambda v, p: f'{v:,.0f}')
            ser = {g: [cells[(key, gk)][n]['decode'] for n in lengths] for gk, g, *_ in GPUS}
            for gk, g, color, _ in GPUS:
                ax.fill_between(lengths, [cells[(key, gk)][n]['dmin'] for n in lengths], [cells[(key, gk)][n]['dmax'] for n in lengths], color=color, alpha=.18, lw=0)
            acc = [cells[(key, gk)][n]['acceptance'] for gk, *_ in GPUS for n in lengths]
            fig.text((x0 + w) / W, y + h + .03, f'draft acceptance {min(acc):.0f}–{max(acc):.0f}% (mean {sum(acc) / len(acc):.0f}%)', size=12,
                     color=MUTED, weight='bold', ha='right')
        for gk, g, color, marker in GPUS:
            ax.plot(lengths, ser[g], color=color, lw=2.6, marker=marker, ms=5)
        for gk, g, color, marker in GPUS:
            st.label_extremes(ax, lengths, ser[g], color, lambda v: f'{v:,.0f}', ser[3 - g])
    fig.text(.5, .125, 'INPUT LENGTH · TOKENS', ha='center', size=13, color=MUTED)
    n_req = sum(c['trials'] for v in cells.values() for c in v.values()); bad = sum(c['trials'] for v in cells.values() for c in v.values() if not c['ok'])
    notes = [f'Strata-rdna3 (release {release}) · all experts computed (no expert skipping) · INT8 KV · no prompt cache · medians of {meta["repeats"]} trials · band: trial range · '
             f'{meta["output_tokens"]} output tokens · {n_req} requests, {n_req - bad} pass the exact-length and retrieval checks',
             'Prompts: N tokens of synthetic warehouse records + 3 hidden codes (every reply retrieval-checked). Task: return the codes, then write an inventory-auditing guide '
             '(English prose) or a Python inventory-auditing module (Python code). Prefill = mean of the two prompt types (same input length)',
             'Draft acceptance = draft tokens accepted / proposed over 1 and 2 GPUs and all lengths. Code is more predictable, so more drafts are accepted and decode is faster · '
             + source_note]
    for yy, t in zip((.075, .05, .025), notes):
        fig.text(.052, yy, t, size=11.5, color=MUTED)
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
                    'draft_offered', 'draft_accepted', 'acceptance_pct', 'tokens_per_window', 'ms_per_window', 'trials', 'checks_pass'])
        for text in ('english', 'code'):
            for gk, g, *_ in GPUS:
                for n in lengths:
                    c = cells[(text, gk)][n]
                    w.writerow([text, g, n, round(c['prefill'], 1), round(c['pmin'], 1), round(c['pmax'], 1), round(c['decode'], 1), round(c['dmin'], 1),
                                round(c['dmax'], 1), round(c['ttft'], 3), c['offered'], c['accepted'], round(c['acceptance'], 1), round(c['tokens_per_window'], 2),
                                round(c['ms_per_window'], 2), c['trials'], c['ok']])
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
    a = ap.parse_args(rest)
    cells, meta = load(a.dir)
    files, lengths = render(cells, meta, a.out, a.release, a.hardware, a.source_note, a.name)
    write_tables(cells, meta, a.out, lengths)
    print('\n'.join(str(p) for p in files + [a.out / 'source-data.csv', a.out / 'summary.md']))
    return 0
