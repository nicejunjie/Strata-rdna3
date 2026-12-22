"""One big chart for several quantizations of one model: a row per sweep folder, columns prefill | decode on English prose | decode on
Python code, 1 GPU and 2 GPUs as two lines in every panel (the Flash-Next combined layout).

  python -m strata_benchmarks chart-multi --row SWEEPS[=LABEL[=RELEASE]] [--row ...] --out OUTDIR --title TEXT [--date YYYY-MM-DD] [--note TEXT]

Each SWEEPS folder is what `chart` reads (<1gpu|tp>-<english|code> folders written by `context-sweep`).  Rows share one y scale per column, so
quantizations compare by eye.  Style rules as `chart`: the quant name on top of every panel, draft acceptance once per decode panel (pooled over
1 and 2 GPUs), min / max labels, "Measured <date>"."""
import argparse
import textwrap
from pathlib import Path
from . import chart as ch, chart_style as st
from .chart_style import BG, FG, MUTED, BLUE, GREEN, plt, Line2D

GPUS = ch.GPUS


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
        c = __import__('json').loads((Path(folder) / 'meta.json').read_text()).get('config') or {}
        a = (c.get('args') or []) + (c.get('user_args') or [])
    val = lambda k: a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else None
    spec, d = val('--spec'), val('--draft')
    name = 'DFlash2' if d == 'dflash2' else 'MTP' if '--mtp' in a else (d or 'none')
    return f'{name} ({spec} draft tokens)' if spec else name


def drafting(rows):
    per = []
    for _, _, _, meta in rows:
        root = meta.get('_root')
        per.append(tuple(drafter(Path(root) / f'{k}-english') for k, *_ in GPUS) if root else None)
    if not per or None in per:
        return 'see release notes'
    one = lambda t: t[0] if len(set(t)) == 1 else ', '.join(f'{n} GPU{"s" if n > 1 else ""} {d}' for (_, n, *_), d in zip(GPUS, t))
    if len(set(per)) == 1:
        return one(per[0])
    return ' · '.join(f'{label}: {one(t)}' for (label, *_), t in zip(rows, per))


def render(rows, out, name, title, subtitle, hardware, notes_extra, date):
    """rows: [(label, release, cells, meta)]"""
    lengths = sorted(set.intersection(*(set(c[('english', '1gpu')]) for _, _, c, _ in rows)))
    W = 21.0
    R = len(rows)
    allc = [c for _, _, cells, _ in rows for v in cells.values() for n, c in v.items() if n in lengths]
    tr = sorted({c['trials'] for c in allc}, reverse=True)
    out_tokens = rows[0][3]['output_tokens']
    rel = ' · '.join(f'{label}: {release}' for label, release, _, _ in rows)
    retr = ' · '.join(f'{label} {ch.footer_retrieval(cells)}' for label, _, cells, _ in rows)
    thing = 'audit reference numbers' if rows[0][3].get('prompt_set') == 'v2' else 'codes'   # [claude 12-20] the footer names the prompt set's task
    notes = [f'Strata-rdna3 · {rel} · all experts computed (no expert skipping) · INT8 KV · no prompt cache · medians of {tr[0]} trials · '
             f'band: trial range · {out_tokens} output tokens · speculative drafting: {drafting(rows)}',
             f'{retr}; a refusal is the model declining to repeat the {thing}, not an engine error']
    notes += list(notes_extra)
    notes += [f'Prompts: N tokens of synthetic warehouse records + 3 hidden {thing}. Task: return the {thing}, then write an inventory-auditing guide '
              '(English prose) or a Python module (code).',
              'Prefill = mean of the two prompt types. Draft acceptance = accepted / proposed over 1 and 2 GPUs and all lengths; code is more '
              'predictable, so decode is faster · github.com/nicejunjie/Strata-rdna3']
    notes = [w for t in notes for w in textwrap.wrap(t, 175)]   # every footer line fits the width
    H = 3.6 + 3.55 * R + .26 * len(notes)   # footer lines + 0.5 in under the last row for the axis title
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    top = lambda inch: 1 - inch / H   # figure fraction from the top, in inches
    fig.text(.052, top(.55), title, size=30, weight='bold', va='center')
    fig.text(.052, top(1.08), subtitle, size=16, color=MUTED, va='center')
    fig.text(.052, top(1.45), hardware, size=13.5, color=MUTED, va='center')
    if date:
        fig.text(.975, top(.35), f'Measured {date}', size=15, weight='bold', color=FG, ha='right', va='top',
                 bbox=dict(boxstyle='round,pad=0.4', fc='#1e293b', ec='#5eead4', lw=1.5))
    cols = (('prefill', 'Prefill · tokens / s', 1.25, 5.6), ('english', 'Decode · English prose · tokens / s', 7.95, 5.6),
            ('code', 'Decode · Python code · tokens / s', 14.65, 5.6))
    for key, head, x0, w in cols:
        fig.text(x0 / W, top(2.05), head, size=15, weight='bold', color=FG, va='center')
    fig.legend(handles=[Line2D([0], [0], color=GREEN, lw=3, marker='s', label='2 GPUs (tensor parallel)'),
                        Line2D([0], [0], color=BLUE, lw=3, marker='o', label='1 GPU')],
               loc='center', bbox_to_anchor=(.5, top(2.55)), ncol=2, frameon=False, fontsize=15, labelcolor=FG, handlelength=2.2)
    dmax = max(c['dmax'] for c in allc); pmax = max(c['pmax'] for c in allc)
    dstep = 100 if dmax > 300 else 50 if dmax > 150 else 25
    dtop = (dstep // 2) * -(-dmax * 1.05 // (dstep // 2))   # [claude 12-21] owner: decode top just above the highest trial (+5 %, half-step grid), not +12 % to a whole step
    pstep = 3000 if pmax > 12000 else 2000 if pmax > 9000 else 1000
    ph = 2.55 / H   # panel height
    for i, (label, release, cells, meta) in enumerate(rows):
        y = top(3.0 + 3.55 * i + 3.05)   # panel bottom
        for key, head, x0, w in cols:
            fig.text(x0 / W, y + ph + .14 / H * 2.2, label, size=15, weight='bold', color=FG)
            if key == 'prefill':
                ax = ch.axis(fig, W, x0, y, w, ph, lengths, ch.nice_top(pmax, pstep), pstep,
                             lambda v, p: f'{v / 1000:.0f}K' if v else '0')
                ser = {g: [(cells[('english', gk)][n]['prefill'] + cells[('code', gk)][n]['prefill']) / 2 for n in lengths] for gk, g, *_ in GPUS}
            else:
                ax = ch.axis(fig, W, x0, y, w, ph, lengths, dtop, dstep, lambda v, p: f'{v:,.0f}')
                ser = {g: [cells[(key, gk)][n]['decode'] for n in lengths] for gk, g, *_ in GPUS}
                for gk, g, color, _ in GPUS:
                    ax.fill_between(lengths, [cells[(key, gk)][n]['dmin'] for n in lengths], [cells[(key, gk)][n]['dmax'] for n in lengths],
                                    color=color, alpha=.18, lw=0)
                acc = [cells[(key, gk)][n]['acceptance'] for gk, *_ in GPUS for n in lengths]
                fig.text((x0 + w) / W, y + ph + .14 / H * 2.2, f'draft acceptance {min(acc):.0f}–{max(acc):.0f}% (mean {sum(acc) / len(acc):.0f}%)',
                         size=12, color=MUTED, weight='bold', ha='right')
            for gk, g, color, marker in GPUS:
                ax.plot(lengths, ser[g], color=color, lw=2.6, marker=marker, ms=5)
            for gk, g, color, marker in GPUS:
                st.label_extremes(ax, lengths, ser[g], color, lambda v: f'{v:,.0f}', ser[3 - g])
    for k, t in enumerate(notes):
        fig.text(.052, (.3 + .26 * (len(notes) - 1 - k)) / H, t, size=11.5, color=MUTED)
    fig.text(.5, (.3 + .26 * len(notes) + .2) / H, 'INPUT LENGTH · TOKENS', ha='center', size=13, color=MUTED)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for ext in ('png', 'svg'):
        p = out / f'{name}.{ext}'; fig.savefig(p, dpi=150, facecolor=BG); files.append(p)
    plt.close(fig)
    return files, lengths


def main(rest):
    ap = argparse.ArgumentParser(prog='strata_benchmarks chart-multi', description=__doc__)
    ap.add_argument('--row', action='append', required=True, help='SWEEPS[=LABEL[=RELEASE]] (LABEL default: the quant in meta.json)')
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--name', default='context-sweep-multi')
    ap.add_argument('--title', required=True); ap.add_argument('--subtitle', default=None)
    ap.add_argument('--hardware', default='2× / 1× RX 7900 XTX · 24 GiB/card · Ryzen 9 9950X3D2 · 128 GB DDR5-6000 (2×64 GB) · PCIe 4.0 x8')
    ap.add_argument('--date', default=__import__('datetime').date.today().isoformat())
    ap.add_argument('--note', action='append', default=[], help='one more footer paragraph (wrapped)')
    a = ap.parse_args(rest)
    rows = []
    for spec in a.row:
        parts = spec.split('=')
        cells, meta = ch.load(parts[0]); meta = dict(meta, _root=parts[0])
        rows.append((parts[1] if len(parts) > 1 and parts[1] else (meta.get('quant') or meta['model']),
                     parts[2] if len(parts) > 2 else 'unknown', cells, meta))
    lengths = sorted(set.intersection(*(set(c[('english', '1gpu')]) for _, _, c, _ in rows)))
    sub = a.subtitle or (f'Prefill and decode, {ch.klabel(lengths[0])} to {ch.klabel(lengths[-1])} tokens of input · '
                         'decode with speculative drafting: English prose vs Python code')
    files, _ = render(rows, a.out, a.name, a.title, sub, a.hardware, a.note, a.date)
    for f in files:
        print(f)


if __name__ == '__main__':
    import sys
    main(sys.argv[1:])
