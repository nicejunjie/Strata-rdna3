"""Several conversations at once on one engine: total output tok/s and the same-work speedup against the number of streams.

  python -m strata_benchmarks chart-multistream --run MS.json=LABEL [--run ...] --out OUTDIR --title TEXT [--date YYYY-MM-DD]
         [--subtitle TEXT] [--hardware TEXT] [--note TEXT]

MS.json is what the multi-stream harness (ms.py) writes: a solo phase ("S": every prompt alone, one at a time) and rounds of N
prompts sent at once ("C<N>").  Two panels:
  left : total output tok/s (completion tokens / wall time of the round) at 1..N streams; 1 = the solo serial rate
  right: x solo = that total / the serial solo rate of exactly the same requests (the same work: a prompt mix that decodes
         slower alone does not read as a dip)
Every point carries the exactness check: each concurrent reply must equal the same prompt's solo reply ("identical k/k")."""
import argparse
import json
import textwrap
from pathlib import Path
from . import protocol
from .chart_style import BG, FG, MUTED, GRID, BLUE, GREEN, plt, Line2D

COLORS = [BLUE, GREEN, '#ffb86b', '#ff7aa8']


def load(path):
    d = json.loads(Path(path).read_text())
    s = d['summary']
    ns = sorted(int(k[1:]) for k in s if k[:1] == 'C' and k[1:].isdigit())
    pts = [(1, s['solo_serial_tps'], 1.0, f"{s.get('solo_n', 0)}/{s.get('solo_n', 0)}")]
    for n in ns:
        c = s['C%d' % n]
        pts.append((n, c['agg_tps'], c.get('x_solo'), c.get('identical', '?')))
    return pts, d.get('max_tokens'), d.get('ctx_pad', 0)


def render(runs, out, name, title, subtitle, hardware, note, date, speedup=True):
    # [claude 12-21] the figure grows with the footer: positions are inches of the 7.6 in base layout, plus room for every footer line
    W, WR = (16, 175) if speedup else (13, 140)   # [claude 12-21] --no-speedup (owner): one panel, a narrower figure
    nfoot = len(textwrap.wrap('x' * 300, WR)) + (len(textwrap.wrap(note, WR)) if note else 0)
    extra = max(0, nfoot - 2) * .03 * 7.6
    H = 7.6 + extra
    fy = lambda f: (f * 7.6 + extra) / H   # base-layout fraction, measured from the bottom, to this figure
    ty = lambda f: 1 - (1 - f) * 7.6 / H   # base-layout fraction, measured from the top
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    fig.text(.05, ty(.935), title, size=26 if speedup else 22, weight='bold', va='center')
    if subtitle:
        fig.text(.05, ty(.875), subtitle, size=14.5, color=MUTED, va='center')
    if hardware:
        fig.text(.05, ty(.832), hardware, size=12.5, color=MUTED, va='center')
    fig.text(.97, ty(.935), f'Measured {date}', size=14, weight='bold', color=FG, ha='right', va='center')
    if speedup:
        axes = [fig.add_axes([.06, fy(.17), .41, .58 * 7.6 / H]), fig.add_axes([.56, fy(.17), .41, .58 * 7.6 / H])]
    else:
        axes = [fig.add_axes([.08, fy(.17), .88, .58 * 7.6 / H])]
    heads = ['Total output tok/s', 'Speedup vs the same requests one at a time'][:len(axes)]
    allx = sorted({p[0] for pts, _, _ in runs.values() for p in pts})
    for ax, head in zip(axes, heads):
        ax.set_facecolor(BG)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.grid(True, color=GRID, lw=.8)
        ax.set_xscale('log', base=2)
        ax.set_xticks(allx)
        ax.set_xticklabels([str(x) for x in allx])
        ax.set_xlabel('conversations at once', size=13)
        ax.set_title(head, size=15, weight='bold', color=FG, loc='left', pad=10)
    exact_all, same, asked = True, 0, 0
    handles = []
    top = [{}, {}]   # [claude 12-21] per panel and x, the highest value: its label goes above, the others below (no overlaps where lines cross)
    for pts, _, _ in runs.values():
        for p in pts:
            top[0][p[0]] = max(top[0].get(p[0], p[1]), p[1])
            if p[2] is not None:
                top[1][p[0]] = max(top[1].get(p[0], p[2]), p[2])
    pos = lambda k, x, y: (8, 'bottom') if y >= top[k][x] else (-15, 'top')
    for i, (label, (pts, mt, pad)) in enumerate(runs.items()):
        col = COLORS[i % len(COLORS)]
        xs = [p[0] for p in pts]
        axes[0].plot(xs, [p[1] for p in pts], '-o', color=col, lw=2.6, ms=6.5)
        for x, y in ((p[0], p[1]) for p in pts):
            dy, va = pos(0, x, y)
            axes[0].annotate(f'{y:.0f}', (x, y), textcoords='offset points', xytext=(0, dy), ha='center', va=va, size=10.5, color=col)
        xp = [(p[0], p[2]) for p in pts if p[2] is not None]
        if speedup:
            axes[1].plot([a for a, _ in xp], [b for _, b in xp], '-o', color=col, lw=2.6, ms=6.5)
        for x, y in (xp if speedup else []):
            dy, va = pos(1, x, y)
            axes[1].annotate(f'x{y:.2f}', (x, y), textcoords='offset points', xytext=(0, dy), ha='center', va=va, size=10.5, color=col)
        for p in pts[1:]:
            k = str(p[3]).split('/')
            known = len(k) == 2 and k[0].isdigit() and k[1].isdigit()
            exact_all = exact_all and known and k[0] == k[1]
            same, asked = (same + int(k[0]), asked + int(k[1])) if known else (same, asked + p[0])      # not checked counts as not identical
        handles.append(Line2D([], [], color=col, lw=2.6, marker='o', label=label))
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.margins(x=.06, y=.12)
    axes[0].legend(handles=handles, loc='upper left', frameon=False, labelcolor=FG, fontsize=13)
    first = next(iter(runs.values()))
    foot = [('every concurrent reply identical to the same prompt run alone (greedy) · ' if exact_all else
             f'NOT identical: only {same} of {asked} concurrent replies equal the same prompt run alone (greedy) · ') +
            f'{first[1]} output tokens a stream · all experts computed (no expert skipping)'
            + (' · x solo = total / the serial solo rate of exactly those requests' if speedup else '')]
    if note:
        foot.append(note)
    y = fy(.075)
    for line in foot:
        for w in textwrap.wrap(line, WR):
            fig.text(.05, y, w, size=11, color=MUTED if exact_all or line is not foot[0] else '#ff5c5c', va='center')
            y -= .03 * 7.6 / H
    out.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(out / f'{name}.{ext}', dpi=150 if ext == 'png' else None)
    rows = ['| streams | ' + ' | '.join(runs) + ' |', '|---|' + '---|' * len(runs)]
    for x in allx:
        cells = []
        for pts, _, _ in runs.values():
            p = next((q for q in pts if q[0] == x), None)
            cells.append('-' if p is None else f'{p[1]:.0f} (x{p[2]:.2f}, {p[3]})' if p[2] is not None else f'{p[1]:.0f}')
        rows.append(f'| {x} | ' + ' | '.join(cells) + ' |')
    (out / f'{name}.md').write_text('\n'.join(rows) + '\n')
    return exact_all


def main(argv):
    ap = argparse.ArgumentParser(prog='strata_benchmarks chart-multistream', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True, help='MS.json=LABEL')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--name', default='multistream')
    ap.add_argument('--title', required=True)
    ap.add_argument('--subtitle', default='')
    ap.add_argument('--hardware', default='')
    ap.add_argument('--note', default='')
    ap.add_argument('--date', help='measurement date (default: the newest in the results; needed when they have none)')
    ap.add_argument('--no-speedup', action='store_true', help='total tok/s panel only')
    a = ap.parse_args(argv)
    runs = {}
    for r in a.run:
        path, _, label = r.partition('=')
        runs[label or Path(path).stem] = load(path)
    exact = render(runs, a.out, a.name, a.title, a.subtitle, a.hardware, a.note, protocol.measured([json.loads(Path(r.partition('=')[0]).read_text()) for r in a.run], a.date), speedup=not a.no_speedup)
    print(f'wrote {a.out / a.name}.png / .svg / .md (every reply identical: {exact})')
    return 0 if exact else 1
