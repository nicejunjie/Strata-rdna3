"""python3 admission_test.py - the queue's rule against a random load (no engine)."""
import random
from admission import Ask, Stream, admitted, pick, pool_ok, turns


def simulate(seed, seats, total, n=300, max_passes=16, max_wait=30.0, fifo=False, load=0.45):
    r = random.Random(seed); t = 0.0; todo = []; wait = []; run = {}; done = []; worst = 0
    for i in range(n):
        t += r.expovariate(load)
        big = r.random() < 0.08
        p = r.randint(max(seats) // 3, max(seats) - 3000) if big else r.randint(20, 3000)
        g = r.randint(16, 2000)
        todo.append((t, p, g))
    t = 0.0
    while todo or wait or run:
        while todo and todo[0][0] <= t:
            at, p, g = todo.pop(0)
            wait.append(Ask(plen=p, seat=p + g + 8, now=p + 2, most=p + g + 10, since=at))
        while True:
            busy = [b in run for b in range(len(seats))]
            st = [Stream(int(x['a'].now + x['gen']), x['a'].most) for x in run.values()]
            assert total <= 0 or sum(-(-s.held // 1024) for s in st) <= total // 1024, 'pool overrun'
            a = pick(wait, seats, busy, st, total, t, max_passes, max_wait)
            if fifo and a is not None and a is not min(wait, key=lambda x: (x.since, x.order)):
                a = None
            if a is None:
                break
            b = min((k for k in range(len(seats)) if not busy[k] and seats[k] >= a.seat), key=lambda k: seats[k])
            wait.remove(a); admitted(a, wait); worst = max(worst, a.passes)
            t += a.plen / 8000.0                                  # its read holds the control lines
            run[b] = {'a': a, 'gen': 0.0}; done.append((t - a.since, a.plen))
        dt = 0.05; t += dt; moved = not run
        rate = 600.0 / max(4, len(run)) if run else 0
        for b in list(run):
            x = run[b]; others = [Stream(int(y['a'].now + y['gen']), y['a'].most) for c, y in run.items() if c != b]
            if not pool_ok(total, others, int(x['a'].now + x['gen'] + rate * dt) + 1, x['a'].most):
                continue                                          # (the engine: a stream waits for its next run)
            x['gen'] += rate * dt; moved = True
            if x['a'].now + x['gen'] + 8 >= x['a'].most:
                del run[b]
        assert moved, 'every stream waits for the pool'
        assert t < 1e5, 'stuck'
    small = sorted(w for w, p in done if p <= 3000); big = sorted(w for w, p in done if p > 3000)
    q = lambda v, f: round(v[min(len(v) - 1, int(f * len(v)))], 1) if v else None
    assert len(done) == n
    return dict(short_p50=q(small, .5), short_p95=q(small, .95), short_max=q(small, 1), long_p50=q(big, .5), long_max=q(big, 1), passes=worst)


if __name__ == '__main__':
    # an engine that parks streams: all maxima together fit the host room, or the pool; no single one is larger than the pool
    assert pool_ok(10240, [Stream(4096, 10240)], 4096, 10240, 20480) and not pool_ok(10240, [Stream(4096, 10240)], 4096, 10240, 0)
    assert not pool_ok(10240, [Stream(0, 10240), Stream(0, 10240)], 1024, 1024, 20480) and not pool_ok(10240, [], 11264, 11264, 99999)
    # a reply without a limit asks for its whole context and 2 cells: it goes into a pool of just that size
    assert pool_ok(65536, [Stream(3000, 9000)], 2000, 65538, 360448) and pool_ok(65536, [Stream(3000, 65538)] * 4, 2000, 9000, 360448)
    assert pool_ok(10240, [Stream(4096, 8192)], 2048, 6144) and not pool_ok(10240, [Stream(4096, 10240)], 4096, 10240)
    # a 100K read gave way after a turn of 15,000 tokens: four chats and an 8K prompt fit into that credit, a 32K one waits behind it
    held, chats = Ask(plen=100000, anywhere=True, after=7, credit=15000, base=50), [Ask(plen=500) for _ in range(5)]
    mid, big = Ask(plen=8000), Ask(plen=32000)
    assert turns([held, big], 7, 50) == ([big], [held], [])                       # the first one goes in whatever it reads
    assert turns([held, mid, big, *chats[1:]], 8, 550) == ([mid, *chats[1:]], [held], [big])
    assert turns([held, big, *chats[1:]], 9, 14700) == ([], [held], [big, *chats[1:]])
    assert turns([big, *chats], 9, 14700) == ([big, *chats], [], [])
    Q4 = ([65536] * 4 + [16384] * 4 + [8192] * 8, 859136); Q8 = ([65536] * 4 + [16384] * 4 + [8192] * 8, 72704)
    for name, (s, tot) in (('Q4', Q4), ('Q8 (small pool)', Q8), ('no pool, 4 seats', ([65536] * 4, 0))):
        for lab, kw in (('arrival order only', dict(fifo=True)), ('fit, no ageing', dict(max_passes=10**9, max_wait=1e9)), ('fit + ageing', {})):
            res = [simulate(k, s, tot, **kw) for k in range(6)]
            print(f'{name:18s} {lab:20s}', {k: max(x[k] for x in res if x[k] is not None) for k in res[0]})
    print('admission_test: ok')
