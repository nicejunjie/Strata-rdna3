"""python3 admission_test.py - the queue's rule against a random load (no engine)."""
import random
from admission import Ask, Stream, admitted, delays, pick, pool_ok, ready, turns
from schedule import POLICIES, policy


def simulate(seed, seats, total, n=300, max_passes=16, max_wait=30.0, fifo=False, load=0.45, order=None):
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
            a = pick(wait, seats, busy, st, total, t, max_passes, max_wait, key=policy(order))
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


def arrival_pick(asks, seats, busy, streams, total, now, max_passes, max_wait, host=-1):
    """pick() as it was before the policies (release 24a): the reference of `fifo`."""
    aged = None
    for a in sorted(asks, key=lambda a: (a.since, a.order)):
        if ready(a, seats, busy, streams, total, host) and (a.anywhere or aged is None or not delays(a, aged, seats, busy, streams, total, host)):
            return a
        if aged is None and not a.anywhere and (a.passes >= max_passes or now - a.since >= max_wait):
            aged = a
    return None


def random_state(r):
    seats = [r.choice([4096, 8192, 65536]) for _ in range(r.choice([1, 4, 16]))]; busy = [r.random() < .7 for _ in seats]
    asks = []
    for _ in range(r.randint(1, 12)):
        p, g = r.choice([50, 900, 7000, 40000]), r.randint(1, 3000)
        asks.append(Ask(plen=p, seat=p + g, now=p + 2, most=p + g + 2, since=r.uniform(0, 100), anywhere=r.random() < .1, passes=r.randint(0, 20), priority=r.randint(-1, 1)))
    st = [Stream(r.randint(0, s), s, slot=k) for k, (s, b) in enumerate(zip(seats, busy)) if b]
    return asks, seats, busy, st, r.choice([0, sum(seats) // 2048 * 1024, 859136]), 100.0, 16, 30.0, r.choice([-1, 0, 360448])


if __name__ == '__main__':
    r = random.Random(1)
    for k in range(20000):                                                        # arrival order: request for request as before the policies
        v = random_state(r); old = arrival_pick(*v)
        assert pick(*v) is old and pick(*v, key=policy('fifo')) is old
        for spec in ('radiance', 'strata', f'random:{k}'):                        # another order: only what may go in, and never nobody where somebody could
            a = pick(*v, key=policy(spec)); assert (a is None) == (old is None) or a is None or ready(a, v[1], v[2], v[3], v[4], v[8])
            assert a is not None or old is None, spec
    chat, big, old_big = Ask(plen=300, since=50.), Ask(plen=90000, since=10.), Ask(plen=90000, since=-90.)
    first = lambda spec, *a: min(a, key=lambda x: policy(spec)(x, 60.))
    assert first('radiance', big, chat) is chat and first('strata', big, chat) is chat and first('strata', old_big, chat) is old_big and first('radiance', old_big, chat) is old_big
    for spec in ('random:0', 'radiance:1e9', 'strata:1e9'):      # one long request, and for ever two short ones beside it: it goes in after 256 of them
        old, n = Ask(plen=90000, since=0., order=0), 0
        asks = [old] + [Ask(plen=100, since=1. + i, order=i + 1) for i in range(2)]
        while old in asks and n < 1000:
            n += 1
            a = pick(asks, [1 << 20] * 4, [True, True, False, False], [], 0, 100. + n, 16, 30., key=policy(spec))
            asks.remove(a); admitted(a, asks); asks.append(Ask(plen=100, since=100. + n, order=n + 2))
        assert n <= 257, (spec, n)
    assert first('fifo', big, chat) is big and first('radiance', chat, Ask(plen=9000, since=50., priority=1)).priority == 1
    try: policy('best'); assert False
    except ValueError: pass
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
        for lab, kw in (('arrival order only', dict(fifo=True)), ('fit, no ageing', dict(max_passes=10**9, max_wait=1e9)), ('fit + ageing', {}), *((p, dict(order=p)) for p in ('radiance', 'strata', 'random:3'))):
            res = [simulate(k, s, tot, **kw) for k in range(6)]
            print(f'{name:18s} {lab:20s}', {k: max(x[k] for x in res if x[k] is not None) for k in res[0]})
    print('admission_test: ok')
