"""[claude 12-23] Which waiting request goes next (--batch), as a rule of its own: no threads, no engine, no clock.

What fits goes in, in arrival order; what does not fit is passed, but never starved:
  - a request is READY when a free seat is long enough for it and the shared K/V pool can still take every admitted stream
    to its declared maximum (streams change places by way of host RAM: include/strata/core/kv_turns.hpp; the engine stays the
    authority, this copy only spares the queue a request the engine would hold everybody behind);
  - the oldest ready request goes first (or the first of another order: serve/schedule.py);
  - a request passed `max_passes` times, or waiting `max_wait` seconds, is AGED: from then on a younger one goes in only
    where it cannot delay it (its seat and its whole maximum stay free beside every stream's maximum).
Only the order changes, never what is read or generated."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

RUN = 1024          # KvRunLedger::kRunCells
_seq = count()


def runs_for(cells: int) -> int:
    return max(0, (cells + RUN - 1) // RUN)


@dataclass(eq=False)
class Ask:
    """A waiting request."""
    plen: int                   # prompt tokens (a shorter one may interrupt a longer one's read)
    seat: int = 0               # cells its seat must have
    now: int = 0                # cells it takes when it is admitted
    most: int = 0               # ... and at most
    since: float = 0.0          # when the request came (kept when it waits again)
    order: int = field(default_factory=lambda: next(_seq))
    anywhere: bool = False      # needs no seat now: it holds one already, or it goes on without one
    after: int | None = None    # its read gave way: when (the server's count of admissions)
    credit: int = 0             # ... how many prompt tokens may be read before it goes on (what its last turn read)
    base: int = 0               # ... and the server's count of tokens read then
    slot: int | None = None     # it filled this seat and asks for a longer one: what it holds there moves with it
    own: bool = False           # one of an engine start's own requests (self-test, warm-up)
    ids: list | None = field(default=None, repr=False)   # its tokens (the server announces the next prompt: BAHEAD)
    passes: int = 0             # younger requests admitted before it
    priority: int = 0           # the client's (serve/schedule.py); higher goes first
    left: int | None = None     # prompt tokens really left to read, when known (a kept conversation); else plen
    match: dict = field(default_factory=dict, repr=False)   # slot -> (the tokens it held, how many of them are this prompt's start)


def left(a: Ask) -> int:
    """Prompt tokens the engine will read for it."""
    return a.plen if a.left is None else a.left


@dataclass
class Stream:
    """An admitted request: cells it holds, cells it may come to hold."""
    held: int
    most: int
    slot: int | None = None     # its seat


def _others(a: Ask, streams: list[Stream]) -> list[Stream]:
    """The streams beside `a`: one that changes its seat gives back what it holds in the old one."""
    return streams if a.slot is None else [s for s in streams if s.slot != a.slot]


def pool_ok(total: int, streams: list[Stream], now: int, most: int, host: int = -1) -> bool:
    """Whether every stream still reaches its maximum once one with `now` / `most` cells is admitted.  total 0: no shared pool.
    `host`: cells of host RAM the engine parks streams in; -1: an engine without it (include/strata/core/kv_turns.hpp): then all maxima together fit there, or in the pool."""
    if total <= 0:
        return True
    if host >= 0:
        cap = total // RUN                  # (a stream's maximum ends with its seat, which is never longer than the pool: `most` may name a few cells more)
        want = sum(min(cap, max(runs_for(s.held), runs_for(s.most))) for s in streams) + min(cap, runs_for(max(now, most)))
        return runs_for(now) <= cap and want <= max(total, host) // RUN
    cap = total // RUN
    has = [(runs_for(s.held), max(runs_for(s.held), runs_for(s.most))) for s in streams] + [(runs_for(now), runs_for(max(now, most)))]
    avail = cap - sum(h for h, _ in has)
    if avail < 0 or has[-1][1] > cap:
        return False
    for more, h in sorted((m - h, h) for h, m in has):
        if more > avail:
            return False
        avail += h
    return True


def ready(a: Ask, seats: list[int], busy: list[bool], streams: list[Stream], total: int, host: int = -1) -> bool:
    if a.anywhere or not any(busy):         # (nothing runs: whatever it is, it is this one's turn - no wait without an end)
        return True
    return any(not b and s >= a.seat for s, b in zip(seats, busy)) and pool_ok(total, _others(a, streams), a.now, a.most, host)


def delays(young: Ask, aged: Ask, seats: list[int], busy: list[bool], streams: list[Stream], total: int, host: int = -1) -> bool:
    """Whether admitting `young` could make `aged` wait longer."""
    free = sorted(s for s, b in zip(seats, busy) if not b and s >= young.seat)
    if free and free[0] >= aged.seat and sum(1 for s, b in zip(seats, busy) if not b and s >= aged.seat) < 2:
        return True                         # it would take the only free seat that is long enough
    cap = total // RUN
    return total > 0 and (sum(min(cap, max(runs_for(s.held), runs_for(s.most))) for s in _others(aged, _others(young, streams))) + min(cap, runs_for(young.most)) + min(cap, runs_for(aged.most))
                          > max(total, host) // RUN)


MOST_PASSED = 16      # (simulated at twice what the cards can do: 4 costs the chats 34 -> 54 s at worst; strata has a bound of its own and does not come here)


def pick(asks: list[Ask], seats: list[int], busy: list[bool], streams: list[Stream], total: int, now: float,
         max_passes: int, max_wait: float, host: int = -1, key=None) -> Ask | None:
    """The request that goes next, or None: everybody waits for a stream to end.  `key`: the policy (serve/schedule.py); None: arrival order.
    Under every policy a request that came after the oldest aged one goes in only where it cannot delay that one."""
    aged = min((a for a in asks if not a.anywhere and (a.passes >= max_passes or now - a.since >= max_wait)),
               key=lambda a: (a.since, a.order), default=None)
    # the prompts are read one after another: a request that has a seat can still be passed at that door, by any number under a policy
    # that ranks the others first (random; radiance with a long wait).  MOST_PASSED times as many as age it, and it is next
    if aged is not None and aged.passes >= MOST_PASSED * max_passes and ready(aged, seats, busy, streams, total, host):
        return aged
    for a in sorted(asks, key=(lambda a: (a.since, a.order)) if key is None else (lambda a: key(a, now))):
        if ready(a, seats, busy, streams, total, host) and (
                a.anywhere or aged is None or (a.since, a.order) <= (aged.since, aged.order)
                or not delays(a, aged, seats, busy, streams, total, host)):
            return a
    return None


def turns(asks: list[Ask], epoch: int, read: int) -> tuple[list[Ask], list[Ask], list[Ask]]:
    """The waiting requests in the order they are looked at when a prompt read gave way (its Ask has `after`): the first request goes in
    before it, then as many as together read no more than its last turn did (`credit`); then that read; then the rest.  So a long prompt
    keeps at least half of the reading, and several short ones wait for one of its chunks, not for one each.  `epoch`, `read`: the server's
    counts of admissions and of the prompt tokens they had."""
    gave = [a for a in asks if a.after is not None]
    now = [a for a in asks if a.after is None and all(epoch <= g.after or left(a) <= g.credit - (read - g.base) for g in gave)]
    return now, gave, [a for a in asks if a.after is None and a not in now]


def admitted(a: Ask, asks: list[Ask]) -> None:
    """`a` went in: every older request still waiting for a seat was passed once."""
    if a.anywhere:
        return
    for o in asks:
        if o is not a and not o.anywhere and (o.since, o.order) < (a.since, a.order):
            o.passes += 1
