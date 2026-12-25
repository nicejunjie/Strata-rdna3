"""[claude 12-25] The order of the waiting requests (--batch), as a policy of its own (docs: the request scheduler).

A policy is one function: Ask, time -> a sort key; the smallest goes first.  It says who is ahead of whom, nothing else: what may go in (seats,
shared K/V pool) and that nobody waits without an end stay in serve/admission.py, for every policy alike.  A new policy is one function here.

The engine's option names it (--schedule, include/strata/program/schedule_option.hpp: INFO schedule_order=); STRATA_SCHEDULE=<name>[:<setting>]
sets it over that, for tests.
  fifo         arrival order
  radiance     Radiance 2.13's model: priority; within it a request that waited `setting` seconds (120), then the least prompt left to read
  strata       arrival + an allowance that grows with the prompt left to read: `setting` seconds (60) for each 32K tokens, two of them at most;
               a step of priority moves it by one.  Only a request that came within the allowance can pass, so every wait has a bound at any
               load, and among those that came together the shortest is read first
  random       a fixed random order for the seed `setting` (tests: an order may never change a reply)"""
from __future__ import annotations

import random as _random

try:
    from serve.admission import left
except ImportError:          # beside it (admission_test.py)
    from admission import left

LONG = 32768


def fifo(_setting):
    return lambda a, now: (a.since, a.order)


def radiance(setting):
    wait = 120.0 if setting is None else setting
    return lambda a, now: ((-a.priority, 0, a.since, a.order) if now - a.since >= wait else (-a.priority, 1, left(a), a.order))


def strata(setting):
    step = 60.0 if setting is None else setting
    return lambda a, now: (a.since + step * (min(2.0, left(a) / LONG) - a.priority), a.order)


def random(setting):
    seed = int(setting or 0)
    return lambda a, now: (_random.Random(seed * 1000003 + a.order).random(), a.order)


POLICIES = {f.__name__: f for f in (fifo, radiance, strata, random)}


def policy(spec: str | None):
    """The key function of `spec`; ValueError names what there is."""
    name, _, setting = (spec or "fifo").strip().partition(":")
    try:
        return POLICIES[name](float(setting) if setting else None)
    except (KeyError, ValueError):
        raise ValueError(f"STRATA_SCHEDULE={spec!r}: one of {', '.join(POLICIES)}, with a number after a colon if any") from None
