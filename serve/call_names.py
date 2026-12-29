"""[claude 12-29] Which tokens may name a tool in a call: the engine's `calls=` key (include/strata/core/call_names.hpp).

No model and no call format is written down here.  The model's own chat template renders one call for each tool; what the renderings share
before the name is how this model opens a call (`<tool_call>\\n<function=`, `<tool_call>\\n{"name": "`, `<|DSML| invoke name="`, ...).  They are
compared as tokens, so a tokenizer that joins the last sign and the start of a name (`=read`) needs no care of its own."""
from __future__ import annotations

import re

ARG = "zqargzq"


def _written(render, name: str) -> str | None:
    """The assistant's text from the start of its turn to the sign that closes the name, for a call of `name` as the template writes it."""
    tools = [{"type": "function", "function": {"name": name, "description": "d", "parameters": {
        "type": "object", "properties": {ARG: {"type": "string"}}, "required": [ARG]}}}]
    ask = [{"role": "user", "content": "x"}]
    for args in ({ARG: "v"}, '{"%s": "v"}' % ARG):               # some templates want an object, some JSON text
        for content in ("", None):
            call = {"role": "assistant", "content": content, "tool_calls": [
                {"id": "call00000", "type": "function", "function": {"name": name, "arguments": args}}]}
            try:
                before, full = render(ask, tools), render(ask + [call], tools)
            except Exception:                                    # noqa: BLE001 - the template's own refusal: the next form
                continue
            n = 0                                                # where the turn starts: what both share
            while n < min(len(before), len(full)) and before[n] == full[n]:
                n += 1
            at = full.find(name, n)
            stop = at + len(name)
            if at < 0 or full.find(ARG, stop) < 0 or stop >= len(full) or full[stop].isalnum() or full[stop] in "_-":
                continue
            return full[n:stop + 1]
    return None


class CallShape:
    """How a model opens a call, from its template: `opening` (one token no prose holds), the text from there to a name, the sign behind the
    name.  strict: the name follows the opening at once, so already its first token is held to."""

    def __init__(self, opening: int, lead: str, behind: str, strict: bool):
        self.opening, self.lead, self.behind, self.strict = opening, lead, behind, strict

    @classmethod
    def of(cls, render, encode, decode, special) -> "CallShape | None":
        """render(messages, tools) -> text; encode(text) -> token ids; decode(ids) -> text; special(id) -> bool.  None: this model's calls cannot be
        told from its text, nothing is restricted, and the server's answer to a call of an unknown tool stays the only guard."""
        heads = []
        for n in ("zq_tool", "Qz-tool"):                         # two names: what the renderings share is the way to a name
            text = _written(render, n)
            if text is None:
                return None
            heads.append((text[:-len(n) - 1], text[-1]))
        if heads[0] != heads[1]:
            return None
        head, behind = heads[0]
        ids = list(encode(head))
        marks = [k for k, t in enumerate(ids) if special(t)]
        if not marks:                                            # ordinary text opens the call (`{"name": "`): an answer may hold the same, as data
            return None
        opening, lead = ids[marks[-1]], decode(ids[marks[-1] + 1:])
        strict = not lead.strip()
        if strict:                                               # not when a plain reply holds the same opening (a turn's header)
            plain = _plain(render)
            if plain is None or opening in encode(plain):
                return None
        return cls(opening, lead, behind, strict)

    def ways(self, encode, special, names) -> list[tuple[int, ...]] | None:
        """The token sequences from behind the opening to the end of a name, for each name: as the tokenizer writes it, and with a break where the
        name starts (`=read` and `=` `read`: a forced call's opening ends there)."""
        out: dict[tuple[int, ...], None] = {}
        lead = list(encode(self.lead)) if self.lead else []
        for n in dict.fromkeys(names):
            if not isinstance(n, str) or not re.fullmatch(r"[A-Za-z0-9_.:/-]+", n):
                return None                                      # (a name the template may write in another way)
            for w in (encode(self.lead + n + self.behind), lead + list(encode(n + self.behind))):
                if any(special(t) for t in w):
                    return None
                out[tuple(w)] = None
        if not out or any(len(w) < 2 for w in out) or any(w[:k] in out for w in out for k in range(1, len(w))):
            return None                                          # one way ends inside another: the end of a name could not be told
        return list(out)


def engine_key(shape: CallShape, ways, think_end: int = -1) -> str:
    """The value of `calls=`.  think_end: the token that ends the thinking the reply is in, -1 when it is in none."""
    return ("!" if shape.strict else "") + f"{shape.opening}:{int(think_end)}:" + ";".join(".".join(map(str, w)) for w in ways)


def _plain(render) -> str | None:
    """A conversation without a call, from its assistant turn on."""
    ask = [{"role": "user", "content": "x"}]
    try:
        before, full = render(ask, None), render(ask + [{"role": "assistant", "content": "zq plain reply"}], None)
    except Exception:                                            # noqa: BLE001
        return None
    n = 0
    while n < min(len(before), len(full)) and before[n] == full[n]:
        n += 1
    return full[n:]
