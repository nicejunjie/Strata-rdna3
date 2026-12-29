"""[claude 12-29] Which tokens may name a tool in a call: the engine's `calls=` key (include/strata/core/call_names.hpp).

No model and no call format is written down here.  The model's own chat template renders one call for each tool; what the renderings share
before the name is how this model opens a call (`<tool_call>\\n<function=`, `<tool_call>\\n{"name": "`, `<|DSML| invoke name="`, ...).  They are
compared as tokens, so a tokenizer that joins the last sign and the start of a name (`=read`) needs no care of its own."""
from __future__ import annotations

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


def call_names_key(render, encode, special, names, think_end: int) -> str:
    """The `calls=` value, or "" when it cannot be said for this model: then nothing is restricted and the server's answer to a call of an
    unknown tool stays the only guard.  render(messages, tools) -> text; encode(text) -> token ids; special(id) -> bool."""
    names = [n for n in dict.fromkeys(names) if isinstance(n, str) and n]
    if not names:
        return ""
    probe = ["zq_tool", "Qz-tool"]                               # two more names, so that one declared tool alone shows where a name starts
    seqs = []
    for n in names + probe:
        text = _written(render, n)
        if text is None:
            return ""
        seqs.append(list(encode(text)))
    same = 0
    while all(len(s) > same and s[same] == seqs[0][same] for s in seqs):
        same += 1
    marks = [k for k in range(same) if special(seqs[0][k])]
    if not marks:                                                # ordinary text opens the call (`{"name": "`): an answer may hold the same, as data
        return ""
    start, opening = marks[-1] + 1, [seqs[0][marks[-1]]]         # a token no prose holds opens it; the rest of the way is held to too
    ways = [tuple(s[start:]) for s in seqs[:len(names)]]
    if any(not w or any(special(t) for t in w) for w in ways):
        return ""
    if any(w[:k] in set(ways) for w in ways for k in range(1, len(w))):      # one way ends inside another: the end of a name could not be told
        return ""
    strict = ""
    if not all(w[0] == ways[0][0] for w in ways + [tuple(s[start:]) for s in seqs[len(names):]]):
        # the name follows the opening at once: its first token is held to as well, unless a plain reply holds the same opening
        plain = _plain(render)
        if plain is None:
            return ""
        ids, k = list(encode(plain)), len(opening)
        if any(ids[i:i + k] == opening for i in range(len(ids) - k + 1)):
            return ""
        strict = "!"
    return strict + ".".join(map(str, opening)) + f":{int(think_end)}:" + ";".join(".".join(map(str, w)) for w in dict.fromkeys(ways))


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
