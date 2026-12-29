"""[claude 12-29] The engine's `calls=` key from a model's own template: every call format, no name of a model in the code."""
from __future__ import annotations

import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.call_names import CallShape, engine_key  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

TURNS = ("{% for m in messages %}<|{{ m.role }}|>\n{{ m.content or '' }}{% for c in m.tool_calls or [] %}CALL{% endfor %}<|end|>\n{% endfor %}"
         "{% if add_generation_prompt %}<|assistant|>\n{% endif %}")
ARGS = "{{ c.function.arguments | tojson }}"
FORMS = {
    "xml": ('<tool_call>\n<function={{ c.function.name }}>\n{% for k, v in c.function.arguments.items() %}<parameter={{ k }}>\n{{ v }}{% endfor %}</function>\n</tool_call>',
            "<tool_call>", "\n<function=read>"),
    "json": ('<tool_call>\n{"name": "{{ c.function.name }}", "arguments": ' + ARGS + "}\n</tool_call>", "<tool_call>", '\n{"name": "read"'),
    "name first": ("<tool_call>{{ c.function.name }}\n" + ARGS + "</tool_call>", "!<tool_call>", "read\n"),
    "bracket": ("[TOOL_CALLS]{{ c.function.name }}[ARGS]" + ARGS, "![TOOL_CALLS]", "read["),
}


class Words:
    """A tokenizer that joins `=` and the word behind it, as the real ones do."""
    SPLIT = re.compile(r"<\|\w+\|>|</?tool_call>|\[[A-Z_]+\]|\n+|=?\w+|[^\w\s]| +", re.S)

    def __init__(self):
        self.ids, self.words = {}, []

    def encode(self, text):
        out = []
        for m in self.SPLIT.finditer(text):
            if m[0] not in self.ids:
                self.ids[m[0]] = len(self.words)
                self.words.append(m[0])
            out.append(self.ids[m[0]])
        return out

    def special(self, i):
        return re.fullmatch(r"<\|\w+\|>|</?tool_call>|\[[A-Z_]+\]", self.words[i]) is not None

    def text(self, ids):
        return "".join(self.words[int(i)] for i in ids.split("."))


class CallNamesKey(unittest.TestCase):
    def key(self, path, names, end=-1):
        tpl, tok = ChatTemplate(path), Words()
        shape = CallShape.of(lambda m, t: tpl.render(m, t), tok.encode, lambda ids: "".join(tok.words[i] for i in ids), tok.special)
        ways = shape and shape.ways(tok.encode, tok.special, names)
        return engine_key(shape, ways, end) if ways else "", tok

    def template(self, text):
        d = tempfile.mkdtemp()
        p = Path(d) / "chat_template.jinja"
        p.write_text(text, encoding="utf-8")
        return p

    def test_every_form(self):
        for form, (call, opening, way) in FORMS.items():
            with self.subTest(form=form):
                key, tok = self.key(self.template(TURNS.replace("CALL", call)), ["read", "read_image", "edit"])
                self.assertTrue(key, "no key")
                strict, rest = key[:1] == "!", key.lstrip("!")
                o, end, ways = rest.split(":")
                self.assertEqual(("!" if strict else "") + tok.text(o), opening)
                self.assertEqual(end, "-1")
                self.assertEqual(list(dict.fromkeys(tok.text(w) for w in ways.split(";"))), [way, way.replace("read", "read_image"), way.replace("read", "edit")])

    def test_one_tool(self):
        key, tok = self.key(self.template(TURNS.replace("CALL", FORMS["bracket"][0])), ["read"], 7)
        o, end, ways = key.lstrip("!").split(":")
        self.assertEqual((tok.text(o), end, tok.text(ways)), ("[TOOL_CALLS]", "7", "read["))

    def test_the_models_we_ship(self):
        root = Path(__file__).parent
        for p in (root / "chat_template.jinja", root / "fixtures/qwen4/chat_template.jinja"):
            with self.subTest(p=str(p)):
                key, tok = self.key(p, ["read", "edit"])
                o, _, ways = key.split(":")
                self.assertEqual((tok.text(o), list(dict.fromkeys(tok.text(w) for w in ways.split(";")))), ("<tool_call>", ["\n<function=read>", "\n<function=edit>"]))

    def test_a_break_where_the_name_starts(self):
        key, tok = self.key(self.template(TURNS.replace("CALL", FORMS["xml"][0])), ["read"])
        words = [[tok.words[int(i)] for i in w.split(".")] for w in key.split(":")[2].split(";")]
        self.assertEqual(words, [["\n", "<", "function", "=read", ">"], ["\n", "<", "function", "=", "read", ">"]])

    def test_nothing_is_restricted_when_it_cannot_be_said(self):
        self.assertEqual(self.key(self.template(TURNS.replace("CALL", "")), ["read"])[0], "")            # the template shows no call
        shared = TURNS.replace("CALL", "<|assistant|>{{ c.function.name }}\n" + ARGS).replace("{{ m.content or '' }}", "<|assistant|>{{ m.content or '' }}")
        self.assertEqual(self.key(self.template(shared), ["read"])[0], "")                               # a plain reply opens the same way
        self.assertEqual(self.key(self.template(TURNS.replace("CALL", FORMS["xml"][0])), [])[0], "")
        data = '{"name": "{{ c.function.name }}", "parameters": ' + ARGS + "}"                           # an answer may hold {"name": "Ada"}
        self.assertEqual(self.key(self.template(TURNS.replace("CALL", data)), ["read"])[0], "")


if __name__ == "__main__":
    unittest.main()
