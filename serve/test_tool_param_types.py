"""[claude 12-28] A tool parameter gets the type its schema asks for, also when the model writes Python (True, None, {'a': 1}), whole and streamed."""
from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import OutputParser, param_types, parse_tool_call  # noqa: E402

STR, OPT = {"type": "string"}, {"anyOf": [{"type": "string"}, {"type": "null"}]}
TOOL = {"name": "f", "parameters": {"type": "object", "$defs": {"L": {"enum": ["a", "1"]}}, "properties": {
    "b": {"type": "boolean"}, "n": {"type": "integer"}, "s": STR, "o": OPT, "o2": {"type": ["string", "null"]}, "d": {"type": "object"},
    "a": {"type": "array"}, "e": {"$ref": "#/$defs/L"}, "x": {}, "bn": {"type": ["boolean", "null"]}}}}
CASES = [
    ("b", "True", True), ("b", "False", False), ("b", "true", True), ("b", "FALSE", False), ("b", "maybe", "maybe"), ("bn", "None", None), ("n", "12", 12),
    ("s", "True", "True"), ("s", "12", "12"), ("s", "None", "None"), ("o", "123", "123"), ("o", "true", "true"), ("o", "null", None), ("o", "None", None),
    ("o", "nullable", "nullable"), ("o", "{\"k\": 1}", "{\"k\": 1}"), ("o", "  two\n lines ", "  two\n lines "), ("o", "", ""), ("o2", "7", "7"), ("e", "1", "1"),
    ("d", "{'a': True, 'b': None, 'c': 'x\"y'}", {"a": True, "b": None, "c": "x\"y"}), ("d", '{"a": "True", "b": [true, null]}', {"a": "True", "b": [True, None]}),
    ("d", '{"a": True}', {"a": True}), ("a", "['it\\\'s', 2, False]", ["it's", 2, False]), ("a", "[]", []), ("x", "True", "True"), ("x", "5", 5), ("x", "a/b", "a/b"),
]


class ToolParamTypes(unittest.TestCase):
    def test_whole(self):
        for name, text, want in CASES:
            with self.subTest(name=name, text=text):
                got = parse_tool_call(f"<function=f>\n<parameter={name}>\n{text}\n</parameter>\n</function>", TOOL).arguments[name]
                self.assertEqual((type(got), got), (type(want), want))

    def test_streamed(self):
        r = random.Random(1)
        for name, text, want in CASES:
            body = f"<tool_call>\n<function=f>\n<parameter={name}>\n{text}\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>"
            for size in (1, 2, 5, 1000, 0, 0, 0):
                with self.subTest(name=name, text=text, size=size):
                    p, ev, i = OutputParser(thinking=False, tools=[TOOL], stream_tools=True), [], 0
                    while i < len(body):
                        k = size or r.randint(1, 9)
                        ev += p.feed(body[i:i + k])
                        i += k
                    ev += p.close() if hasattr(p, "close") else p.finish()
                    got = json.loads("".join(e.text for e in ev if e.kind == "tool_args"))
                    self.assertEqual((type(got[name]), got), (type(want), {name: want, "n": 3} if name != "n" else {"n": 3}))

    def test_types(self):
        self.assertEqual(param_types({"anyOf": [STR, {}]}), frozenset())
        self.assertEqual(param_types({"allOf": [{"description": "x"}, {"type": "integer"}]}), {"integer"})
        self.assertEqual(param_types({"$ref": "#/a"}, {"a": {"$ref": "#/a"}}), frozenset())


if __name__ == "__main__":
    unittest.main()
