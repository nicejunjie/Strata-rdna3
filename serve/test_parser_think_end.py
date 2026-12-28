"""A `</think>` after a closing quote or backtick ends the thinking; one inside an opened quote is still quoted text."""
import unittest

from serve.frontend import OutputParser

END = "</think>"
CALL = "<tool_call>\n<function=edit>\n<parameter=path>\nf.js\n</parameter>\n</function>\n</tool_call>"
TOOLS = [{"name": "edit", "parameters": {"properties": {"path": {"type": "string"}}}}]


class ThinkEndTests(unittest.TestCase):
    def check(self, reasoning, rest, content="", calls=0):
        text = reasoning + END + rest
        for step in (1, 2, 7, len(text)):
            for recover in (False, True):
                parser = OutputParser(thinking=True, tools=TOOLS, recover=recover)
                events = [e for k in range(0, len(text), step) for e in parser.feed(text[k:k + step])] + parser.finish("stop")
                got = {kind: "".join(e.text for e in events if e.kind == kind) for kind in ("reasoning", "content")}
                self.assertEqual(got, {"reasoning": reasoning, "content": content}, (text, step, recover))
                self.assertEqual([e.call.name for e in events if e.kind == "tool_call"], ["edit"] * calls, (text, step, recover))

    def test_closing_quote_ends_the_thinking(self):
        for reasoning in ('Reply only with "ready."', "It is 'x'", "Run `ls`", 'START = "<parameter="', "```\nx\n```",
                          'x = ""', "use `` `ls` ``"):
            self.check(reasoning, "ready", content="ready")
            self.check(reasoning, "`ls`", content="`ls`")
            self.check(reasoning, "```\nls\n```", content="```\nls\n```")
            self.check(reasoning, CALL, calls=1)

    def test_quoted_tag_stays_reasoning(self):
        for quoted in ("`" + END + "` ends it", 'it returns "' + END + '" here', "('" + END + "x')", 'the pattern r"' + END + '" is literal',
                       'x = "a\\"b"; y = r"' + END + '"',
                       'it writes "' + END + '<tool_call>" and a block'):
            self.check("plan " + quoted + ".\n", "\n\nok", content="ok")

    def test_the_turn_ends_while_the_tag_is_held(self):
        for tail in ("", "`", "``", "<tool_ca", "<tool_call>\n"):
            self.check("Run `ls`", tail, content=tail)


if __name__ == "__main__":
    unittest.main()
