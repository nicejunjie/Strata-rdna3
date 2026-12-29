"""[claude 12-29] A call for a tool that does not exist (read_file, the tool is `read`): the model is told so and calls again; it came back as text."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import unknown_tool_turn  # noqa: E402
from serve import test_server as T  # noqa: E402

class AskAgain(T.ForcedToolChoice):
    TOOLS = [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}, "limit": {"type": "number"}}}}}
             for n in ("read", "read_image", "edit")]
    BAD = "<tool_call>\n<function=read_file>\n<parameter=content>\n1170 }\n</parameter>\n</function>\n</tool_call>"
    GOOD = "<tool_call>\n<function=read>\n<parameter=file_path>\nC:\\a.js\n</parameter>\n<parameter=limit>\n30\n</parameter>\n</function>\n</tool_call>"

    def model(self, lead, bad=None, stubborn=False):
        self.stubborn = stubborn
        self.prompts = []

        def generate(ids, max_new, sampling, cancel, embeddings=None):
            self.prompts.append(self.tok.decode(ids))
            told = self.prompts[-1].count("Error: there is no tool named")
            text = (bad or self.BAD) if told and self.stubborn else self.GOOD if told else "ok</think>\n\n" + lead + (bad or self.BAD)
            for t in (self.tok.encode(text) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
                if cancel.is_set():
                    return
                yield t
        self.engine.generate = generate

    def text_of(self, b, stream):
        if not stream:
            return b["choices"][0]["message"].get("content") or ""
        return "".join(T.json.loads(x[6:])["choices"][0]["delta"].get("content") or "" for x in b.splitlines() if x.startswith("data: {") and T.json.loads(x[6:])["choices"])

    def test_calls_again(self):
        for lead in ("", "Let me look: "):
            for stream in (False, True):
                with self.subTest(lead=lead, stream=stream):
                    self.model(lead)
                    code, b = self.openai(stream=stream, max_tokens=2000)
                    finish, calls, _ = self.call_of(code, b, stream)
                    self.assertEqual((finish, calls), ("tool_calls", [("read", {"file_path": "C:\\a.js", "limit": 30})]))
                    self.assertEqual(self.text_of(b, stream).strip(), lead.strip())
                    self.assertEqual(len(self.prompts), 2)
                    self.assertIn("no tool named read_file. Nothing was run. The available tools are: read, read_image, edit.", self.prompts[1])
                    self.assertTrue(self.prompts[1].startswith(self.prompts[0]))         # nothing is taken back: the engine goes on from what it holds
                    self.assertNotIn("1170", self.prompts[1])                             # stopped at the name

    def test_any_name(self):
        for name in ("bash", "frobnicate", "search", "Read"):
            with self.subTest(name=name):
                self.model("", self.BAD.replace("read_file", name))
                finish, calls, _ = self.call_of(*self.openai(max_tokens=2000), False)
                self.assertEqual((finish, [c[0] for c in calls]), ("tool_calls", ["read"]))

    def test_a_call_without_its_opening(self):
        for form in ("=read>", "function=read>", "<=read>", "= read>"):
            for stream in (False, True):
                with self.subTest(form=form, stream=stream):
                    self.model("", self.GOOD.replace("<function=read>", form))
                    code, b = self.openai(stream=stream, max_tokens=2000)
                    finish, calls, _ = self.call_of(code, b, stream)
                    self.assertEqual((finish, calls), ("tool_calls", [("read", {"file_path": "C:\\a.js", "limit": 30})]))
                    self.assertEqual(self.text_of(b, stream).strip(), "")
                    self.assertEqual(len(self.prompts), 1)
        self.model("", self.GOOD.replace("<function=read>", "=bash>"))
        self.assertEqual([c[0] for c in self.call_of(*self.openai(max_tokens=2000), False)[1]], ["read"])
        self.assertEqual(len(self.prompts), 2)

    def test_prose_about_the_tag_stays_text(self):
        for text in ("I use a <tool_call> block for this.", "<tool_call> functions are > others", "<tool_call> x = read > 3", "<tool_call> <b>bold</b>"):
            for stream in (False, True):
                with self.subTest(text=text, stream=stream):
                    self.model("", text)
                    code, b = self.openai(stream=stream, max_tokens=2000)
                    self.assertEqual(self.text_of(b, stream).strip(), text)

    def test_one_that_keeps_doing_it_ends_as_text(self):
        self.model("", stubborn=True)
        code, b = self.openai(max_tokens=3000)
        self.assertIn("read_file", self.text_of(b, False))
        self.assertEqual(len(self.prompts), 4)

    def test_templates(self):
        self.assertIsNone(unknown_tool_turn("something else", "x", ["a"]))
        q4 = unknown_tool_turn("Reasoning effort is set to <function={function-name}>", "x", ["a", "b"])
        self.assertIn("<|im_start|>tool\n", q4[0][0])
        self.assertEqual([p[1] for p in q4], [True, False, True])            # names never become special tokens

    def test_in_code_stays_text(self):
        self.model("```\n", self.BAD + "\n```")
        code, b = self.openai()
        self.assertIn("read_file", self.text_of(b, False))
        self.assertEqual(len(self.prompts), 1)

    def test_no_room_left(self):
        self.model("")
        code, b = self.openai(max_tokens=60)
        self.assertEqual(code, 200)
        self.assertEqual(b["choices"][0]["finish_reason"], "length")


for _n in [n for n in dir(T.ForcedToolChoice) if n.startswith("test_") and n not in AskAgain.__dict__]:
    setattr(AskAgain, _n, None)            # (only the helpers of that class)

if __name__ == "__main__":
    unittest.main()
