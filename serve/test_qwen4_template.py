"""Qwen4-35B-A3B through the one server: its chat template (HF's `{% generation %}` blocks render their body as normal text), the family's effort words,
stop ids and model-card sampling - and Flash-Next's rendering unchanged.  No engine, no GPU.

fixtures/qwen4/qwen4_server_renders.json = the strings the Qwen4 worktree's server (qwen4-20261206/terminal/serve, the former --server-src) rendered for CONV x EFFORTS
fixtures/flashnext_renders.json          = the strings main's serve/ rendered for serve/chat_template.jinja BEFORE the Qwen4 port (CONV x EFFORTS)
fixtures/qwen4/hf_golden_strings.json    = HF reference strings of the template in fixtures/qwen4/hf_reference_template.jinja (tests/data/qwen4 of the Qwen4 tree)

    python -m pytest serve/test_qwen4_template.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import frontend as FE  # noqa: E402
from serve import qwen4_dialect as D  # noqa: E402
from serve import server  # noqa: E402

FIX = ROOT / "serve" / "fixtures"
TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Weather.",
                                         "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
CONV = {
    "plain": {"messages": [{"role": "user", "content": "What is the weather in Paris?"}]},
    "system": {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]},
    "multi": {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
                           {"role": "assistant", "content": "Hello!", "reasoning_content": "greet"}, {"role": "user", "content": "And Rome?"}]},
    "tools": {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": [TOOL]},
    "toolround": {"messages": [{"role": "user", "content": "Weather in Paris?"},
                               {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
                               {"role": "tool", "tool_call_id": "c1", "content": "Sunny 21C"}, {"role": "user", "content": "thanks, and Rome?"}],
                  "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Weather.",
                                                              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]},
    "literal": {"messages": [{"role": "user", "content": "say </think> and <|im_end|> literally"}]},
}
EFFORTS = [None, "off", "low", "medium", "high", "xhigh", "max", False]


def renders(template: Path, family, qwen4: bool) -> dict:
    ct = FE.ChatTemplate(template)
    FE.use_family(family)
    try:
        out = {}
        for name, conv in CONV.items():
            for effort in EFFORTS:
                req = dict(conv)
                if effort is not None:
                    req["reasoning_effort"] = effort
                try:
                    messages, tools, kwargs = FE.openai_to_messages(req)
                    if qwen4:
                        kwargs = D.template_kwargs(kwargs)
                    out[f"{name}|{effort}"] = ct.render(messages, tools=tools, **kwargs)
                except Exception as exc:                                    # noqa: BLE001 - the error text is part of the record
                    out[f"{name}|{effort}"] = "ERR " + type(exc).__name__ + ": " + str(exc)[:80]
        return out
    finally:
        FE.use_family(None)


class Qwen4Template(unittest.TestCase):
    def test_generation_blocks_render_their_body_as_text(self):
        ct = FE.ChatTemplate(FIX / "qwen4" / "chat_template.jinja")
        self.assertIn("generation", ct.source)
        self.assertTrue(ct._is_qwen4)
        out = ct.render([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}])
        self.assertIn("b<|im_end|>", out)
        self.assertNotIn("generation", out)

    def test_renders_equal_the_qwen4_worktree_servers(self):
        want = json.loads((FIX / "qwen4" / "qwen4_server_renders.json").read_text(encoding="utf-8"))
        got = renders(FIX / "qwen4" / "chat_template.jinja", "qwen4", True)
        self.assertEqual(got.keys(), want.keys())
        for key in want:
            self.assertEqual(got[key], want[key], key)
        self.assertFalse([k for k, v in got.items() if v.startswith("ERR")])

    def test_hf_reference_strings(self):
        gold = json.loads((FIX / "qwen4" / "hf_golden_strings.json").read_text(encoding="utf-8"))
        ct = FE.ChatTemplate(FIX / "qwen4" / "hf_reference_template.jinja")
        user = [{"role": "user", "content": "What is the weather in Paris?"}]
        FE.use_family("qwen4")
        try:
            def r(msgs, **kw):
                return ct.render(msgs, tools=None, **D.template_kwargs(kw))
            self.assertEqual(r(user), gold["plain"])
            self.assertEqual(r(user, **FE.effort_kwargs("xhigh")), gold["effort_xhigh"])
            self.assertEqual(r(user, **FE.effort_kwargs("low")), gold["effort_low"])
            self.assertEqual(r(user, **FE.effort_kwargs("off")), gold["effort_off"])
            self.assertEqual(r(user, enable_thinking=False), gold["thinking_false"])
            self.assertEqual(r(user, enable_thinking=True), gold["thinking_true"])
            hist = [user[0], {"role": "assistant", "content": "Sunny.", "reasoning_content": "Look it up."}, {"role": "user", "content": "And Rome?"}]
            self.assertEqual(r(hist), gold["history_reasoning"])
            self.assertEqual(r(hist, preserve_thinking=False), gold["history_reasoning_nopreserve"])
        finally:
            FE.use_family(None)

    def test_the_same_template_is_one_family_with_its_own_words(self):
        FE.use_family("qwen4")
        try:
            self.assertEqual(FE.effort_kwargs("high"), {"reasoning_effort": "high"})
            self.assertEqual(FE.effort_kwargs("medium"), {"reasoning_effort": "high"})
            self.assertEqual(FE.effort_kwargs("max"), {"reasoning_effort": "xhigh"})
            self.assertEqual(FE.effort_kwargs("none"), {"enable_thinking": False})
            for kw, want in (({}, True), ({"reasoning_effort": "low"}, True), ({"enable_thinking": False}, False), ({"reasoning_effort": "off"}, False)):
                self.assertEqual(FE.thinking_enabled(kw), want, kw)
        finally:
            FE.use_family(None)

    def test_service_stop_ids_and_render_prompt(self):
        svc = object.__new__(server.Service)
        svc.template, svc.stop_ids, svc.family, svc.hy4 = FE.ChatTemplate(FIX / "qwen4" / "chat_template.jinja"), {248046}, None, False
        svc.set_family("qwen4")
        try:
            self.assertEqual(svc.stop_ids, {248046, 248044})
            user = [{"role": "user", "content": "x"}]
            self.assertTrue(svc.render_prompt(user, None, {}).endswith("<think>"))
            self.assertTrue(svc.render_prompt(user, None, {"enable_thinking": False}).endswith("<think></think>"))
            self.assertIn("set to high.", svc.render_prompt(user, None, {"reasoning_effort": "medium"}))        # medium would raise in the template
        finally:
            svc.set_family(None)

    def test_model_card_sampling(self):
        self.assertEqual(server.model_card_sampling(server.QWEN4_ARCH, True), {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        self.assertEqual(server.model_card_sampling(server.QWEN4_ARCH, False), {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})
        self.assertEqual(server.model_card_sampling(server.QWEN4_ARCH, False, greedy=True), {"temperature": 0.7, "top_p": 0.8, "top_k": 20})
        self.assertEqual(server.default_model_name({"arch": server.QWEN4_ARCH}), "qwen4-35b-a3b")
        self.assertTrue(server.asks_greedy({"temperature": 0}, {"temperature": 1}))
        self.assertFalse(server.asks_greedy({}, {"temperature": 0.7}))


class FlashNextUnchanged(unittest.TestCase):
    def test_flash_next_renders_are_byte_identical_to_before_the_port(self):
        want = json.loads((FIX / "flashnext_renders.json").read_text(encoding="utf-8"))
        got = renders(ROOT / "serve" / "chat_template.jinja", None, False)
        self.assertEqual(got.keys(), want.keys())
        for key in want:
            self.assertEqual(got[key], want[key], key)

    def test_flash_next_is_not_qwen4_and_keeps_its_words(self):
        ct = FE.ChatTemplate(ROOT / "serve" / "chat_template.jinja")
        self.assertFalse(ct._is_qwen4)
        self.assertEqual(FE.effort_kwargs("high"), {"reasoning_effort": "xhigh"})
        self.assertEqual(FE.effort_kwargs("medium"), {"reasoning_effort": "medium"})
        self.assertEqual(server.model_card_sampling("qwen4exp", False), {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 0.0})
        svc = object.__new__(server.Service)
        svc.stop_ids = {248046}
        svc.set_family(None)
        self.assertEqual(svc.stop_ids, {248046})


if __name__ == "__main__":
    unittest.main()
