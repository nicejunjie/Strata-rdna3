"""ignore_eos: true bans the model's end-of-turn ids through logit_bias (serial engines); --batch fails closed."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import urllib.error
import urllib.request

from serve.logit_bias import validate_request, with_ignore_eos
from serve.server import EOS_IDS, ByteTokenizer, MockEngine, Service, StrataEngine, serve
from serve.frontend import ChatTemplate

EOS = (248044, 248046)       # <|endoftext|>, <|im_end|> (Qwen): what svc.stop_ids holds for the production models


class Merge(unittest.TestCase):
    def test_absent_or_false_is_the_same_object(self):
        for req in ({"messages": [], "logit_bias": {"7": 2}}, {"messages": [], "ignore_eos": False}, {}):
            self.assertIs(with_ignore_eos(req, EOS, 248320), req)

    def test_true_bans_every_eos_and_merges(self):
        req = {"ignore_eos": True, "logit_bias": {"7": 2.5, "248046": 5}}
        out = with_ignore_eos(req, EOS, 248320)
        self.assertEqual(out["logit_bias"], {"7": 2.5, "248044": -100.0, "248046": -100.0})   # the ban wins
        self.assertEqual(req["logit_bias"], {"7": 2.5, "248046": 5})                        # caller's dict untouched
        self.assertEqual(StrataEngine.sampling_keys(out), " logit_bias=7:2.5,248044:-100,248046:-100")
        pairs = with_ignore_eos({"ignore_eos": True, "logit_bias": [[9, False]]}, EOS, 248320)
        self.assertEqual(pairs["logit_bias"], {"9": -100.0, "248044": -100.0, "248046": -100.0})
        alone = with_ignore_eos({"ignore_eos": True}, EOS, 248320)
        self.assertEqual(StrataEngine.sampling_keys(alone), " logit_bias=248044:-100,248046:-100")

    def test_bad_values(self):
        for bad in (1, "true", 0, [True]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                with_ignore_eos({"ignore_eos": bad}, EOS, 248320)
        with self.assertRaises(ValueError):
            with_ignore_eos({"ignore_eos": True}, (), 248320)

    def test_batch_and_capability_fail_closed(self):
        req = with_ignore_eos({"ignore_eos": True}, EOS, 248320)
        with self.assertRaisesRegex(ValueError, "ignore_eos: continuous batching is not supported"):
            validate_request(req, SimpleNamespace(info={"logit_bias": 1}, batch=2), 248320)
        with self.assertRaisesRegex(ValueError, "ignore_eos: this engine does not support token biases"):
            validate_request(req, SimpleNamespace(info={}), 248320)
        self.assertEqual(validate_request(req, SimpleNamespace(info={"logit_bias": 1}), 248320),
                         {248044: -100.0, 248046: -100.0})


class Http(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "ok", max_context=4096)
        self.engine.info = {"logit_bias": 1}
        self.seen = []
        plain = self.engine.generate

        def generate(ids, max_new, sampling, cancel, embeddings=None):
            self.seen.append(dict(sampling or {}))
            return plain(ids, max_new, sampling, cancel, embeddings)
        self.engine.generate = generate
        self.svc = Service(self.engine, self.tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, **extra):
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, **extra}
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())

    def test_eos_ids_come_from_the_tokenizer(self):
        self.assertTrue(self.svc.stop_ids)
        self.assertEqual(set(EOS_IDS), set(EOS))   # the engine's default --eos-ids, mirrored by the server

    def test_absent_sends_the_request_unchanged(self):
        self.post(logit_bias={"7": 2})
        self.assertNotIn("ignore_eos", self.seen[-1])
        self.assertEqual(self.seen[-1]["logit_bias"], {"7": 2})
        self.post()
        self.assertNotIn("logit_bias", self.seen[-1])

    def test_true_reaches_the_engine_as_a_ban(self):
        self.post(ignore_eos=True, logit_bias={"7": 2})
        want = {"7": 2.0, **{str(t): -100.0 for t in sorted(self.svc.stop_ids)}}
        self.assertEqual(self.seen[-1]["logit_bias"], want)

    def test_batch_is_a_400(self):
        self.engine.batch = 2
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.post(ignore_eos=True)
        with caught.exception as response:
            self.assertEqual(response.code, 400)
            self.assertIn("ignore_eos: continuous batching is not supported", json.loads(response.read())["error"]["message"])
        self.assertEqual(self.seen, [])
