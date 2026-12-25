"""[claude 12-25] What a request may ask of the server: files, engine switches, numbers, time.

    python -m unittest serve.test_request_guard -v
"""
import contextlib
import http.server
import io
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import serve.server as server
from serve.frontend import ChatTemplate
from serve.server import (ByteTokenizer, EngineStuck, GpuBusy, MockEngine, Service, Vision, check_request_sampling, serve)

ROOT = Path(__file__).resolve().parents[1]
PNG = b"\x89PNG\r\n\x1a\n"
FAR = {"X-Forwarded-For": "192.168.1.30"}


class Http(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok", max_context=8192), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.sampling = []
        run = self.svc.engine.generate

        def generate(ids, max_new, sampling, cancel, *a, **k):
            self.sampling.append(dict(sampling or {}))
            return run(ids, max_new, sampling, cancel, *a, **k)
        self.svc.engine.generate = generate

    def raw(self, data, wait=10):
        with socket.create_connection(self.httpd.server_address, timeout=wait) as s:
            s.sendall(data)
            out = b""
            with contextlib.suppress(ConnectionError):
                while piece := s.recv(65536):
                    out += piece
        return out.decode()

    def post(self, path, body, headers=None):
        """-> (status, the answer's text, what the server printed)"""
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        head = {"Content-Type": "application/json", "Host": "127.0.0.1", "Content-Length": len(body), **(headers or {})}
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            out = self.raw(f"POST {path} HTTP/1.0\r\n".encode() + b"".join(f"{k}: {v}\r\n".encode() for k, v in head.items())
                           + b"\r\n" + body)
        return int(out.split()[1]) if out else 0, out.partition("\r\n\r\n")[2], said.getvalue()

    def chat(self, content="hi", **more):
        return {"messages": [{"role": "user", "content": content}], "max_tokens": 8, "reasoning_effort": "none", **more}


class Files(Http):
    ROUTES = (("/v1/chat/completions", lambda src: {"messages": [{"role": "user", "content": [
                  {"type": "image_url", "image_url": {"url": src}}]}]}),
              ("/v1/responses", lambda src: {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": src}]}]}))

    def test_a_file_only_for_a_client_on_this_computer(self):
        self.svc.vision = mock.Mock(spec=["encode", "dir"])
        self.svc.vision.encode.side_effect = ValueError("read")
        for path, body in self.ROUTES:
            with self.subTest(path):
                code, text, _ = self.post(path, body("/etc/hostname"), FAR)
                self.assertEqual(code, 400)
                self.assertIn("only for a client on that computer", text)
                self.svc.vision.encode.assert_not_called()
                self.assertEqual(self.post(path, body("/etc/hostname"), FAR)[1], self.post(path, body("/no/such/file"), FAR)[1])
                self.post(path, body("/etc/hostname"))
                self.svc.vision.encode.assert_called_once()
                self.svc.vision.encode.reset_mock()
                self.post(path, body("data:image/png;base64,AAAA"), FAR)        # (a picture of its own: as ever)
                self.svc.vision.encode.assert_called_once()
                self.svc.vision.encode.reset_mock()

    def test_the_address_of_the_connection_counts(self):
        with mock.patch.object(self.httpd.RequestHandlerClass, "address_string", lambda s: "x"), \
                mock.patch.object(server.Server, "get_request", lambda s: (s.socket.accept()[0], ("192.168.1.30", 5))):
            code, text, _ = self.post(*[(p, b("/etc/hostname")) for p, b in self.ROUTES][0])
        self.assertEqual(code, 400)
        self.assertIn("only for a client on that computer", text)

    def test_loopback_addresses(self):
        for x in ("127.0.0.1", "127.8.0.1", "::1", "[::1]", "::ffff:127.0.0.1", "127.0.0.1:80", "[::1]:80"):
            self.assertTrue(server.loopback_address(x), x)
        for x in ("192.168.1.2", "10.0.0.1:80", "fe80::1", "::ffff:10.0.0.1", "localhost", "unknown", ""):
            self.assertFalse(server.loopback_address(x), x)

    def test_regular_files_up_to_the_limit(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(server, "IMAGE_URL_MAX", 100):
            f = Path(d) / "x.png"
            f.write_bytes(PNG + b"x" * 92)
            self.assertEqual(len(Vision.load(str(f))), 100)
            f.write_bytes(PNG + b"x" * 93)
            with self.assertRaisesRegex(ValueError, "is over"):
                Vision.load(str(f))
            if hasattr(os, "mkfifo"):                                # it became a pipe after the first look
                os.mkfifo(Path(d) / "pipe")
                got = []

                def load():
                    try:
                        got.append(Vision.load(str(Path(d) / "pipe")))
                    except ValueError as e:
                        got.append(str(e))
                with mock.patch.object(server.os.path, "isfile", return_value=True):
                    t = threading.Thread(target=load, daemon=True)
                    t.start()
                    t.join(3)
                self.assertEqual(got, ["an image file must be a regular file"])


class Switches(Http):
    SENT = {"strata_tune": {"env": {"STRATA_X": 1}}, "strata_checkpoint": False, "experimental_speed_projection": False}

    def test_engine_switches_only_from_this_computer_or_the_config(self):
        self.assertEqual(self.post("/v1/chat/completions", self.chat(**self.SENT))[0], 200)
        self.assertEqual({k: self.sampling[-1].get(k) for k in self.SENT}, self.SENT)
        self.assertEqual(self.post("/v1/chat/completions", self.chat(temperature=0.5, **self.SENT), FAR)[0], 200)
        self.assertFalse(set(self.SENT) & set(self.sampling[-1]))
        self.assertEqual(self.sampling[-1]["temperature"], 0.5)
        self.svc.sampling_defaults = {"strata_tune": {"pcie_frac": 0.5}}
        self.post("/v1/chat/completions", self.chat(**self.SENT), FAR)
        self.assertEqual(self.sampling[-1]["strata_tune"], {"pcie_frac": 0.5})

    def test_shared_settings(self):
        self.assertEqual(self.post("/settings", {"defaults": {"experimental_speed_projection": False, "top_k": 5}}, FAR)[0], 200)
        self.assertEqual(self.svc.shared, {"top_k": 5})

    def test_the_monitor_of_every_request_is_not_turned_on_from_elsewhere(self):
        with tempfile.TemporaryDirectory() as d:
            self.svc.config_path = str(Path(d) / "c.json")
            Path(self.svc.config_path).write_text("{}")
            ask = {"set": {"api_monitor": True}}
            self.assertEqual(self.post("/config", ask, FAR)[0], 400)
            self.assertEqual(Path(self.svc.config_path).read_text(), "{}")
            self.assertEqual(self.post("/config", ask)[0], 200)


class Numbers(Http):
    def test_non_finite_numbers_are_a_400(self):
        base = json.dumps(self.chat())[:-1]
        for field in ("temperature", "presence_penalty", "max_tokens", "max_completion_tokens", "top_p", "anything"):
            for value in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999"):
                with self.subTest(field=field, value=value):
                    code, text, _ = self.post("/v1/chat/completions", f'{base}, "{field}": {value}}}'.encode())
                    self.assertEqual(code, 400, text)
        self.assertEqual(self.sampling, [])
        self.assertEqual(self.post("/v1/messages", b'{"max_tokens": 1e999, "messages": [{"role": "user", "content": "x"}]}')[0], 400)
        self.assertEqual(self.post("/v1/responses", b'{"input": "x", "temperature": NaN}')[0], 400)
        self.assertEqual(self.post("/settings", b'{"defaults": {"temperature": NaN}}')[0], 400)
        self.assertEqual(self.post("/v1/chat/completions", self.chat(temperature=0.25, top_p=1e-3))[0], 200)

    def test_json_nested_too_deeply_is_a_400(self):
        for depth in (300, 1000, 3000, 100000):
            tools = b'[{"type": "function", "function": {"name": "f", "parameters": ' + b'{"a": ' * depth + b"1" + b"}" * depth + b"}}]"
            for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                with self.subTest(depth=depth, path=path):
                    body = json.dumps(self.chat())[:-1].encode() + b', "input": "x", "tools": ' + tools + b"}"
                    self.assertIn(self.post(path, body)[0], (200, 400) if depth == 300 else (400,))

    def test_sampling_values(self):
        for bad in (float("nan"), float("inf"), 10 ** 400, "nan", "1e999"):
            with self.subTest(bad=str(bad)[:9]), self.assertRaisesRegex(ValueError, "temperature: a number"):
                check_request_sampling({"temperature": bad})


class Slow(Http):
    def test_a_head_that_never_ends(self):
        with mock.patch.object(server, "HEAD_S", 1.0):
            s = socket.create_connection(self.httpd.server_address, timeout=8)
            self.addCleanup(s.close)
            t0 = time.monotonic()
            with contextlib.suppress(OSError):
                s.sendall(b"GET /health HTTP/1.0\r\n")
                s.settimeout(0.2)
                while time.monotonic() - t0 < 6:                      # a header now and then
                    s.sendall(b"X: y\r\n")
                    with contextlib.suppress(TimeoutError):
                        if s.recv(10) == b"":
                            break
            self.assertLess(time.monotonic() - t0, 4)

    def test_a_body_that_stops(self):
        with mock.patch.object(server, "BODY_S", 0.5):
            t0 = time.monotonic()
            out = self.raw(b"POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: 50\r\n\r\n{")
            self.assertIn(" 408 ", out.splitlines()[0])
            self.assertLess(time.monotonic() - t0, 4)

    def test_a_slow_body_and_a_slow_reader_are_served(self):
        with mock.patch.object(server, "HEAD_S", 0.6), mock.patch.object(server, "BODY_S", 0.6):
            body = json.dumps(self.chat()).encode()
            with socket.create_connection(self.httpd.server_address, timeout=10) as s:
                s.sendall(b"POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
                          % len(body))
                for i in range(0, len(body), len(body) // 5 + 1):
                    time.sleep(0.3)
                    s.sendall(body[i:i + len(body) // 5 + 1])
                time.sleep(1.5)
                self.assertIn(b"200", s.recv(65536))

    def test_chunk_sizes_are_hex_digits(self):
        head = b"POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
        for size in (b"0x2", b"+2", b"0_2", b"-2", b""):
            self.assertIn(" 400 ", self.raw(head + size + b"\r\n{}\r\n0\r\n\r\n").splitlines()[0], size)


class Download(unittest.TestCase):
    def setUp(self):                 # the servers here are on this computer
        allowed = mock.patch.object(server, "IMAGE_URL_PRIVATE", True)
        allowed.start()
        self.addCleanup(allowed.stop)

    def serve(self, get):
        class H(http.server.BaseHTTPRequestHandler):
            do_GET = get

            def log_message(self, *a):
                pass
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return f"http://127.0.0.1:{httpd.server_address[1]}"

    def test_a_drip_ends(self):
        def get(h):
            if h.path == "/body":
                h.send_response(200)
                h.end_headers()
            else:
                h.wfile.write(b"HTTP/1.0 200 OK\r\nX: ")
            with contextlib.suppress(OSError):
                for _ in range(60):
                    h.wfile.write(b"x")
                    h.wfile.flush()
                    time.sleep(0.1)
        base = self.serve(get)
        for path in ("/body", "/head"):
            with self.subTest(path), mock.patch.object(server, "IMAGE_URL_S", 0.7):
                t0 = time.monotonic()
                with self.assertRaisesRegex(ValueError, "more than 0.7 s"):
                    Vision.download(base + path)
                self.assertLess(time.monotonic() - t0, 3)

    def test_redirects(self):
        def get(h):
            n = int(h.path[1:])
            h.send_response(302 if n else 200)
            if n:
                h.send_header("Location", f"/{n - 1}" if n < 50 else "ftp://127.0.0.1/x")
            h.end_headers()
            if not n:
                h.wfile.write(PNG)
        base = self.serve(get)
        self.assertEqual(Vision.download(base + "/3"), PNG)
        for n in (8, 60):
            with self.subTest(n), self.assertRaises(ValueError):
                Vision.download(f"{base}/{n}")


class MidStream(Http):
    def test_an_error_after_the_stream_began_is_an_event_not_a_second_answer(self):
        bodies = {"/v1/chat/completions": self.chat(stream=True), "/v1/messages": self.chat(stream=True),
                  "/v1/responses": {"input": "x", "stream": True}}
        for error in (GpuBusy("no slot is free"), EngineStuck("still releasing")):
            def generate(*a, **k):
                raise error
                yield
            self.svc.engine.generate = generate
            for path, body in bodies.items():
                with self.subTest(path=path, error=type(error).__name__):
                    code, text, _ = self.post(path, body)
                    self.assertEqual(code, 200)
                    self.assertNotIn("HTTP/1.0", text)
                    self.assertIn(str(error), text)


class Log(Http):
    def test_no_text_of_a_request_in_the_log(self):
        secret = "geheim-xyz"
        for path, body in (("/v1/chat/completions", self.chat(temperature=f"{secret}")),
                           ("/v1/chat/completions", self.chat(reasoning_budget_tokens=secret)),
                           ("/v1/chat/completions", {"messages": secret}),
                           ("/v1/chat/completions", {"messages": {secret: secret}})):
            with self.subTest(body=str(body)):
                code, _, log = self.post(path, body)
                self.assertEqual(code, 400)
                self.assertIn("[strata] 400", log)
                self.assertNotIn(secret, log)
        with mock.patch.dict(os.environ, {"STRATA_DEBUG": "1"}):
            self.svc.engine.script = ByteTokenizer().encode(secret) + self.svc.engine.script[-1:]
            self.svc.engine.scripts = [self.svc.engine.script]
            code, _, log = self.post("/v1/chat/completions", self.chat(secret))
        self.assertEqual(code, 200)
        self.assertIn("prompt_tokens=", log)
        self.assertIn("raw: ", log)
        self.assertNotIn(secret, log)

    def test_an_error_is_logged_without_what_it_quotes(self):
        self.assertEqual(server.for_the_log(ValueError("""top_k='it's "secret"': an integer""")), "top_k=[...]: an integer")
        self.assertEqual(server.for_the_log(ValueError("max_tokens: a number")), "max_tokens: a number")


del Http
if __name__ == "__main__":
    unittest.main()
