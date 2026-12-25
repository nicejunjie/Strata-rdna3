"""Image URLs reach public addresses only, by name, by number and after a redirect; the answer does not say what listens where."""
import http.server
import os
import socket
import threading
import unittest
from unittest import mock

from serve import image_url, server
from serve.server import Vision

PNG = b"\x89PNG\r\n\x1a\n"


class Addresses(unittest.TestCase):
    def test_public(self):
        for a in ("8.8.8.8", "2001:4860:4860::8888", "::ffff:8.8.8.8", "64:ff9b::808:808"):
            self.assertTrue(image_url.public(a), a)
        for a in ("127.0.0.1", "0.0.0.0", "10.1.2.3", "172.16.0.1", "192.168.1.1", "169.254.169.254", "100.64.0.1", "224.0.0.1", "255.255.255.255",
                  "::1", "::", "fe80::1%eth0", "fd00::1", "ff02::1", "::ffff:127.0.0.1", "::ffff:192.168.1.1", "64:ff9b::7f00:1", "2002:7f00:1::"):
            self.assertFalse(image_url.public(a), a)

    def test_the_switch(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("STRATA_IMAGE_URL_PRIVATE", None)
            self.assertFalse(image_url.allowed_private({}))
            self.assertFalse(image_url.allowed_private({"image_url_private": "yes"}))
            self.assertTrue(image_url.allowed_private({"image_url_private": True}))
            os.environ["STRATA_IMAGE_URL_PRIVATE"] = "1"
            self.assertTrue(image_url.allowed_private({}))


class Read(unittest.TestCase):
    def setUp(self):
        self.seen = seen = []

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.path, self.headers["Host"]))
                if self.path.startswith("/to/"):
                    self.send_response(302)
                    self.send_header("Location", self.path[4:])
                    self.end_headers()
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(PNG)

            def log_message(self, *a):
                pass
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for k in list(os.environ):
            if k.lower().endswith("_proxy"):
                del os.environ[k]
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.closed = s.getsockname()[1]

    def refused(self, url):
        with self.assertRaises(ValueError) as e:
            Vision.download(url)
        return str(e.exception)

    def test_an_open_and_a_closed_port_of_this_computer_look_the_same(self):
        for host in ("127.0.0.1", "localhost", "[::ffff:127.0.0.1]", "2130706433"):
            for port in (self.port, self.closed):
                self.assertEqual(self.refused(f"http://{host}:{port}/x.png"), image_url.UNREADABLE, (host, port))
        self.assertEqual(self.refused(f"https://127.0.0.1:{self.port}/x.png"), image_url.UNREADABLE)
        self.assertEqual(self.seen, [])

    def test_the_checked_address_is_the_one_used_and_a_redirect_is_checked_again(self):
        """picture.example is "public" here and leads to the test's server; it answers with a redirect to this computer."""
        looked_up, real = [], socket.getaddrinfo

        def look_up(host, port, *a, **k):
            looked_up.append(host)
            return real("127.0.0.1" if host == "picture.example" else host, port, *a, **k)
        judged = iter([True, False, True])
        with mock.patch.object(socket, "getaddrinfo", look_up), mock.patch.object(image_url, "public", lambda a: next(judged)):
            self.assertEqual(self.refused(f"http://picture.example:{self.port}/to/http://127.0.0.1:{self.port}/secret"), image_url.UNREADABLE)
            self.assertEqual([p for p, _ in self.seen], [f"/to/http://127.0.0.1:{self.port}/secret"])
            looked_up.clear()
            self.assertEqual(Vision.download(f"http://picture.example:{self.port}/x.png"), PNG)
        self.assertEqual(looked_up, ["picture.example"])                    # once: there is no second answer to use
        self.assertEqual(self.seen[-1][1], f"picture.example:{self.port}")

    def test_behind_a_proxy(self):
        os.environ["http_proxy"] = f"http://127.0.0.1:{self.port}"
        self.assertEqual(self.refused("http://192.168.7.7/x.png"), image_url.UNREADABLE)
        self.assertEqual(self.seen, [])
        self.assertEqual(Vision.download("http://8.8.8.8/x.png"), PNG)       # the proxy itself may be here

    def test_the_switch_allows_it(self):
        with mock.patch.object(server, "IMAGE_URL_PRIVATE", True):
            self.assertEqual(Vision.download(f"http://localhost:{self.port}/x.png"), PNG)


if __name__ == "__main__":
    unittest.main()
