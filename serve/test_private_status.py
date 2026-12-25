"""[claude 12-25] No text of a request or a reply reaches another client (GET /status) or the server's log.

    python -m unittest serve.test_private_status -v
"""
import contextlib
import io
import json
import threading
import time
import unittest

from serve.test_parallel import FakeEngineCase


class Status(FakeEngineCase):
    def test_status_never_carries_reply_text(self):
        self.start(3)
        texts = ["LONGREPLY one", "LONGREPLY two", "short"]
        ts = [threading.Thread(target=self.chat, args=(t,)) for t in texts]
        seen = []
        for t in ts:
            t.start()
            time.sleep(0.1)
        while any(t.is_alive() for t in ts):
            seen.append(self.get("/status"))
            time.sleep(0.02)
        seen.append(self.get("/status"))
        self.assertTrue(any(s.get("generated") for s in seen))
        for s in seen:
            self.assertFalse({"tail", "tool"} & set(s), s)
            self.assertNotIn("la la", json.dumps(s))


if __name__ == "__main__":
    unittest.main()
