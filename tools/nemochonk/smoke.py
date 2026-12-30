"""Live test for a local NemoChonk instance started by serve_nc."""
import json
import os
import sys
import urllib.request


def smoke(port):
    root = f"http://127.0.0.1:{port}"
    api_key = os.environ.get("STRATA_API_KEY", "")

    def open_path(path, data=None):
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(root + path, data=json.dumps(data).encode() if data else None,
                                     headers=headers)
        return urllib.request.urlopen(req, timeout=120)

    for path in ("/", "/health", "/props", "/metrics", "/v1/models"):
        with open_path(path) as r:
            body = r.read()
            if path != "/":
                payload = json.loads(body)
                if path == "/metrics":
                    print("metrics", list(payload)[:15])
            print(path, r.status, len(body))
    chat = "/v1/chat/completions"
    messages = [{"role": "user", "content": "What is 17 plus 25? Reply with only the number."}]
    req = dict(model="NemoChonk", messages=messages, temperature=0, max_tokens=64, reasoning_effort="none")
    with open_path(chat, req) as r:
        answer = json.load(r)["choices"][0]["message"]["content"]
    print("answer", repr(answer))
    if "42" not in answer:
        raise AssertionError(answer)
    messages.extend([{"role": "assistant", "content": answer},
                     {"role": "user", "content": "Add 3 to that result. Reply with only the number."}])
    req.update(stream=True, reasoning_effort="low", max_tokens=256)
    content, reasoning, done = "", "", False
    with open_path(chat, req) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            for choice in json.loads(line[6:])["choices"]:
                delta = choice.get("delta", {})
                content += delta.get("content") or ""
                reasoning += delta.get("reasoning_content") or ""
    print("stream", repr(content), len(reasoning), done)
    if not done or "45" not in content or not reasoning or "[THINK]" in content:
        raise AssertionError("stream did not return the expected follow-up and reasoning")


if __name__ == "__main__":
    smoke(int(sys.argv[1]))
