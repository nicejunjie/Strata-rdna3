"""Run the TP2 text engine under the same HTTP service as Qwen."""
import argparse
import os
import signal
import threading
from contextlib import closing

from serve import frontend, server
from . import _nc_tekken


class Tekken:
    # The native renderer inserts the control IDs directly. A literal [INST] in
    # a user's message must never turn into a delimiter.
    source = ""
    caps = {"supports_system_role": True, "supports_preserve_reasoning": True,
            "supports_tools": False, "supports_tool_calls": False,
            "supports_parallel_tool_calls": False}

    def __init__(self, model):
        self.handle = _nc_tekken.load(model)

    def encode(self, text, parse_special=False, plain=()):
        if parse_special and not plain and text in ("<think>", "</think>"):
            return [34 if text == "<think>" else 35]
        return _nc_tekken.encode(self.handle, text)

    def token_bytes(self, token):
        # The shared parser starts inside reasoning when enabled.
        if token == 34:
            return b""
        if token == 35:
            return b"</think>"
        return _nc_tekken.piece(self.handle, token)

    def decode(self, ids, errors="replace"):
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors)

    def chat(self, messages, tools, kwargs):
        if tools:
            raise ValueError("NemoChonk shared serving currently supports text chat only")
        rows = []
        for message in messages:
            role = message.get("role")
            if role not in ("system", "developer", "user", "assistant") or message.get("tool_calls"):
                raise ValueError("NemoChonk shared serving requires text messages")
            content = message.get("content") or ""
            if isinstance(content, list):
                if any(not isinstance(p, dict) or p.get("type") not in frontend.TEXT_PARTS
                       or not isinstance(p.get("text"), str) for p in content):
                    raise ValueError("NemoChonk shared serving requires text parts")
                content = "".join(p["text"] for p in content)
            reasoning = message.get("reasoning_content") or ""
            if not isinstance(content, str) or not isinstance(reasoning, str):
                raise ValueError("Expected text in content and reasoning_content")
            rows.append((role, content, reasoning))
        effort = kwargs.get("reasoning_effort") or "low"
        if not frontend.thinking_enabled(kwargs):
            effort = "none"
        if effort not in ("none", "low", "medium", "high", "xhigh", "max"):
            raise ValueError("Invalid reasoning effort")
        return _nc_tekken.chat(self.handle, rows, effort)


class NemoService(server.Service):
    def __init__(self, engine, tok):
        super().__init__(engine, tok, tok, model_name="NemoChonk")
        self.stop_ids = {2}
        self.backend = "hip"
        self.gpu_indices = [0, 1]
        self.set_family("nemochonk")

    def encode_prompt(self, messages, tools, kwargs, store=True):
        return self.tok.chat(messages, tools, kwargs)

    def render_prompt(self, *args, **kwargs):
        raise ValueError("NemoChonk renders token IDs directly")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--expert-profile")
    parser.add_argument("--mtp-gguf")
    args = parser.parse_args()
    tok = Tekken(args.model)
    flags = ["--model", args.model, "--tp", "2", "--gpus", "2", "--kv", "bf16",
             "--ctx", str(args.ctx), "--chunk", str(args.chunk), "--profile", "C",
             "--cuda-graph", "0", "--mtp", "1" if args.mtp_gguf else "0"]
    if args.expert_profile:
        flags.extend(["--expert-profile", args.expert_profile])
    if args.mtp_gguf:
        flags.extend(["--mtp-gguf", args.mtp_gguf, "--mtp-depth", "2", "--mtp-adaptive", "0",
                      "--mtp-sample", "1"])
    stopped = threading.Event()
    with closing(server.StrataEngine(args.engine, flags)) as engine:
        svc = NemoService(engine, tok)
        svc.api_key = server.api_key_of(os.environ.get("STRATA_API_KEY", ""))
        try:
            with server.serve(svc, host=args.host, port=args.port) as httpd:
                signal.signal(signal.SIGTERM, lambda *_: stopped.set())
                print(f"NemoChonk ready at http://{args.host}:{httpd.server_port}", flush=True)
                try:
                    stopped.wait()
                finally:
                    httpd.shutdown()
        finally:
            if getattr(svc, "telemetry", None):
                svc.telemetry.close()


if __name__ == "__main__":
    main()
