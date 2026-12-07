"""A language model that answers from a script.

The agent, its tools and its judge are real pydantic-ai agents, and the
only thing this file fakes is the model behind them: a small HTTP server
that speaks the OpenAI chat completions API and decides what to answer
from the tools it is offered and from the messages it has already seen.

That is enough to test the parts of Module 2 that decide the answers: the
tool calls and their count, the refusal of six prompts before any GPU is
touched, the reviews of the judge, and the gate in front of the video.

The fake judge is a good judge, in the way the course's three fixtures
ask for: it rejects the image with a person in it under either brief, and
it rejects the image with a signature in the corner only when the brief
forbids readable text or logos.
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

#: The tools the agent has. Anything else in the tool list is the output
#: of the run, which pydantic-ai asks for as a tool of its own.
AGENT_TOOLS = (
    "start_endpoint",
    "stop_endpoint",
    "generate_image",
    "generate_keyframe_options",
    "review_image",
    "generate_video",
)

#: The fixture name, and the verdict it gets with the full brief and with
#: the short one.
FIXTURE_VERDICTS = {
    "02-first-image.png": ("PASS", "PASS"),
    "2b_gift_under_stars.webp": ("RETRY", "RETRY"),
    "h100_k01_illustration.png": ("RETRY", "PASS"),
}


def fixture_digests(fixtures: Path) -> dict[str, tuple[str, str]]:
    """The digest of every fixture, and the verdicts it gets in each brief."""
    digests: dict[str, tuple[str, str]] = {}
    for name, verdicts in FIXTURE_VERDICTS.items():
        digest = hashlib.sha256((fixtures / name).read_bytes()).hexdigest()
        digests[digest] = verdicts
    return digests


def _image_digest(messages: list[dict[str, Any]]) -> str | None:
    """The digest of the image in the messages, if there is one."""
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") != "image_url":
                continue
            url = (part.get("image_url") or {}).get("url") or ""
            _, _, payload = url.partition(",")
            if not payload:
                continue
            try:
                return hashlib.sha256(base64.b64decode(payload)).hexdigest()
            except Exception:
                return None
    return None


def _calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every tool call the agent has made, in order."""
    calls: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except ValueError:
                arguments = {}
            calls.append(
                {
                    "id": call.get("id") or "",
                    "name": function.get("name") or "",
                    "arguments": arguments,
                }
            )
    return calls


def _called_names(messages: list[dict[str, Any]]) -> list[str]:
    """The names of the tools the agent has called so far."""
    return [call["name"] for call in _calls(messages)]


def _tool_results(messages: list[dict[str, Any]], name: str) -> list[str]:
    """The strings that one tool returned, in the order they were returned."""
    wanted = {call["id"] for call in _calls(messages) if call["name"] == name}
    results: list[str] = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        if wanted and message.get("tool_call_id") not in wanted:
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            results.append(content)
    return results


def _instructions(messages: list[dict[str, Any]]) -> str:
    """The instructions the agent or the judge was given."""
    parts: list[str] = []
    for message in messages:
        if message.get("role") == "system":
            content = message.get("content")
            if isinstance(content, str):
                parts.append(content)
    return chr(10).join(parts)


class FakeLLM:
    """The model behind the agent, and the record of what it was asked."""

    def __init__(self, fixtures: Path) -> None:
        self.digests = fixture_digests(fixtures)
        self.requests: list[dict[str, Any]] = []
        self.calls = 0

    # -- the server ---------------------------------------------------------
    def start(self) -> str:
        """Start the server and return the base URL of it."""
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.server = server
        self.thread = thread
        return f"http://127.0.0.1:{server.server_address[1]}/v1"

    def stop(self) -> None:
        """Stop the server."""
        self.server.shutdown()
        self.server.server_close()

    # -- the answers --------------------------------------------------------
    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        """One answer, from the tools offered and the messages so far."""
        self.requests.append(body)
        self.calls += 1
        messages = body.get("messages") or []
        tools = body.get("tools") or []
        names = [(tool.get("function") or {}).get("name") or "" for tool in tools]
        output_tool = next((name for name in names if name not in AGENT_TOOLS), None)

        response_format = body.get("response_format") or {}
        schema: dict[str, Any] = {}
        if response_format.get("type") == "json_schema":
            schema = (response_format.get("json_schema") or {}).get("schema") or {}
        elif output_tool is not None:
            for tool in tools:
                function = tool.get("function") or {}
                if function.get("name") == output_tool:
                    schema = function.get("parameters") or {}
                    break

        # The judge: a structured answer, with or without a tool for it.
        if "verdict" in (schema.get("properties") or {}):
            value = self._review(messages)
            if response_format:
                return self._answer(json.dumps(value))
            return self._tool_call(output_tool, value)

        # The agent: the next tool call, or the answer of the run.
        call = self._next_call(messages, names)
        if call is not None:
            name, arguments = call
            return self._tool_call(name, arguments)

        if schema.get("type") == "array":
            value = self._options(messages)
            if response_format:
                return self._answer(json.dumps(value))
            return self._tool_call(output_tool, {"response": value})

        if output_tool is not None:
            properties = schema.get("properties") or {}
            inner = properties.get("response")
            if isinstance(inner, dict) and inner.get("type") == "array":
                return self._tool_call(
                    output_tool, {"response": self._options(messages)}
                )
            if inner is not None:
                return self._tool_call(output_tool, {"response": "The card is made."})
            return self._tool_call(output_tool, self._options(messages))

        return self._answer("The run is done.")

    def _review(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """The judge's verdict about the image in the messages."""
        digest = _image_digest(messages)
        verdicts = self.digests.get(digest or "")
        if verdicts is None:
            return {"verdict": "PASS", "problems": [], "fix": ""}
        full, short = verdicts
        forbids_text = "readable text or letters" in _instructions(messages)
        verdict = full if forbids_text else short
        if verdict == "PASS":
            return {"verdict": "PASS", "problems": [], "fix": ""}
        return {
            "verdict": "RETRY",
            "problems": ["something in the image breaks the brief"],
            "fix": "change the prompt so that it does not",
        }

    def _next_call(
        self, messages: list[dict[str, Any]], names: list[str]
    ) -> tuple[str, dict[str, Any]] | None:
        """The next tool call of the agent, if there is one."""
        called = _called_names(messages)

        if "start_endpoint" in names and "start_endpoint" not in called:
            return ("start_endpoint", {"model": "sana"})
        if "generate_image" in names and "generate_image" not in called:
            return (
                "generate_image",
                {"prompt": "a red bicycle with a big bow on a green lawn"},
            )
        if "stop_endpoint" in names and "stop_endpoint" not in called:
            return ("stop_endpoint", {"model": "sana"})

        if "generate_keyframe_options" in names:
            batches = called.count("generate_keyframe_options")
            if batches == 0:
                # Six prompts, and the tool takes four. The call is refused
                # before any GPU is touched.
                return (
                    "generate_keyframe_options",
                    {"prompts": [f"option {index}" for index in range(6)]},
                )
            if batches == 1:
                return (
                    "generate_keyframe_options",
                    {"prompts": ["one", "two", "three", "four"]},
                )

        if "review_image" in names:
            options = self._options(messages)
            reviewed = {
                call["arguments"].get("image")
                for call in _calls(messages)
                if call["name"] == "review_image"
            }
            for option in options:
                if option not in reviewed:
                    return ("review_image", {"image": option})

        if "generate_video" in names and "generate_video" not in called:
            options = self._options(messages)
            if options:
                return (
                    "generate_video",
                    {
                        "prompt": "a slow camera drift, softly falling leaves",
                        "keyframe": options[0],
                    },
                )

        return None

    def _options(self, messages: list[dict[str, Any]]) -> list[str]:
        """The keyframe options the agent has, from the tool results.

        A call that was refused leaves a message behind as well, and that
        message is the text of the refusal and not a list of images, so
        only the results that are lists are read.
        """
        options: list[str] = []
        for result in _tool_results(messages, "generate_keyframe_options"):
            try:
                value = json.loads(result)
            except ValueError:
                continue
            if not isinstance(value, list):
                continue
            for name in value:
                if isinstance(name, str) and name not in options:
                    options.append(name)
        return options

    # -- the format ---------------------------------------------------------
    def stream(self, payload: dict[str, Any]) -> bytes:
        """The answer as a stream of events.

        pydantic-ai asks for a stream when the run has an event stream
        handler, which is how the tool calls are printed, so the fake has to
        speak the streaming API as well.
        """
        choice = payload["choices"][0]
        message = choice["message"]
        base = {
            "id": payload["id"],
            "object": "chat.completion.chunk",
            "created": payload["created"],
            "model": payload["model"],
        }
        delta: dict[str, Any] = {"role": "assistant"}
        if message.get("tool_calls"):
            delta["tool_calls"] = [
                {
                    "index": index,
                    "id": call["id"],
                    "type": "function",
                    "function": call["function"],
                }
                for index, call in enumerate(message["tool_calls"])
            ]
        else:
            delta["content"] = message.get("content") or ""
        chunks = [
            {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {
                **base,
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}
                ],
            },
            {**base, "choices": [], "usage": payload["usage"]},
        ]
        text = "".join(
            "data: " + json.dumps(chunk) + chr(10) + chr(10) for chunk in chunks
        )
        return (text + "data: [DONE]" + chr(10) + chr(10)).encode("utf-8")

    def _answer(self, content: str) -> dict[str, Any]:
        return {
            "id": f"chatcmpl-{self.calls}",
            "object": "chat.completion",
            "created": 1767225600,
            "model": "fake",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    def _tool_call(self, name: str, arguments: Any) -> dict[str, Any]:
        return {
            "id": f"chatcmpl-{self.calls}",
            "object": "chat.completion",
            "created": 1767225600,
            "model": "fake",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_{self.calls}",
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(arguments),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }


def make_handler(fake: FakeLLM) -> type[BaseHTTPRequestHandler]:
    """The request handler, with the model behind it inside it."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802 - the name is the library's
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw.decode("utf-8") or "{}")
            except ValueError:
                body = {}
            answer = fake.reply(body)
            if body.get("stream"):
                payload = fake.stream(answer)
                content_type = "text/event-stream"
            else:
                payload = json.dumps(answer).encode("utf-8")
                content_type = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return Handler
