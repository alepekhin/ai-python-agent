#!/usr/bin/env python3
from __future__ import annotations

import base64
import contextlib
import http.server
import io
import json
import os
import pty
import select
import sys
import tempfile
import threading
import time
import types
import typing
import unittest
import urllib.error
import urllib.request
import wave
from collections.abc import Generator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar, TypedDict, cast, override

try:  # POSIX-only, as in the agent
    import readline
except ImportError:
    readline = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).parent))

import agent

FAKE_DDG_HTML = """\
<html><body>
<div class="result">
  <h2><a class="result__a" href="https://example.com">Example Result</a></h2>
  <a class="result__snippet" href="https://example.com">This is a fake snippet about the topic.</a>
</div>
<div class="result">
  <h2><a class="result__a" href="https://example2.com">Second Result</a></h2>
  <a class="result__snippet" href="https://example2.com">Another snippet with more info.</a>
</div>
</body></html>
"""


FAKE_METEO_HTML = """\
<html><body>
<div class="last-report">
<div class="current-temp"><span class="t8">+8&deg;</span><span class="apparent">Ощущается как +7&deg;</span></div>
<div class="conditions"><div class="main"><ul>
<li class="condition-descr">облачно</li>
<li title="Ветер в румбах горизонта (откуда дует)">Ветер: <span>2</span> м/с, южный, юго-восточный</li>
<li title="Атмосферное давление на уровне станции">Давление: <span>766</span> мм рт.ст.</li>
<li>Влажность воздуха: <span>71</span>%</li>
</ul></div>
<div class="ext forecast"><ul>
<li class="t8"><div class="ext-wrap"><span class="ext-time">Днём</span><span class="ext-cond"><img src="/img/icons/cloudy.png" alt="Днём Облачно">+7°</span><span class="ext-text">Облачно</span></div></li>
<li class="t6"><div class="ext-wrap"><span class="ext-time">Вечером</span><span class="ext-cond"><img src="/img/icons/cloudy.png" alt="Вечером Облачно">+6°</span><span class="ext-text">Облачно</span></div></li>
<li class="t6"><div class="ext-wrap"><span class="ext-time">Ночью</span><span class="ext-cond"><img src="/img/icons/cloudy.png" alt="Ночью Облачно">+5°</span><span class="ext-text">Облачно</span></div></li>
</ul></div>
<div class="report-time"><p>Сводка зафиксирована 21 мин назад (в 11:00), в аэропорту Пулково.</p></div>
</div>
<div class="clear"></div></div>
<table id="forecast"><tr>
<td><!-- Дата и день недели --><div class="dt red"><big title="В воскресенье">вс</big>1 Ноября</div><div class="wtr t8"><img src="/img/icons/cloudy.png" title="Облачно"><big>+7°</big><p>Облачно</p></div><div class="nprt t6">Ночью: <span class="n_tmp">+5°</span></div><div class="inf"><p title="Ветер южный, 1.4 м/с"><span class="v">Ю, 1</span> м/с</p><p title="Атм. давление 1018 гПа"><span class="v">764</span> мм</p><p title="Влажность воздуха 97%"><span class="v">97</span> %</p></div></td>
<td class="cl"></td>
<td><div class="dt"><big title="В понедельник">пн</big>2 Ноября</div><div class="wtr t6"><img src="/img/icons/cloudy.png" title="Облачно"><big>+6°</big><p>Облачно</p></div><div class="nprt t4">Ночью: <span class="n_tmp">+4°</span><img class="nPh" src="/img/icons/rain.png" title="Небольшой дождь"></div><div class="inf_r"><p title="Ветер юго-западный, 2.3 м/с"><span class="v">ЮЗ, 2</span> м/с</p><p title="Атм. давление 1014 гПа"><span class="v">760</span> мм</p><p title="Влажность воздуха 88%"><span class="v">88</span> %</p></div></td>
</tr></table>
</body></html>
"""


class FakePayload(TypedDict):
    """The parts of a chat request the fake model and the tests look at."""

    model: str
    messages: list[agent.Message]
    reasoning_effort: str


class HttpResponse(typing.Protocol):
    """The part of an URL response the tests read."""

    status: int
    headers: Mapping[str, str]

    def read(self) -> bytes: ...
    def __enter__(self) -> HttpResponse: ...
    def __exit__(self, *exc: object) -> object: ...


class VoiceCalls(TypedDict):
    """What the fake voice modules record for a test to inspect."""

    downloaded: list[tuple[str, str]]
    loaded: list[tuple[str, str]]
    spoken: list[tuple[str, str]]
    played: list[tuple[int, int]]


def decode_json(raw: str | bytes) -> agent.JsonObject:
    """Decode a JSON response, narrowing the result at the boundary."""
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    return cast("agent.JsonObject", cast(object, json.loads(text)))


def error_text(payload: agent.JsonObject) -> str:
    """Read the error string of a failed HTTP answer."""
    return cast(str, payload["error"])


def json_array(value: object) -> list[agent.JsonObject]:
    """Read a JSON array of objects, failing on anything else."""
    if not isinstance(value, list):
        raise KeyError("expected a JSON array")
    return [
        cast("agent.JsonObject", item) for item in cast("list[object]", value)
    ]


class FakeOllamaHandler(http.server.BaseHTTPRequestHandler):
    replies: ClassVar[list[str]] = ["REPLY"]
    payloads: ClassVar[list[FakePayload]] = []
    # When set, a request carrying an audio block is rejected with this reason.
    audio_error: ClassVar[str | None] = None

    def do_POST(self) -> None:
        content_length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(content_length)
        payload = cast("FakePayload", cast(object, json.loads(raw.decode("utf-8"))))
        FakeOllamaHandler.payloads.append(payload)
        if self.audio_error and self._has_audio(payload):
            self._send(500, json.dumps({"error": self.audio_error}).encode("utf-8"))
            return
        body = json.dumps(
            {"choices": [{"message": {"content": self.replies[0]}}]}
        ).encode("utf-8")
        if len(self.replies) > 1:
            _ = self.replies.pop(0)
        self._send(200, body)

    @staticmethod
    def _has_audio(payload: FakePayload) -> bool:
        return any(
            isinstance(message["content"], list)
            and any(part["type"] == "input_audio" for part in message["content"])
            for message in payload["messages"]
        )

    def _send(self, code: int, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        _ = self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: object) -> None:
        pass


class FakeDDGHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        _ = self.rfile.read(length)
        body = FAKE_DDG_HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        _ = self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: object) -> None:
        pass


class FakeMeteoHandler(http.server.BaseHTTPRequestHandler):
    page: typing.ClassVar[bytes] = FAKE_METEO_HTML.encode("utf-8")

    def do_GET(self) -> None:
        body = self.page
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        _ = self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: object) -> None:
        pass


class BrokenModule(types.ModuleType):
    """Module that raises ImportError on any attribute access, as if missing."""

    @override
    def __getattr__(self, name: str) -> object:
        raise ImportError(f"No module named {self.__name__!r}")


class FakePiperChunk:
    sample_rate: int
    audio_float_array: agent.AudioSamples

    def __init__(self, sample_rate: int = 22050) -> None:
        import numpy as np

        self.sample_rate = sample_rate
        self.audio_float_array = np.zeros(1600, dtype="float32")


@contextlib.contextmanager
def fake_voice_modules(
    broken: tuple[str, ...] = (),
    mic_error: bool = False,
    tts_error: bool = False,
    levels: list[float] | None = None,
    interrupt_wait: bool = False,
) -> Generator[VoiceCalls, None, None]:
    """Install fake sounddevice/piper modules for the duration.

    Args:
        broken: module names to fake as not installed.
        mic_error: make opening the microphone fail.
        tts_error: make the fake Piper voice fail to load.
        levels: RMS level of each block the fake microphone delivers; by
                default a quiet room and a word in it.
        interrupt_wait: make waiting for playback raise KeyboardInterrupt,
                as Ctrl+C does while a reply is being read out loud.

    Yields:
        A dict recording the voice files requested/downloaded, the text
        handed to the synthesizer and the chunks played.
    """
    import numpy as np

    calls: VoiceCalls = {
        "downloaded": [],
        "loaded": [],
        "spoken": [],
        "played": [],
    }

    class PortAudioError(Exception):
        pass

    class RawInputStream:
        kwargs: dict[str, object]

        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def __enter__(self) -> RawInputStream:
            if mic_error:
                raise PortAudioError("no default input device")
            blocksize = cast(int, self.kwargs["blocksize"])
            callback = cast(
                "typing.Callable[[agent.AudioSamples, int, object, object], object]",
                self.kwargs["callback"],
            )
            spoken = (
                [0.05] * agent.VOICE_NOISE_BLOCKS + [0.2, 0.2]
                if levels is None
                else levels
            )
            for level in spoken:
                _ = callback(
                    np.full((blocksize, 1), level, dtype="float32"),
                    blocksize,
                    None,
                    None,
                )
            return self

        def __exit__(self, *exc: object) -> bool:
            return False

    def play(data: agent.AudioSamples, samplerate: int) -> None:
        calls["played"].append((len(data), samplerate))

    def wait() -> None:
        if interrupt_wait:
            raise KeyboardInterrupt

    def stop() -> None:
        pass

    class PiperVoice:
        name: str

        def __init__(self, name: str) -> None:
            self.name = name

        @staticmethod
        def load(
            model_path: object, config_path: object = None, **_kwargs: object
        ) -> PiperVoice:
            if tts_error:
                raise RuntimeError("broken onnx model")
            calls["loaded"].append((str(model_path), str(config_path)))
            return PiperVoice(Path(str(model_path)).stem)

        def synthesize(self, text: str) -> list[FakePiperChunk]:
            calls["spoken"].append((self.name, text))
            return [FakePiperChunk()]

    def download_voice(voice: str, download_dir: str | Path) -> None:
        calls["downloaded"].append((voice, str(download_dir)))
        _ = (Path(download_dir) / f"{voice}.onnx").write_bytes(b"")
        _ = (Path(download_dir) / f"{voice}.onnx.json").write_text("{}")

    sounddevice = types.ModuleType("sounddevice")
    setattr(sounddevice, "RawInputStream", RawInputStream)
    setattr(sounddevice, "PortAudioError", PortAudioError)
    setattr(sounddevice, "play", play)
    setattr(sounddevice, "wait", wait)
    setattr(sounddevice, "stop", stop)
    download_voices = types.ModuleType("piper.download_voices")
    setattr(download_voices, "download_voice", download_voice)
    piper = types.ModuleType("piper")
    setattr(piper, "PiperVoice", PiperVoice)
    setattr(piper, "download_voices", download_voices)

    fakes = {
        "sounddevice": sounddevice,
        "piper": piper,
        "piper.download_voices": download_voices,
    }
    saved = {name: sys.modules.get(name) for name in fakes}
    for name, fake in fakes.items():
        sys.modules[name] = BrokenModule(name) if name in broken else fake

    agent.load_piper.cache_clear()
    try:
        yield calls
    finally:
        agent.load_piper.cache_clear()
        for name, module in saved.items():
            if module is None:
                del sys.modules[name]
            else:
                sys.modules[name] = module


class AgentServerTest(unittest.TestCase):
    """The web server mode: a prompt sent over HTTP comes back as a reply."""

    ollama: ClassVar[http.server.HTTPServer]
    ddg: ClassVar[http.server.HTTPServer]
    web: ClassVar[http.server.ThreadingHTTPServer]
    base: ClassVar[str]
    tmpdir: tempfile.TemporaryDirectory[str]  # pyright: ignore[reportUninitializedInstanceVariable]

    @classmethod
    @override
    def setUpClass(cls) -> None:
        class QuietAgentHandler(agent.AgentHandler):
            """The agent's handler without the request log in the test output."""

            @override
            def log_message(self, format: str, *args: object) -> None:
                pass

        cls.ollama = http.server.HTTPServer(("127.0.0.1", 0), FakeOllamaHandler)
        threading.Thread(target=cls.ollama.serve_forever, daemon=True).start()
        cls.ddg = http.server.HTTPServer(("127.0.0.1", 0), FakeDDGHandler)
        threading.Thread(target=cls.ddg.serve_forever, daemon=True).start()
        cls.web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), QuietAgentHandler)
        cls.web.daemon_threads = True
        threading.Thread(target=cls.web.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.web.server_address[1]}"

    @classmethod
    @override
    def tearDownClass(cls) -> None:
        cls.web.shutdown()
        cls.web.server_close()
        cls.ollama.shutdown()
        cls.ollama.server_close()
        cls.ddg.shutdown()
        cls.ddg.server_close()

    @override
    def setUp(self) -> None:
        # The saved prompt of every turn goes to a throwaway file, so the
        # real one in the user's home directory is never touched.
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        saved = agent.LAST_PROMPT_FILE
        agent.LAST_PROMPT_FILE = str(Path(self.tmpdir.name) / "last_prompt.json")
        self.addCleanup(setattr, agent, "LAST_PROMPT_FILE", saved)
        saved_urls = (agent.OLLAMA_URL, agent.MODEL, agent.DDG_URL)
        self.addCleanup(setattr, agent, "OLLAMA_URL", saved_urls[0])
        self.addCleanup(setattr, agent, "MODEL", saved_urls[1])
        self.addCleanup(setattr, agent, "DDG_URL", saved_urls[2])
        agent.OLLAMA_URL = (
            f"http://127.0.0.1:{self.ollama.server_address[1]}/v1/chat/completions"
        )
        agent.MODEL = "test-model"
        agent.DDG_URL = f"http://127.0.0.1:{self.ddg.server_address[1]}/html/"
        agent.READ_ROOTS = [self.tmpdir.name]
        self.addCleanup(setattr, agent, "READ_ROOTS", None)
        FakeOllamaHandler.replies = ["REPLY"]
        FakeOllamaHandler.payloads = []
        # Each test starts with no conversations of its own.
        agent.CONVERSATIONS.clear()
        self.addCleanup(agent.CONVERSATIONS.clear)

    def _open(
        self, request: urllib.request.Request
    ) -> tuple[int, bytes, dict[str, str]]:
        """Send a request and return its status, body and headers."""
        try:
            with cast(
                "HttpResponse", urllib.request.urlopen(request, timeout=20)
            ) as response:
                return response.status, response.read(), dict(response.headers)
        except urllib.error.HTTPError as e:
            status, payload, headers = e.code, e.read(), dict(e.headers)
            _ = e.close()
            return status, payload, headers

    def _post(
        self,
        body: str | bytes | agent.JsonObject,
        path: str = "/chat",
        content_type: str = "application/json",
        headers: dict[str, str] | None = None,
    ) -> tuple[int, agent.JsonObject]:
        """POST a body and return the status and the decoded JSON answer.

        A dict is sent as JSON, a str or bytes as it is.
        """
        if isinstance(body, bytes):
            data = body
        elif isinstance(body, str):
            data = body.encode("utf-8")
        else:
            data = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.base + path,
            data=data,
            headers={"Content-Type": content_type, **(headers or {})},
            method="POST",
        )
        status, payload, _ = self._open(request)
        return status, decode_json(payload)

    def _get(
        self, path: str, json_body: bool = True
    ) -> tuple[int, agent.JsonObject | str]:
        """GET a path and return the status and the body, decoded as asked."""
        status, payload, _ = self._open(urllib.request.Request(self.base + path))
        text = payload.decode("utf-8")
        return status, (decode_json(text) if json_body else text)

    @staticmethod
    def _sent_prompts() -> list[str]:
        """The user messages of the last request the fake model received."""
        return [
            message["content"]
            for message in FakeOllamaHandler.payloads[-1]["messages"]
            if message["role"] == "user" and isinstance(message["content"], str)
        ]

    def test_prompt_comes_back_as_reply(self) -> None:
        status, payload = self._post({"prompt": "hello"})
        self.assertEqual(status, 200)
        self.assertEqual(payload["reply"], "REPLY")
        self.assertTrue(payload["session"])
        self.assertEqual(self._sent_prompts(), ["hello"])

    def test_plain_text_body_is_the_prompt(self) -> None:
        status, payload = self._post("hello there", content_type="text/plain")
        self.assertEqual(status, 200)
        self.assertEqual(payload["reply"], "REPLY")
        self.assertEqual(self._sent_prompts(), ["hello there"])

    def test_session_keeps_the_conversation(self) -> None:
        _, first = self._post({"prompt": "first"})
        status, second = self._post(
            {"prompt": "second", "session": first["session"]}
        )
        self.assertEqual(status, 200)
        self.assertEqual(second["session"], first["session"])
        self.assertEqual(self._sent_prompts(), ["first", "second"])

    def test_session_header_works_with_a_text_body(self) -> None:
        _, first = self._post({"prompt": "first"})
        status, second = self._post(
            "second",
            content_type="text/plain",
            headers={"X-Session-Id": cast(str, first["session"])},
        )
        self.assertEqual(status, 200)
        self.assertEqual(second["session"], first["session"])
        self.assertEqual(self._sent_prompts(), ["first", "second"])

    def test_forgotten_session_starts_a_new_conversation(self) -> None:
        _, first = self._post({"prompt": "first"})
        _, second = self._post({"prompt": "second", "session": "gone"})
        self.assertNotEqual(second["session"], first["session"])
        self.assertEqual(self._sent_prompts(), ["second"])

    def test_two_requests_of_one_session_share_its_history(self) -> None:
        _, first = self._post({"prompt": "one"})
        session = first["session"]
        answers: list[tuple[int, agent.JsonObject]] = []

        def ask(prompt: str) -> None:
            answers.append(self._post({"prompt": prompt, "session": session}))

        threads = [
            threading.Thread(target=ask, args=(prompt,))
            for prompt in ("first thread", "second thread")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)

        self.assertEqual([status for status, _ in answers], [200, 200])
        self.assertEqual(len(FakeOllamaHandler.payloads), 3)
        prompts = {
            message["content"]
            for message in FakeOllamaHandler.payloads[-1]["messages"]
            if message["role"] == "user" and isinstance(message["content"], str)
        }
        self.assertEqual(prompts, {"one", "first thread", "second thread"})

    def test_empty_prompt_is_refused(self) -> None:
        status, payload = self._post({"prompt": "   "})
        self.assertEqual(status, 400)
        self.assertIn("empty", error_text(payload))
        self.assertEqual(FakeOllamaHandler.payloads, [])

    def test_body_without_a_prompt_is_refused(self) -> None:
        status, payload = self._post({})
        self.assertEqual(status, 400)
        self.assertIn("prompt", error_text(payload))
        self.assertEqual(FakeOllamaHandler.payloads, [])

    def test_invalid_json_is_refused(self) -> None:
        status, payload = self._post("{not json")
        self.assertEqual(status, 400)
        self.assertIn("invalid JSON", error_text(payload))

    def test_json_session_must_be_a_string(self) -> None:
        status, payload = self._post({"prompt": "hello", "session": 7})
        self.assertEqual(status, 400)
        self.assertIn("session", error_text(payload))

    def test_body_without_content_is_refused(self) -> None:
        status, payload = self._post(b"", content_type="text/plain")
        self.assertEqual(status, 400)
        self.assertIn("no body", error_text(payload))

    def test_unknown_path_is_404(self) -> None:
        status, _ = self._post({"prompt": "hello"}, path="/nowhere")
        self.assertEqual(status, 404)
        status, _ = self._get("/nowhere")
        self.assertEqual(status, 404)

    def test_health_says_the_model_it_answers_with(self) -> None:
        status, payload = self._get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(payload, {"status": "ok", "model": "test-model"})

    def test_root_explains_the_api(self) -> None:
        status, text = self._get("/", json_body=False)
        self.assertEqual(status, 200)
        self.assertIn("POST /chat", text)

    @staticmethod
    def _wav(rate: int = agent.VOICE_SAMPLE_RATE) -> bytes:
        """A short mono 16-bit WAV with a bit of sound in it."""
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(b"\x00" * 320 + b"\x10\x00" * 320)
        return buffer.getvalue()

    def test_transcribe_returns_the_built_multiplier_of_the_recording(self) -> None:
        status, payload = self._post(
            self._wav(), path="/transcribe", content_type="audio/wav"
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload, {"text": "REPLY"})
        # The recording is sent to the model as an input_audio part.
        sent = cast(
            "list[agent.ContentPart]",
            FakeOllamaHandler.payloads[-1]["messages"][-1]["content"],
        )
        self.assertEqual(sent[1]["type"], "input_audio")

    def test_transcribe_refuses_a_body_that_is_not_a_wav(self) -> None:
        status, payload = self._post(
            b"not a wav", path="/transcribe", content_type="audio/wav"
        )
        self.assertEqual(status, 400)
        self.assertIn("RIFF", error_text(payload))

    def test_transcribe_refuses_the_wrong_sample_rate(self) -> None:
        status, payload = self._post(
            self._wav(rate=44_100), path="/transcribe", content_type="audio/wav"
        )
        self.assertEqual(status, 400)
        self.assertIn("16000", error_text(payload))

    def test_tool_reply_is_run_and_not_shown(self) -> None:
        FakeOllamaHandler.replies = [
            "[SEARCH: python list comprehension]",
            "REPLY",
        ]
        status, payload = self._post({"prompt": "how do I zip two lists"})
        self.assertEqual(status, 200)
        self.assertEqual(payload["reply"], "REPLY")
        self.assertEqual(len(FakeOllamaHandler.payloads), 2)

    def test_unreachable_model_is_reported_and_prompt_taken_back(self) -> None:
        _, first = self._post({"prompt": "first"})
        session = first["session"]
        agent.OLLAMA_URL = "http://127.0.0.1:1/v1/chat/completions"
        status, payload = self._post({"prompt": "lost", "session": session})
        self.assertEqual(status, 502)
        self.assertIn("cannot reach Ollama", error_text(payload))

        # The prompt that was not answered is not left behind in the history.
        agent.OLLAMA_URL = (
            f"http://127.0.0.1:{self.ollama.server_address[1]}/v1/chat/completions"
        )
        status, payload = self._post({"prompt": "again", "session": session})
        self.assertEqual(status, 200)
        self.assertEqual(payload["reply"], "REPLY")
        self.assertEqual(self._sent_prompts(), ["first", "again"])

    def test_oldest_conversation_is_dropped_at_the_limit(self) -> None:
        limit = agent.SESSION_LIMIT
        agent.SESSION_LIMIT = 1
        self.addCleanup(setattr, agent, "SESSION_LIMIT", limit)
        _, first = self._post({"prompt": "first"})
        _, second = self._post({"prompt": "second"})
        self.assertNotEqual(second["session"], first["session"])

        # The dropped conversation is forgotten, so its id is a new one now.
        _, restarted = self._post({"prompt": "third", "session": first["session"]})
        self.assertNotEqual(restarted["session"], first["session"])
        self.assertEqual(self._sent_prompts(), ["third"])


class AgentTTYTest(unittest.TestCase):
    server: ClassVar[http.server.HTTPServer]
    ddg_server: ClassVar[http.server.HTTPServer]
    meteo_server: ClassVar[http.server.HTTPServer]
    thread: ClassVar[threading.Thread]
    ddg_thread: ClassVar[threading.Thread]
    meteo_thread: ClassVar[threading.Thread]
    port: ClassVar[int]
    ddg_port: ClassVar[int]
    meteo_port: ClassVar[int]
    tmpdir: tempfile.TemporaryDirectory[str]  # pyright: ignore[reportUninitializedInstanceVariable]

    @classmethod
    @override
    def setUpClass(cls) -> None:
        cls.server = http.server.HTTPServer(("127.0.0.1", 0), FakeOllamaHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_address[1]

        cls.ddg_server = http.server.HTTPServer(("127.0.0.1", 0), FakeDDGHandler)
        cls.ddg_thread = threading.Thread(
            target=cls.ddg_server.serve_forever, daemon=True
        )
        cls.ddg_thread.start()
        cls.ddg_port = cls.ddg_server.server_address[1]

        cls.meteo_server = http.server.HTTPServer(("127.0.0.1", 0), FakeMeteoHandler)
        cls.meteo_thread = threading.Thread(
            target=cls.meteo_server.serve_forever, daemon=True
        )
        cls.meteo_thread.start()
        cls.meteo_port = cls.meteo_server.server_address[1]

    @classmethod
    @override
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.ddg_server.shutdown()
        cls.ddg_server.server_close()
        cls.meteo_server.shutdown()
        cls.meteo_server.server_close()

    @override
    def setUp(self) -> None:
        # Point the persisted history and the voice cache at a throwaway
        # directory, so tests never read or write the real ones in the user's
        # home directory.
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        agent.HISTORY_FILE = str(Path(self.tmpdir.name) / "state" / "history")
        agent.LAST_PROMPT_FILE = str(
            Path(self.tmpdir.name) / "state" / "last_prompt.json"
        )
        self.addCleanup(setattr, agent, "LAST_PROMPT_FILE", agent.LAST_PROMPT_FILE)
        agent.TTS_DIR = str(Path(self.tmpdir.name) / "state" / "voices")
        # Spoken replies are off unless a test turns them on, so a run that
        # does not fake the voice modules never touches real audio.
        agent.SPEAK_DEFAULT = False
        self.addCleanup(setattr, agent, "SPEAK_DEFAULT", True)
        # Read the files the test creates, not the ones in the real project.
        agent.READ_ROOTS = [self.tmpdir.name]
        self.addCleanup(setattr, agent, "READ_ROOTS", None)
        # Read the fake forecast page, not the live one of ru-meteo.ru.
        weather_url = agent.WEATHER_URL
        agent.WEATHER_URL = f"http://127.0.0.1:{self.meteo_port}/khimozi"
        self.addCleanup(setattr, agent, "WEATHER_URL", weather_url)
        agent.load_piper.cache_clear()
        self.addCleanup(agent.load_piper.cache_clear)
        if readline is not None:
            readline.clear_history()
            self.addCleanup(readline.clear_history)

    def _run_agent(
        self,
        lines: list[str],
        responses: list[str] | None = None,
        markers: Sequence[bytes | None] | None = None,
    ) -> str:
        """Run the agent on a pty, feeding it `lines` one by one.

        Args:
            lines: text written to the pty before each expected marker.
            responses: canned Ollama replies, one per request.
            markers: output to wait for before writing each line, defaults
                     to the "You: " prompt for every line. None writes the
                     line right away, for input typed ahead of the prompt.
        """
        master, slave = pty.openpty()
        saved_stdin: int = os.dup(0)
        saved_stdout: int = os.dup(1)
        saved_stderr: int = os.dup(2)
        _ = os.dup2(slave, 0)
        _ = os.dup2(slave, 1)
        _ = os.dup2(slave, 2)
        os.close(slave)

        old_url: str = agent.OLLAMA_URL
        old_model: str = agent.MODEL
        old_ddg: str = agent.DDG_URL
        agent.OLLAMA_URL = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        agent.DDG_URL = f"http://127.0.0.1:{self.ddg_port}/html/"
        agent.MODEL = "test-model"
        if responses is not None:
            FakeOllamaHandler.replies = list(responses)
        FakeOllamaHandler.payloads = []
        reconfigure = cast(
            "typing.Callable[..., object]",
            cast(object, getattr(sys.stdout, "reconfigure")),
        )
        _ = reconfigure(line_buffering=True)

        output: bytes = b""
        searched: int = 0  # only look at output produced after the last match

        def wait_for(needle: bytes, timeout: float = 15) -> None:
            nonlocal output, searched
            deadline = time.time() + timeout
            while needle not in output[searched:]:
                if time.time() > deadline:
                    raise AssertionError(
                        f"timed out waiting for {needle!r}; got {output!r}"
                    )
                r, _, _ = select.select([master], [], [], 0.2)
                if master in r:
                    try:
                        chunk = os.read(master, 1024)
                    except OSError:
                        raise AssertionError(
                            f"pty closed while waiting for {needle!r}; got {output!r}"
                        )
                    output += chunk
            searched = output.index(needle, searched) + len(needle)

        try:
            t = threading.Thread(target=agent.main, daemon=True)
            t.start()
            for i, line in enumerate(lines):
                marker = markers[i] if markers is not None else b"You: "
                if marker is not None:
                    wait_for(marker)
                time.sleep(0.1)
                _ = os.write(master, (line + "\n").encode("utf-8"))
            wait_for(b"Bye!")
            t.join(timeout=5)
        finally:
            os.close(master)
            _ = os.dup2(saved_stdin, 0)
            _ = os.dup2(saved_stdout, 1)
            _ = os.dup2(saved_stderr, 2)
            os.close(saved_stdin)
            os.close(saved_stdout)
            os.close(saved_stderr)
            agent.OLLAMA_URL, agent.MODEL, agent.DDG_URL = old_url, old_model, old_ddg
            FakeOllamaHandler.replies = ["REPLY"]
        return output.decode("utf-8", "replace")

    def test_normal_conversation_then_empty_exit(self) -> None:
        output = self._run_agent(["hello\n", "\n"])
        self.assertIn("You: ", output)
        self.assertIn("Thinking...", output)
        self.assertIn("Assistant: REPLY", output)
        self.assertIn("Bye!", output)

    def test_exit_on_empty_prompt(self) -> None:
        output = self._run_agent(["\n"])
        self.assertIn("You: ", output)
        self.assertIn("Bye!", output)
        self.assertNotIn("Thinking...", output)
        self.assertNotIn("Assistant:", output)

    def test_search_triggered(self) -> None:
        output = self._run_agent(
            ["what is the weather?\n", "\n"],
            responses=["[SEARCH: current weather]", "It is sunny today."],
        )
        self.assertIn("Thinking...", output)
        self.assertIn("[search_web] current weather", output)
        self.assertIn("Assistant: It is sunny today.", output)

    def test_search_results_parsed(self) -> None:
        output = self._run_agent(
            ["search for python\n", "\n"],
            responses=["[SEARCH: python tutorial]", "Here are the results."],
        )
        self.assertIn("[search_web] python tutorial", output)
        self.assertIn("Assistant: Here are the results.", output)

    def test_search_in_middle_of_reply(self) -> None:
        output = self._run_agent(
            ["tell me about x\n", "\n"],
            responses=[
                "Let me look that up.\n[SEARCH: topic x]",
                "Here is what I found.",
            ],
        )
        self.assertIn("[search_web] topic x", output)
        self.assertIn("Assistant: Here is what I found.", output)

    def test_read_triggered(self) -> None:
        _ = (Path(self.tmpdir.name) / "notes.txt").write_text("hello\nworld\n", "utf-8")
        output = self._run_agent(
            ["what is in notes.txt?\n", "\n"],
            responses=["[READ: notes.txt]", "It says hello and world."],
        )
        self.assertIn("[read_file] notes.txt", output)
        self.assertIn("Assistant: It says hello and world.", output)
        # The file itself reached the model, as numbered lines.
        self.assertEqual(
            self._last_user_prompts(),
            [
                "what is in notes.txt?",
                "Contents of notes.txt (2 lines):\n1: hello\n2: world\n\n"
                + agent.ANSWER_FROM_RESULT,
            ],
        )

    def test_tag_quoted_in_an_answer_is_not_a_tool_call(self) -> None:
        # A model describing the syntax is not asking for a tool.
        output = self._run_agent(
            ["how do you read files?\n", "\n"],
            responses=["You write [READ: path] on its own line."],
        )
        self.assertIn("Assistant: You write [READ: path] on its own line.", output)
        self.assertEqual(len(FakeOllamaHandler.payloads), 1)

    def test_read_of_missing_file_is_reported_to_the_model(self) -> None:
        output = self._run_agent(
            ["read notes.txt\n", "\n"],
            responses=["[READ: notes.txt]", "There is no such file."],
        )
        self.assertIn("[read_file] notes.txt", output)
        self.assertIn("Cannot read notes.txt", self._last_user_prompts()[-1])
        self.assertIn("Assistant: There is no such file.", output)

    def test_read_of_binary_file_gives_the_path_only(self) -> None:
        picture = Path(self.tmpdir.name) / "blood.jpg"
        _ = picture.write_bytes(b"\xff\xd8\xff\xe0JPEGBYTES\x00data")
        output = self._run_agent(
            ["what is in blood.jpg?\n", "\n"],
            responses=["[READ: blood.jpg]", "It is a photo, I cannot show it."],
        )
        self.assertIn("[read_file] blood.jpg", output)
        sent = self._last_user_prompts()[-1]
        self.assertIn("blood.jpg", sent)
        self.assertIn("binary file", sent)
        # No byte of the file itself reached the model.
        self.assertNotIn("JPEGBYTES", sent)
        self.assertIn("Assistant: It is a photo, I cannot show it.", output)

    def test_prompt_naming_a_binary_file_carries_its_path_to_the_model(self) -> None:
        picture = Path(self.tmpdir.name) / "blood.jpg"
        _ = picture.write_bytes(b"\xff\xd8\xff\xe0JPEGBYTES\x00data")
        _ = (Path(self.tmpdir.name) / "notes.txt").write_text("hello\n", "utf-8")
        output = self._run_agent(
            ["compare blood.jpg and notes.txt\n", "\n"], responses=["REPLY"]
        )
        sent = self._last_user_prompts()[0]
        self.assertIn("binary", sent)
        self.assertIn("blood.jpg", sent)
        # A text file is not named in the note: the model can read it anyway.
        self.assertNotIn("notes.txt", sent.split("\n", 1)[1])
        # No byte of the binary file itself reaches the model.
        self.assertNotIn("JPEGBYTES", sent)
        self.assertIn("You: compare blood.jpg and notes.txt", output)

    def test_prompt_without_a_binary_file_is_sent_unchanged(self) -> None:
        _ = (Path(self.tmpdir.name) / "notes.txt").write_text("hello\n", "utf-8")
        _ = self._run_agent(["what is in notes.txt?\n", "\n"], responses=["REPLY"])
        self.assertEqual(self._last_user_prompts()[0], "what is in notes.txt?")

    def test_read_stays_inside_the_allowed_directories(self) -> None:
        secret = Path(self.tmpdir.name).parent / "secret.txt"
        _ = secret.write_text("top secret\n", encoding="utf-8")
        self.addCleanup(secret.unlink)
        output = self._run_agent(
            ["read the secret\n", "\n"],
            responses=[f"[READ: {secret}]", "I cannot read that file."],
        )
        self.assertIn("outside", self._last_user_prompts()[-1])
        self.assertNotIn("top secret", output)

    def test_file_command_sends_file_contents_as_the_prompt(self) -> None:
        text = "Дать заключение по следующим данным\n\nГемоглобин 16.5\n"
        _ = (Path(self.tmpdir.name) / "kak.txt").write_text(text, encoding="utf-8")
        output = self._run_agent(
            [f"{agent.FILE_COMMAND} kak.txt", ""], responses=["REPLY"]
        )
        # The file reaches the model as the prompt itself, without line numbers.
        self.assertEqual(self._last_user_prompts(), [text])
        self.assertIn("Assistant: REPLY", output)

    def test_file_command_reads_a_quoted_path_with_spaces(self) -> None:
        text = "blood test\n"
        name = "my results.txt"
        _ = (Path(self.tmpdir.name) / name).write_text(text, encoding="utf-8")
        _ = self._run_agent(
            [f'{agent.FILE_COMMAND} "{name}"', ""], responses=["REPLY"]
        )
        self.assertEqual(self._last_user_prompts(), [text])

    def test_file_command_without_a_path_shows_usage(self) -> None:
        output = self._run_agent([agent.FILE_COMMAND, ""])
        self.assertIn("Usage:", output)
        self.assertEqual(FakeOllamaHandler.payloads, [])

    def test_file_command_reports_a_binary_file(self) -> None:
        _ = (Path(self.tmpdir.name) / "blood.jpg").write_bytes(
            b"\xff\xd8\xff\xe0JPEGBYTES\x00data"
        )
        output = self._run_agent([f"{agent.FILE_COMMAND} blood.jpg", ""])
        self.assertIn("binary file", output)
        self.assertNotIn("JPEGBYTES", output)
        self.assertEqual(FakeOllamaHandler.payloads, [])

    def test_file_command_stays_inside_the_allowed_directories(self) -> None:
        secret = Path(self.tmpdir.name).parent / "prompt-secret.txt"
        _ = secret.write_text("top secret\n", encoding="utf-8")
        self.addCleanup(secret.unlink)
        output = self._run_agent([f"{agent.FILE_COMMAND} {secret}", ""])
        self.assertIn("outside", output)
        self.assertNotIn("top secret", output)
        self.assertEqual(FakeOllamaHandler.payloads, [])

    def test_file_command_can_be_embedded_in_the_prompt(self) -> None:
        text = "Гемоглобин 16.5"
        _ = (Path(self.tmpdir.name) / "kak.txt").write_text(text, encoding="utf-8")
        _ = self._run_agent(
            [f"Translate each line: {agent.FILE_COMMAND} kak.txt", ""],
            responses=["REPLY"],
        )
        # The file is inserted where /f is typed, not sent as the prompt.
        self.assertEqual(
            self._last_user_prompts(), [f"Translate each line: {text}"]
        )

    def test_several_file_commands_are_all_inserted(self) -> None:
        _ = (Path(self.tmpdir.name) / "a.txt").write_text("alpha", encoding="utf-8")
        _ = (Path(self.tmpdir.name) / "b.txt").write_text("beta", encoding="utf-8")
        _ = self._run_agent(
            [
                f"Compare {agent.FILE_COMMAND} a.txt with "
                + f"{agent.FILE_COMMAND} b.txt",
                "",
            ],
            responses=["REPLY"],
        )
        self.assertEqual(self._last_user_prompts(), ["Compare alpha with beta"])

    def test_file_command_reads_a_quoted_path_inside_a_prompt(self) -> None:
        name = "my results.txt"
        _ = (Path(self.tmpdir.name) / name).write_text("blood test", encoding="utf-8")
        _ = self._run_agent(
            [f'Summarize {agent.FILE_COMMAND} "{name}" briefly', ""],
            responses=["REPLY"],
        )
        self.assertEqual(self._last_user_prompts(), ["Summarize blood test briefly"])

    def test_embedded_file_command_aborts_when_the_file_cannot_be_read(self) -> None:
        _ = (Path(self.tmpdir.name) / "blood.jpg").write_bytes(
            b"\xff\xd8\xff\xe0JPEGBYTES\x00data"
        )
        output = self._run_agent(
            [f"Describe {agent.FILE_COMMAND} blood.jpg for me", ""]
        )
        self.assertIn("binary file", output)
        self.assertNotIn("JPEGBYTES", output)
        self.assertEqual(FakeOllamaHandler.payloads, [])

    def test_output_command_writes_every_reply_to_the_file(self) -> None:
        name = "replies.txt"
        path = Path(self.tmpdir.name) / name
        output = self._run_agent(
            [f"{agent.OUTPUT_COMMAND} {name}", "one", "two", ""],
            responses=["FIRST", "SECOND"],
        )
        self.assertIn(f"Writing replies to {path}", output)
        self.assertEqual(path.read_text(encoding="utf-8"), "FIRST\n\nSECOND\n")
        # The command itself is handled here, never sent to the model.
        self.assertEqual(self._last_user_prompts(), ["one", "two"])

    def test_output_command_appends_to_an_existing_file(self) -> None:
        path = Path(self.tmpdir.name) / "replies.txt"
        _ = path.write_text("OLD\n", encoding="utf-8")
        _ = self._run_agent(
            [f"{agent.OUTPUT_COMMAND} replies.txt", "hello", ""],
            responses=["FIRST"],
        )
        self.assertEqual(path.read_text(encoding="utf-8"), "OLD\n\nFIRST\n")

    def test_output_command_reads_a_quoted_path_with_spaces(self) -> None:
        name = "my replies.txt"
        path = Path(self.tmpdir.name) / name
        _ = self._run_agent(
            [f'{agent.OUTPUT_COMMAND} "{name}"', "hello", ""],
            responses=["FIRST"],
        )
        self.assertEqual(path.read_text(encoding="utf-8"), "FIRST\n")

    def test_output_command_without_a_path_stops_writing(self) -> None:
        path = Path(self.tmpdir.name) / "replies.txt"
        output = self._run_agent(
            [
                f"{agent.OUTPUT_COMMAND} replies.txt",
                "one",
                agent.OUTPUT_COMMAND,
                "two",
                "",
            ],
            responses=["FIRST", "SECOND"],
        )
        self.assertIn("Usage:", output)
        self.assertIn("Writing replies to a file off.", output)
        self.assertEqual(path.read_text(encoding="utf-8"), "FIRST\n")
        self.assertEqual(self._last_user_prompts(), ["one", "two"])

    def test_output_command_refuses_a_path_outside_the_read_roots(self) -> None:
        secret = Path(self.tmpdir.name).parent / "replies-outside.txt"
        self.addCleanup(secret.unlink, missing_ok=True)
        output = self._run_agent(
            [f"{agent.OUTPUT_COMMAND} {secret}", "hello", ""],
            responses=["REPLY"],
        )
        self.assertIn("outside", output)
        self.assertFalse(secret.exists())
        self.assertEqual(self._last_user_prompts(), ["hello"])

    def test_output_command_refuses_a_directory(self) -> None:
        output = self._run_agent(
            [f"{agent.OUTPUT_COMMAND} {self.tmpdir.name}", "hello", ""],
            responses=["REPLY"],
        )
        self.assertIn("it is a directory", output)
        self.assertEqual(self._last_user_prompts(), ["hello"])

    def test_search_and_read_can_follow_each_other(self) -> None:
        _ = (Path(self.tmpdir.name) / "a.txt").write_text("alpha\n", encoding="utf-8")
        output = self._run_agent(
            ["check a.txt\n", "\n"],
            responses=["[READ: a.txt]", "[SEARCH: a.txt meaning]", "Alpha."],
        )
        self.assertIn("[read_file] a.txt", output)
        self.assertIn("[search_web] a.txt meaning", output)
        self.assertIn("Assistant: Alpha.", output)

    def test_date_triggered(self) -> None:
        output = self._run_agent(
            ["what time is it now?\n", "\n"],
            responses=["[DATE]", "It is noon."],
        )
        self.assertIn("[current_datetime]", output)
        self.assertIn("Assistant: It is noon.", output)
        # The moment itself reached the model, as an answerable line.
        sent = self._last_user_prompts()[-1]
        self.assertIn("Current date and time:", sent)
        self.assertIn("ISO 8601:", sent)
        self.assertIn(agent.ANSWER_FROM_RESULT, sent)

    def test_date_of_another_timezone(self) -> None:
        output = self._run_agent(
            ["what time is it in Moscow?\n", "\n"],
            responses=["[DATE: Europe/Moscow]", "It is late there."],
        )
        self.assertIn("[current_datetime] Europe/Moscow", output)
        sent = self._last_user_prompts()[-1]
        self.assertIn("Timezone: Europe/Moscow", sent)
        self.assertIn("+03:00", sent)
        self.assertIn("Assistant: It is late there.", output)

    def test_current_datetime_is_readable_and_parseable(self) -> None:
        before = datetime.now(timezone.utc).replace(microsecond=0)
        text = agent.current_datetime()
        after = datetime.now(timezone.utc)
        lines = text.splitlines()
        moment = datetime.fromisoformat(lines[1].removeprefix("ISO 8601: "))
        self.assertLessEqual(before, moment)
        self.assertLessEqual(moment, after)
        self.assertIn(f"{agent.WEEKDAY_NAMES[moment.weekday()]},", lines[0])
        self.assertIn(f" {agent.MONTH_NAMES[moment.month - 1]} ", lines[0])
        self.assertIn("Timezone: local time", lines[2])

    def test_unknown_timezone_is_reported(self) -> None:
        text = agent.current_datetime("Nowhere/Land")
        self.assertIn("no such timezone", text)
        self.assertNotIn("Current date and time", text)

    def test_weather_triggered(self) -> None:
        output = self._run_agent(
            ["какая погода в Химози?\n", "\n"],
            responses=["[WEATHER]", "Облачно, +7°."],
        )
        self.assertIn("[weather_forecast]", output)
        self.assertIn("Assistant: Облачно, +7°.", output)
        # The forecast itself reached the model, days and all.
        sent = self._last_user_prompts()[-1]
        self.assertIn(f"Weather forecast for {agent.WEATHER_PLACE}", sent)
        self.assertIn("Now: +8°, облачно (feels like +7°)", sent)
        self.assertIn("Forecast:", sent)
        self.assertIn("вс, 1 Ноября", sent)
        self.assertIn(agent.ANSWER_FROM_RESULT, sent)

    def test_weather_parse_reads_conditions_and_days(self) -> None:
        forecast = agent.parse_weather(FAKE_METEO_HTML)
        self.assertIn("Now: +8°, облачно (feels like +7°)", forecast)
        self.assertIn("Wind: 2 м/с, южный, юго-восточный", forecast)
        self.assertIn("Pressure: 766 мм рт.ст.", forecast)
        self.assertIn("Humidity: 71 %", forecast)
        self.assertIn(
            "Day parts: Днём +7° Облачно; Вечером +6° Облачно; Ночью +5° Облачно",
            forecast,
        )
        self.assertIn("Report: Сводка зафиксирована", forecast)
        self.assertIn(
            "вс, 1 Ноября; day +7° Облачно; night +5°; Ю, 1 м/с, 764 мм, 97 %",
            forecast,
        )
        # A night with its own weather carries it too.
        self.assertIn("пн, 2 Ноября", forecast)
        self.assertIn("night +4° (Небольшой дождь)", forecast)

    def test_weather_of_another_place_is_left_to_the_search(self) -> None:
        forecast = agent.weather_forecast("Гатчина")
        self.assertIn(f"only for {agent.WEATHER_PLACE}", forecast)
        self.assertIn("[SEARCH: weather Гатчина]", forecast)

    def test_weather_page_that_is_not_understood_is_reported(self) -> None:
        self.assertEqual(agent.parse_weather("<html><body>nothing</body></html>"), "")
        page = FakeMeteoHandler.page
        FakeMeteoHandler.page = b"<html><body>nothing</body></html>"
        self.addCleanup(setattr, FakeMeteoHandler, "page", page)
        self.assertIn("not understood", agent.weather_forecast())

    def test_unreachable_weather_site_is_reported(self) -> None:
        weather_url = agent.WEATHER_URL
        agent.WEATHER_URL = "http://127.0.0.1:1/khimozi"
        self.addCleanup(setattr, agent, "WEATHER_URL", weather_url)
        self.assertIn("Cannot fetch the weather", agent.weather_forecast())

    def test_tool_is_not_run_forever(self) -> None:
        _ = (Path(self.tmpdir.name) / "a.txt").write_text("alpha\n", encoding="utf-8")
        output = self._run_agent(
            ["check a.txt\n", "\n"],
            responses=["[READ: a.txt]"] * (agent.MAX_TOOL_ROUNDS + 1),
        )
        # One reply to start with, plus one per round the agent is willing to run.
        self.assertEqual(len(FakeOllamaHandler.payloads), agent.MAX_TOOL_ROUNDS + 1)
        self.assertIn("[read_file] a.txt", output)
        self.assertIn("Bye!", output)

    def test_image_attached_to_the_request(self) -> None:
        picture = Path(self.tmpdir.name) / "blood.jpg"
        _ = picture.write_bytes(b"\xff\xd8\xff\xe0JPEGBYTES\x00data")
        output = self._run_agent(
            ["что на картинке blood.jpg\n", "\n"],
            responses=["[IMAGE: blood.jpg]", "Это анализ крови."],
        )
        self.assertIn("[read_image] blood.jpg", output)
        self.assertIn("Assistant: Это анализ крови.", output)
        # The second request carries the picture as a base64 data URL.
        urls = self._image_urls(FakeOllamaHandler.payloads[-1])
        self.assertEqual(len(urls), 1)
        self.assertTrue(urls[0].startswith("data:image/jpeg;base64,"))
        self.assertIn(base64.b64encode(picture.read_bytes()).decode(), urls[0])
        texts = self._part_texts(FakeOllamaHandler.payloads[-1])
        self.assertIn("blood.jpg", texts)
        self.assertIn(agent.ANSWER_FROM_RESULT, texts)

    def test_image_of_a_file_that_is_not_one_is_refused(self) -> None:
        _ = (Path(self.tmpdir.name) / "notes.txt").write_text("hello\n", "utf-8")
        _ = self._run_agent(
            ["look at notes.txt\n", "\n"],
            responses=["[IMAGE: notes.txt]", "It is a text file."],
        )
        self.assertIn("not an image format", self._last_user_prompts()[-1])
        self.assertEqual(self._image_urls(FakeOllamaHandler.payloads[-1]), [])

    def test_image_outside_the_allowed_directories_is_refused(self) -> None:
        secret = Path(self.tmpdir.name).parent / "secret.png"
        _ = secret.write_bytes(b"\x89PNG\r\n\x1a\n\x00data")
        self.addCleanup(secret.unlink)
        _ = self._run_agent(
            ["look at the secret\n", "\n"],
            responses=[f"[IMAGE: {secret}]", "I cannot see it."],
        )
        self.assertIn("outside", self._last_user_prompts()[-1])

    def test_image_bigger_than_the_cap_is_not_attached(self) -> None:
        _ = (Path(self.tmpdir.name) / "big.png").write_bytes(
            b"\x89PNG\r\n\x1a\n" + b"x" * 99
        )
        old = agent.IMAGE_MAX_BYTES
        agent.IMAGE_MAX_BYTES = 10
        self.addCleanup(setattr, agent, "IMAGE_MAX_BYTES", old)
        _ = self._run_agent(
            ["look at big.png\n", "\n"], responses=["[IMAGE: big.png]", "No."]
        )
        self.assertIn("at most 10 are attached", self._last_user_prompts()[-1])
        self.assertEqual(self._image_urls(FakeOllamaHandler.payloads[-1]), [])

    def test_older_image_is_dropped_from_the_history(self) -> None:
        for name in ("one.jpg", "two.jpg"):
            _ = (Path(self.tmpdir.name) / name).write_bytes(
                b"\xff\xd8\xff\xe0" + name.encode()
            )
        _ = self._run_agent(
            ["one", "two", "three", ""],
            responses=[
                "[IMAGE: one.jpg]",
                "One.",
                "[IMAGE: two.jpg]",
                "Two.",
                "Three.",
            ],
        )
        # The third turn carries the newest image, and a note where the older
        # one was: its bytes are not sent again.
        last = FakeOllamaHandler.payloads[-1]
        self.assertEqual(len(self._image_urls(last)), 1)
        parts = self._part_texts(last)
        self.assertIn("two.jpg", parts)
        self.assertEqual(parts.count(agent.IMAGE_DROPPED), 1)
        self.assertIn("one.jpg", parts)

    def test_saved_prompt_holds_no_image_data(self) -> None:
        _ = (Path(self.tmpdir.name) / "blood.jpg").write_bytes(
            b"\xff\xd8\xff\xe0" + b"x" * 40
        )
        _ = self._run_agent(
            ["look at blood.jpg\n", "\n"],
            responses=["[IMAGE: blood.jpg]", "It shows a blood test."],
        )
        saved = Path(agent.LAST_PROMPT_FILE).read_text(encoding="utf-8")
        self.assertIn(agent.MEDIA_LOGGED, saved)
        self.assertNotIn(
            base64.b64encode(b"\xff\xd8\xff\xe0" + b"x" * 40).decode(), saved
        )

    def _last_user_prompts(self) -> list[str]:
        return [
            m["content"]
            for m in FakeOllamaHandler.payloads[-1]["messages"]
            if m["role"] == "user" and isinstance(m["content"], str)
        ]

    def _image_urls(self, payload: FakePayload) -> list[str]:
        """URL of every `image_url` part the model was sent in this request."""
        return [
            part["image_url"]["url"]
            for message in payload["messages"]
            if isinstance(message["content"], list)
            for part in message["content"]
            if part["type"] == "image_url"
        ]

    def _part_texts(self, payload: FakePayload) -> str:
        """Every text part of a request, plus its plain text messages."""
        return "\n".join(
            part["text"]
            for message in payload["messages"]
            for part in (
                [
                    cast(
                        "agent.TextPart",
                        cast(object, {"type": "text", "text": message["content"]}),
                    )
                ]
                if isinstance(message["content"], str)
                else message["content"]
            )
            if part["type"] == "text"
        )

    def _audio_blocks(self) -> list[agent.InputAudio]:
        """Audio blocks of every `input_audio` part the model was sent."""
        return [
            part["input_audio"]
            for payload in FakeOllamaHandler.payloads
            for message in payload["messages"]
            if isinstance(message["content"], list)
            for part in message["content"]
            if part["type"] == "input_audio"
        ]

    @unittest.skipIf(readline is None, "readline is not available")
    def test_up_arrow_repeats_previous_command(self) -> None:
        output = self._run_agent(["hello", "\x1b[A", ""], responses=["ONE", "TWO"])
        self.assertIn("Assistant: ONE", output)
        self.assertIn("Assistant: TWO", output)
        self.assertIn("Bye!", output)
        self.assertEqual(len(FakeOllamaHandler.payloads), 2)
        self.assertEqual(self._last_user_prompts(), ["hello", "hello"])

    @unittest.skipIf(readline is None, "readline is not available")
    def test_down_arrow_returns_to_empty_input(self) -> None:
        # Walking up and back down leaves the input empty, so the agent exits
        # and never shows a third prompt: the last line is typed ahead.
        output = self._run_agent(
            ["hello", "\x1b[A\x1b[B", ""],
            responses=["ONE", "TWO"],
            markers=[b"You: ", b"Assistant: ONE", None],
        )
        self.assertIn("Assistant: ONE", output)
        self.assertIn("Bye!", output)
        self.assertEqual(len(FakeOllamaHandler.payloads), 1)
        self.assertNotIn("Assistant: TWO", output)

    @unittest.skipIf(readline is None, "readline is not available")
    def test_prompts_persisted_for_next_session(self) -> None:
        _ = self._run_agent(["hello", ""])
        history = Path(agent.HISTORY_FILE).read_text(encoding="utf-8")
        self.assertIn("hello", history)

    @unittest.skipIf(readline is None, "readline is not available")
    def test_up_arrow_recalls_prompt_from_previous_session(self) -> None:
        Path(agent.HISTORY_FILE).parent.mkdir(parents=True, exist_ok=True)
        _ = Path(agent.HISTORY_FILE).write_text("prompt from last time\n", encoding="utf-8")
        output = self._run_agent(["\x1b[A", ""], responses=["REPLY"])
        self.assertIn("Assistant: REPLY", output)
        self.assertIn("Bye!", output)
        self.assertEqual(self._last_user_prompts(), ["prompt from last time"])

    @unittest.skipIf(readline is None, "readline is not available")
    def test_history_file_capped_to_limit(self) -> None:
        assert readline is not None  # the skipIf decorator guarantees it
        Path(agent.HISTORY_FILE).parent.mkdir(parents=True, exist_ok=True)
        stored = "".join(f"old prompt {i}\n" for i in range(agent.HISTORY_LIMIT + 5))
        _ = Path(agent.HISTORY_FILE).write_text(stored, encoding="utf-8")
        agent.load_input_history()
        length = readline.get_current_history_length()
        history = [readline.get_history_item(i + 1) for i in range(length)]
        self.assertEqual(len(history), agent.HISTORY_LIMIT)
        self.assertEqual(history[-1], f"old prompt {agent.HISTORY_LIMIT + 4}")

    def test_last_prompt_sent_to_the_model_is_saved(self) -> None:
        _ = self._run_agent(["привет", ""], responses=["REPLY"])
        saved = decode_json(Path(agent.LAST_PROMPT_FILE).read_text(encoding="utf-8"))
        messages = json_array(saved["messages"])
        self.assertEqual(saved["model"], "test-model")
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[-1]["content"], "привет")
        # The file holds the request, written unescaped so it stays readable.
        self.assertIn("привет", Path(agent.LAST_PROMPT_FILE).read_text("utf-8"))

    def test_last_prompt_file_holds_the_turn_that_ran_a_tool(self) -> None:
        _ = (Path(self.tmpdir.name) / "a.txt").write_text("alpha\n", "utf-8")
        _ = self._run_agent(["check a.txt", ""], responses=["[READ: a.txt]", "Alpha."])
        saved = decode_json(Path(agent.LAST_PROMPT_FILE).read_text(encoding="utf-8"))
        contents = [m["content"] for m in json_array(saved["messages"])]
        self.assertIn(
            "Contents of a.txt (1 lines):\n1: alpha", cast(str, contents[-1])
        )

    def test_voice_prompt_is_sent_as_audio_and_transcribed_by_the_model(
        self,
    ) -> None:
        with fake_voice_modules():
            output = self._run_agent(
                [agent.VOICE_COMMAND, "", ""],
                responses=["tell me a joke", "REPLY"],
                markers=[b"You: ", b"Recording...", b"You: "],
            )
        self.assertIn("Recording... press Enter to stop", output)
        self.assertIn("transcribing with the model", output)
        self.assertIn("You (voice): tell me a joke", output)
        self.assertIn("Assistant: REPLY", output)
        self.assertIn("Bye!", output)
        # The recording reached the model as a WAV, the transcript as text.
        blocks = self._audio_blocks()
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["format"], "wav")
        self.assertEqual(len(base64.b64decode(blocks[0]["data"])) % 2, 0)
        self.assertEqual(self._last_user_prompts(), ["tell me a joke"])

    def test_voice_prompt_ends_on_a_pause_without_enter(self) -> None:
        import io as fake_io
        import wave as fake_wave

        # A word after the room has been measured, then a noisy room for the
        # length of a pause and no keypress: the pause ends the recording,
        # and the lines after it are typed ahead of the prompt.
        room = agent.VOICE_NOISE_BLOCKS
        levels = [0.05] * room + [0.2] + [0.05] * (
            agent.VOICE_SILENCE_MS // agent.VOICE_BLOCK_MS
        )
        with fake_voice_modules(levels=levels):
            output = self._run_agent(
                [agent.VOICE_COMMAND, "hello", ""],
                responses=["dictated", "REPLY"],
                markers=[b"You: ", b"You (voice): dictated", None, None],
            )
        self.assertIn("Heard a pause, ending the prompt.", output)
        self.assertIn("You (voice): dictated", output)
        self.assertIn("Assistant: REPLY", output)
        self.assertIn("Bye!", output)
        self.assertEqual(self._last_user_prompts(), ["dictated", "hello"])
        # Only what was said reached the model: the noise of the pause did not.
        audio = base64.b64decode(self._audio_blocks()[0]["data"])
        with fake_wave.open(fake_io.BytesIO(audio), "rb") as wav:
            self.assertEqual(
                wav.getnframes(),
                (room + 1) * agent.VOICE_SAMPLE_RATE * agent.VOICE_BLOCK_MS // 1000,
            )
            pcm = wav.readframes(wav.getnframes())
        self.assertGreater(max(pcm), 0)  # not the noise that was dropped

    def test_the_opening_bang_is_not_a_word(self) -> None:
        block = agent.VOICE_SAMPLE_RATE * agent.VOICE_BLOCK_MS // 1000
        watcher = agent.PauseWatcher()
        # A microphone that comes up with a bang in its very first block:
        # the opening blocks only measure the room, or that bang would pass
        # for a word and raise the bar above every word after it.
        for i in range(agent.VOICE_NOISE_BLOCKS):
            watcher.add(1.0 if i == 0 else 0.01, block)
        self.assertFalse(watcher.spoken)
        # The bar falls back to the room, so a word after the bang is heard.
        for _ in range(4 * agent.VOICE_NOISE_BLOCKS):
            watcher.add(0.01, block)
        self.assertLess(watcher.threshold, 0.2)
        watcher.add(0.2, block)  # a word over the quiet room
        self.assertTrue(watcher.spoken)
        self.assertEqual(watcher.voice_blocks, 5 * agent.VOICE_NOISE_BLOCKS + 1)

    def test_nothing_spoken_is_not_sent_to_the_model(self) -> None:
        room = agent.VOICE_NOISE_BLOCKS
        with fake_voice_modules(levels=[0.05] * (room * 3)):
            output = self._run_agent(
                [agent.VOICE_COMMAND, "", "hello", ""],
                responses=["REPLY"],
                markers=[b"You: ", b"Recording...", b"You: ", b"You: "],
            )
        self.assertIn("Nothing recorded.", output)
        self.assertIn("is what counts as speech", output)
        # The model is asked nothing about the room: it is not a prompt.
        self.assertEqual(self._audio_blocks(), [])
        self.assertEqual(self._last_user_prompts(), ["hello"])

    def test_typing_the_next_prompt_does_not_stall_the_recording(self) -> None:
        # The whole next prompt, typed while the recording is still running:
        # the Enter at its end stops the recording, and the text belongs to
        # the recording rather than to the prompt that comes after it.
        with fake_voice_modules():
            output = self._run_agent(
                [agent.VOICE_COMMAND, "Capital of France", ""],
                responses=["Paris", "REPLY"],
                markers=[b"You: ", b"Recording...", b"You: "],
            )
        self.assertIn("You (voice): Paris", output)
        self.assertIn("Assistant: REPLY", output)
        self.assertIn("Bye!", output)
        self.assertEqual(self._last_user_prompts(), ["Paris"])

    def test_pause_ends_the_recording_only_after_a_word(self) -> None:
        block = agent.VOICE_SAMPLE_RATE * agent.VOICE_BLOCK_MS // 1000
        watcher = agent.PauseWatcher()
        # A quiet room says nothing, so it must not cut off a recording that
        # has not started yet.
        quiet = agent.VOICE_SILENCE_MS // agent.VOICE_BLOCK_MS + 1
        for _ in range(quiet):
            watcher.add(0.0, block)
        self.assertFalse(watcher.spoken)
        self.assertFalse(watcher.paused)
        # A word, a short breath and the word again: the pause never grows
        # long enough to end anything.
        for level in [0.5, 0.0, 0.0, 0.5]:
            watcher.add(level, block)
        self.assertTrue(watcher.spoken)
        self.assertFalse(watcher.paused)
        # The pause that follows the last word ends the recording, and only
        # the blocks up to that word are worth keeping.
        for _ in range(agent.VOICE_SILENCE_MS // agent.VOICE_BLOCK_MS):
            watcher.add(0.0, block)
        self.assertTrue(watcher.paused)
        self.assertEqual(watcher.voice_blocks, quiet + 4)

    def test_silence_before_the_first_word_is_not_counted(self) -> None:
        block = agent.VOICE_SAMPLE_RATE * agent.VOICE_BLOCK_MS // 1000
        watcher = agent.PauseWatcher()
        # Ten pauses worth of quiet before anybody speaks: none of it counts.
        for _ in range(10 * (agent.VOICE_SILENCE_MS // agent.VOICE_BLOCK_MS)):
            watcher.add(0.0, block)
        self.assertEqual(watcher.silent_ms, 0)
        watcher.add(0.5, block)  # the word
        watcher.add(0.0, block)
        self.assertEqual(watcher.silent_ms, agent.VOICE_BLOCK_MS)
        # So the pause is counted from the word, not from the recording.
        for _ in range(agent.VOICE_SILENCE_MS // agent.VOICE_BLOCK_MS - 1):
            watcher.add(0.0, block)
        self.assertTrue(watcher.paused)

    def test_room_noise_does_not_hide_the_pause(self) -> None:
        block = agent.VOICE_SAMPLE_RATE * agent.VOICE_BLOCK_MS // 1000
        watcher = agent.PauseWatcher()
        # A noisy room, a word over the noise, and then the same noise again:
        # however loud the room is, the pause behind it is still a pause.
        for _ in range(agent.VOICE_NOISE_BLOCKS):
            watcher.add(0.05, block)
        self.assertEqual(watcher.noise, 0.05)
        self.assertGreater(watcher.threshold, 0.05)  # the noise stays silence
        watcher.add(0.2, block)  # the word
        self.assertTrue(watcher.spoken)
        for _ in range(agent.VOICE_SILENCE_MS // agent.VOICE_BLOCK_MS - 1):
            watcher.add(0.05, block)  # still a block short of a full pause
            self.assertFalse(watcher.paused)
        watcher.add(0.05, block)
        self.assertTrue(watcher.paused)

    def test_a_dropout_does_not_pass_for_a_silent_room(self) -> None:
        block = agent.VOICE_SAMPLE_RATE * agent.VOICE_BLOCK_MS // 1000
        watcher = agent.PauseWatcher()
        for _ in range(agent.VOICE_NOISE_BLOCKS):
            watcher.add(0.05, block)
        watcher.add(0.2, block)  # the word
        # A block that drops to nothing in the middle of the pause must not
        # be taken for a silent room, which would turn the noise into speech.
        for i in range(agent.VOICE_SILENCE_MS // agent.VOICE_BLOCK_MS):
            watcher.add(0.0 if i in (5, 12) else 0.05, block)
        self.assertTrue(watcher.paused)
        self.assertEqual(watcher.noise, 0.05)
        self.assertGreater(watcher.threshold, 0.05)

    def test_quiet_microphone_still_hears_the_pause(self) -> None:
        block = agent.VOICE_SAMPLE_RATE * agent.VOICE_BLOCK_MS // 1000
        watcher = agent.PauseWatcher()
        # The other end of the scale: a mic so quiet that speech sits at a
        # thousandth of full scale still has to be told apart from the room.
        for _ in range(agent.VOICE_NOISE_BLOCKS):
            watcher.add(0.0004, block)
        watcher.add(0.006, block)
        self.assertTrue(watcher.spoken)
        self.assertLess(watcher.threshold, 0.006)
        for _ in range(agent.VOICE_SILENCE_MS // agent.VOICE_BLOCK_MS + 1):
            watcher.add(0.0004, block)
        self.assertTrue(watcher.paused)

    def test_voice_prompt_audio_is_a_mono_16khz_wav(self) -> None:
        import io as fake_io
        import wave as fake_wave

        import numpy as np

        samples = np.zeros(agent.VOICE_SAMPLE_RATE, dtype="float32")
        with fake_wave.open(fake_io.BytesIO(agent.encode_wav(samples)), "rb") as wav:
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(wav.getsampwidth(), 2)
            self.assertEqual(wav.getframerate(), agent.VOICE_SAMPLE_RATE)
            self.assertEqual(wav.getnframes(), len(samples))

    def test_a_quiet_recording_is_turned_up_before_it_is_sent(self) -> None:
        import io as fake_io
        import wave as fake_wave

        import numpy as np

        def peak_of(samples: agent.AudioSamples) -> float:
            with fake_wave.open(fake_io.BytesIO(agent.encode_wav(samples)), "rb") as wav:
                pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
            return float(cast("float", np.max(np.abs(pcm)))) / 32767

        # Speech spoken quietly is a whisper the model guesses at, so it is
        # brought up to a level it can transcribe.
        quiet = np.full(1600, 0.01, dtype="float32")
        self.assertAlmostEqual(peak_of(quiet), agent.VOICE_PEAK, delta=0.01)
        # A recording of nothing but the room is not amplified without bound.
        hiss = np.full(1600, 0.0001, dtype="float32")
        self.assertLessEqual(peak_of(hiss), agent.VOICE_MAX_GAIN * 0.0001 + 0.01)
        # A recording that is already loud enough is left alone.
        loud = np.full(1600, 0.99, dtype="float32")
        self.assertAlmostEqual(peak_of(loud), 0.99, delta=0.01)
        # Silence stays silence, rather than being turned into full-scale hiss.
        self.assertEqual(peak_of(np.zeros(1600, dtype="float32")), 0.0)

    def test_transcription_asks_the_model_and_skips_thinking(self) -> None:
        with fake_voice_modules():
            _ = self._run_agent(
                [agent.VOICE_COMMAND, "", ""],
                responses=["typed out loud", "REPLY"],
                markers=[b"You: ", b"Recording...", b"You: "],
            )
        first = FakeOllamaHandler.payloads[0]
        self.assertEqual(first["model"], "test-model")
        self.assertEqual(first["reasoning_effort"], "none")
        parts = cast("list[agent.ContentPart]", first["messages"][0]["content"])
        self.assertEqual(parts[0]["type"], "text")
        self.assertEqual(cast("agent.TextPart", parts[0])["text"], agent.TRANSCRIBE_PROMPT)
        self.assertEqual(parts[1]["type"], "input_audio")

    @unittest.skipIf(readline is None, "readline is not available")
    def test_voice_prompt_kept_in_input_history(self) -> None:
        with fake_voice_modules():
            _ = self._run_agent(
                [agent.VOICE_COMMAND, "", ""],
                responses=["remember me", "REPLY"],
                markers=[b"You: ", b"Recording...", b"You: "],
            )
        history = Path(agent.HISTORY_FILE).read_text(encoding="utf-8")
        self.assertIn("remember me", history)

    def test_voice_prompt_without_packages_reports_error(self) -> None:
        with fake_voice_modules(broken=("sounddevice",)):
            output = self._run_agent(
                [agent.VOICE_COMMAND, "hello", ""], responses=["REPLY"]
            )
        self.assertIn("pip install sounddevice", output)
        self.assertIn("Assistant: REPLY", output)
        # The failed voice prompt is not sent, the dialog keeps working.
        self.assertEqual(self._last_user_prompts(), ["hello"])

    def test_voice_prompt_with_broken_microphone_reports_error(self) -> None:
        with fake_voice_modules(mic_error=True):
            output = self._run_agent(
                [agent.VOICE_COMMAND, "hello", ""], responses=["REPLY"]
            )
        self.assertIn("no default input device", output)
        self.assertIn("Assistant: REPLY", output)
        self.assertEqual(self._last_user_prompts(), ["hello"])

    def test_voice_prompt_with_failing_transcription_reports_error(self) -> None:
        FakeOllamaHandler.audio_error = "audio is not supported"
        self.addCleanup(setattr, FakeOllamaHandler, "audio_error", None)
        with fake_voice_modules():
            output = self._run_agent(
                [agent.VOICE_COMMAND, "", "hello", ""],
                responses=["REPLY"],
                markers=[b"You: ", b"Recording...", b"You: ", b"You: "],
            )
        self.assertIn("voice input failed (HTTP Error 500", output)
        self.assertIn("Assistant: REPLY", output)
        # The prompt with no transcript is never sent, the dialog keeps going.
        self.assertEqual(self._last_user_prompts(), ["hello"])

    def test_silent_voice_prompt_is_ignored(self) -> None:
        with fake_voice_modules():
            output = self._run_agent(
                [agent.VOICE_COMMAND, "", "hello", ""],
                responses=["", "REPLY"],
                markers=[b"You: ", b"Recording...", b"You: ", b"You: "],
            )
        self.assertIn("Nothing recognized", output)
        self.assertIn("Assistant: REPLY", output)
        self.assertEqual(self._last_user_prompts(), ["hello"])

    def test_reply_spoken_by_default(self) -> None:
        agent.SPEAK_DEFAULT = True
        with fake_voice_modules() as calls:
            output = self._run_agent(["hello", ""], responses=["REPLY"])
        self.assertIn("Voice output on", output)
        self.assertIn("Assistant: REPLY", output)
        self.assertEqual(calls["spoken"], [(agent.PIPER_VOICE_EN, "REPLY")])
        self.assertEqual(len(calls["played"]), 1)

    def test_reply_not_spoken_when_voice_output_is_off(self) -> None:
        with fake_voice_modules() as calls:
            output = self._run_agent(["hello", ""], responses=["REPLY"])
        self.assertIn("Assistant: REPLY", output)
        self.assertEqual(calls["spoken"], [])
        self.assertEqual(calls["played"], [])

    def test_reply_spoken_after_speak_toggle(self) -> None:
        with fake_voice_modules() as calls:
            output = self._run_agent(
                [agent.SPEAK_COMMAND, "hello", ""],
                responses=["REPLY"],
                markers=[b"You: ", b"You: ", b"You: "],
            )
        self.assertIn(agent.PIPER_VOICE_EN, output)
        self.assertIn(agent.PIPER_VOICE_RU, output)
        self.assertIn("Assistant: REPLY", output)
        self.assertIn("Bye!", output)
        self.assertEqual(calls["spoken"], [(agent.PIPER_VOICE_EN, "REPLY")])
        self.assertEqual(len(calls["played"]), 1)
        self.assertEqual(calls["played"][0][1], 22050)

    def test_speak_toggle_mutes_again(self) -> None:
        with fake_voice_modules() as calls:
            output = self._run_agent(
                [agent.SPEAK_COMMAND, agent.SPEAK_COMMAND, "hello", ""],
                responses=["REPLY"],
                markers=[b"You: ", b"You: ", b"You: ", b"You: "],
            )
        self.assertIn("Voice output off.", output)
        self.assertEqual(calls["spoken"], [])

    def test_voice_played_for_every_reply_while_on(self) -> None:
        with fake_voice_modules() as calls:
            _ = self._run_agent(
                [agent.SPEAK_COMMAND, "one", "two", ""],
                responses=["FIRST", "SECOND"],
                markers=[b"You: "] * 5,
            )
        self.assertEqual(
            calls["spoken"],
            [(agent.PIPER_VOICE_EN, "FIRST"), (agent.PIPER_VOICE_EN, "SECOND")],
        )

    def test_ctrl_c_while_speaking_stops_the_voice_and_keeps_the_dialog(
        self,
    ) -> None:
        with fake_voice_modules(interrupt_wait=True) as calls:
            output = self._run_agent(
                [agent.SPEAK_COMMAND, "hello", "again", ""],
                responses=["FIRST", "SECOND"],
                markers=[b"You: "] * 4,
            )
        self.assertIn("Assistant: FIRST", output)
        self.assertIn("Assistant: SECOND", output)
        # Every reply has its speech cut short, and the dialog goes on.
        self.assertEqual(output.count("Voice stopped."), 2)
        self.assertEqual(len(calls["played"]), 2)
        self.assertIn("Bye!", output)

    def test_russian_reply_spoken_with_russian_voice(self) -> None:
        with fake_voice_modules() as calls:
            output = self._run_agent(
                [agent.SPEAK_COMMAND, "привет", ""],
                responses=["Привет! Как дела?"],
                markers=[b"You: "] * 3,
            )
        self.assertIn("Assistant: Привет!", output)
        self.assertEqual(calls["spoken"], [(agent.PIPER_VOICE_RU, "Привет! Как дела?")])

    def test_only_the_language_actually_spoken_is_downloaded(self) -> None:
        with fake_voice_modules() as calls:
            _ = self._run_agent(
                [agent.SPEAK_COMMAND, "one", "два", ""],
                responses=["English answer", "Русский ответ"],
                markers=[b"You: "] * 5,
            )
        self.assertEqual(
            calls["downloaded"],
            [
                (agent.PIPER_VOICE_EN, agent.TTS_DIR),
                (agent.PIPER_VOICE_RU, agent.TTS_DIR),
            ],
        )

    def test_voice_downloaded_once_and_cached(self) -> None:
        with fake_voice_modules() as calls:
            _ = self._run_agent(
                [agent.SPEAK_COMMAND, "one", "two", ""],
                responses=["FIRST", "SECOND"],
                markers=[b"You: "] * 5,
            )
            self.assertEqual(
                calls["downloaded"], [(agent.PIPER_VOICE_EN, agent.TTS_DIR)]
            )
            self.assertEqual(len(calls["loaded"]), 1)
            model_path, config_path = calls["loaded"][0]
            self.assertTrue(model_path.endswith(f"{agent.PIPER_VOICE_EN}.onnx"))
            self.assertTrue(config_path.endswith(f"{agent.PIPER_VOICE_EN}.onnx.json"))
            # A second session reuses the files already on disk.
            calls["downloaded"].clear()
            _ = self._run_agent(
                [agent.SPEAK_COMMAND, "hello", ""],
                responses=["REPLY"],
                markers=[b"You: "] * 3,
            )
        self.assertEqual(calls["downloaded"], [])
        self.assertEqual(
            calls["spoken"],
            [
                (agent.PIPER_VOICE_EN, "FIRST"),
                (agent.PIPER_VOICE_EN, "SECOND"),
                (agent.PIPER_VOICE_EN, "REPLY"),
            ],
        )

    def test_detect_language(self) -> None:
        self.assertEqual(agent.detect_language("Hello there"), "en")
        self.assertEqual(agent.detect_language("Привет, как дела?"), "ru")
        # The script the reply mostly uses wins, whatever the other one is.
        self.assertEqual(agent.detect_language("Ответ про Python 3.11 и списки"), "ru")
        self.assertEqual(agent.detect_language("Answer mentions «Привет» once"), "en")
        self.assertEqual(agent.detect_language("1234 - 5678 = ?"), "en")

    def test_speakable_text_strips_markup(self) -> None:
        self.assertEqual(
            agent.speakable_text(
                "Here is `print(1)` and [docs](https://example.com/x) plus "
                + "https://example.org/y\n\n```python\nprint('nope')\n```\n**Done!**"
            ),
            "Here is print(1) and docs plus link Done!",
        )

    def test_speakable_text_link_word_follows_language(self) -> None:
        self.assertEqual(
            agent.speakable_text(
                "Смотри https://example.com", agent.TTS_LINK_WORDS["ru"]
            ),
            "Смотри ссылка",
        )

    def test_speakable_text_caps_long_reply(self) -> None:
        spoken = agent.speakable_text("word " * agent.TTS_MAX_CHARS)
        self.assertLessEqual(len(spoken), agent.TTS_MAX_CHARS + len(", and more."))
        self.assertTrue(spoken.endswith(", and more."))

    def test_voice_output_without_packages_reports_error(self) -> None:
        with fake_voice_modules(broken=("piper", "piper.download_voices")):
            output = self._run_agent(
                [agent.SPEAK_COMMAND, "hello", ""], responses=["REPLY"]
            )
        self.assertIn("pip install piper-tts sounddevice", output)
        self.assertIn("Assistant: REPLY", output)
        # Voice output stays off, the dialog keeps working.
        self.assertNotIn("Voice output on", output)

    def test_voice_output_with_broken_model_reports_error(self) -> None:
        with fake_voice_modules(tts_error=True):
            output = self._run_agent(
                [agent.SPEAK_COMMAND, "hello", ""], responses=["REPLY"]
            )
        self.assertIn("cannot enable voice output (broken onnx model)", output)
        self.assertIn("Assistant: REPLY", output)

    def test_reply_with_nothing_speakable_is_not_played(self) -> None:
        with fake_voice_modules() as calls:
            output = self._run_agent(
                [agent.SPEAK_COMMAND, "hello", ""],
                responses=["```\nprint('hi')\n```"],
                markers=[b"You: "] * 3,
            )
        self.assertIn("Assistant:", output)
        self.assertEqual(calls["spoken"], [])
        self.assertEqual(calls["played"], [])

    def test_translate_command_sends_its_prompt(self) -> None:
        with fake_voice_modules():
            output = self._run_agent(
                [agent.TRANSLATE_COMMAND, "what is the weather", ""],
                responses=["FIRST", "SECOND"],
            )
        self.assertIn("Assistant: FIRST", output)
        self.assertIn("Assistant: SECOND", output)
        self.assertEqual(
            self._last_user_prompts(),
            [agent.TRANSLATE_PROMPT, "what is the weather"],
        )

    def test_translate_command_is_kept_in_input_history(self) -> None:
        with fake_voice_modules():
            _ = self._run_agent([agent.TRANSLATE_COMMAND, ""], responses=["REPLY"])
        history = Path(agent.HISTORY_FILE).read_text(encoding="utf-8")
        self.assertIn(agent.TRANSLATE_COMMAND, history)

    def test_translate_command_ru_sends_its_prompt(self) -> None:
        with fake_voice_modules():
            output = self._run_agent(
                [agent.TRANSLATE_COMMAND_RU, "какая погода", ""],
                responses=["FIRST", "SECOND"],
            )
        self.assertIn("Assistant: FIRST", output)
        self.assertIn("Assistant: SECOND", output)
        self.assertEqual(
            self._last_user_prompts(),
            [agent.TRANSLATE_PROMPT_RU, "какая погода"],
        )

    @staticmethod
    def _system_content() -> str:
        content = FakeOllamaHandler.payloads[-1]["messages"][0]["content"]
        assert isinstance(content, str)  # the system prompt is plain text
        return content

    def test_default_system_prompt_answers_in_russian(self) -> None:
        with fake_voice_modules():
            _ = self._run_agent(["привет", ""], responses=["REPLY"])
        system = FakeOllamaHandler.payloads[-1]["messages"][0]
        self.assertEqual(system["role"], "system")
        content = self._system_content()
        self.assertIn("Answer in Russian", content)
        self.assertNotIn("Answer in English", content)

    def test_translate_command_ru_switches_the_answers_to_english(self) -> None:
        # The system prompt must name English too, or /r only asks for the
        # translation while the system prompt still forces Russian answers.
        with fake_voice_modules():
            _ = self._run_agent(
                [agent.TRANSLATE_COMMAND_RU, "какая погода", ""],
                responses=["FIRST", "SECOND"],
            )
        system = FakeOllamaHandler.payloads[-1]["messages"][0]
        self.assertEqual(system["role"], "system")
        content = self._system_content()
        self.assertIn("Answer in English", content)
        self.assertNotIn("Answer in Russian", content)
        # The language comes last, so no rule after it can contradict it.
        self.assertEqual(
            content.splitlines()[-1],
            agent.ANSWER_IN.format(language=agent.REPLY_LANGUAGE_EN),
        )

    def test_translate_command_e_switches_the_answers_back_to_russian(self) -> None:
        with fake_voice_modules():
            _ = self._run_agent(
                [
                    agent.TRANSLATE_COMMAND_RU,
                    "hello",
                    agent.TRANSLATE_COMMAND,
                    "привет",
                    "",
                ],
                responses=["ONE", "TWO", "THREE", "FOUR"],
            )
        content = self._system_content()
        self.assertIn("Answer in Russian", content)
        self.assertNotIn("Answer in English", content)


if __name__ == "__main__":
    _ = unittest.main()
