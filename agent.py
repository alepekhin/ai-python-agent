#!/usr/bin/env python3
"""Interactive CLI AI agent with conversation history, tools and voice."""

from __future__ import annotations

import argparse
import base64
import functools
import html
import http.server
import io
import json
import math
import os
import re
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from collections import deque
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypedDict, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

if TYPE_CHECKING:  # voice support is optional at runtime, but typed here
    import numpy as np
    import numpy.typing as npt
    from piper import PiperVoice

    class AudioStream(Protocol):
        def __enter__(self) -> AudioStream: ...
        def __exit__(self, *exc: object) -> object: ...

    class SoundDevice(Protocol):
        """The part of sounddevice this agent uses, since it ships no stubs."""

        PortAudioError: type[Exception]

        def RawInputStream(self, **kwargs: object) -> AudioStream: ...

        def play(self, data: AudioSamples, samplerate: int) -> None: ...

        def wait(self) -> object: ...

        def stop(self) -> None: ...

try:  # readline is POSIX-only, may be missing on Windows or embedded builds
    import readline
except ImportError:
    readline = None  # type: ignore[assignment]

try:  # termios/tty are POSIX-only and needed to read a bare Enter keypress
    import termios
    import tty
except ImportError:
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]

try:  # select is POSIX-only, used to watch for a keypress without blocking
    import select
except ImportError:
    select = None  # type: ignore[assignment]

# The shapes sent to and received from the model. The parts of a message are
# spelled out so that every place handling them knows what keys it can use;
# JSON decoded from a response is narrow where it is read, not left as Any.
JsonValue: TypeAlias = (
    "None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]"
)
JsonObject: TypeAlias = "dict[str, JsonValue]"


class TextPart(TypedDict):
    type: Literal["text"]
    text: str


class ImageUrl(TypedDict):
    url: str


class ImagePart(TypedDict):
    type: Literal["image_url"]
    image_url: ImageUrl


class InputAudio(TypedDict):
    data: str
    format: str


class AudioPart(TypedDict):
    type: Literal["input_audio"]
    input_audio: InputAudio


ContentPart: TypeAlias = TextPart | ImagePart | AudioPart
Content: TypeAlias = str | list[ContentPart]


class Message(TypedDict):
    role: str
    content: Content


class ChatRequest(TypedDict):
    model: str
    messages: list[Message]
    stream: bool
    session_id: str


AudioSamples: TypeAlias = "npt.NDArray[np.float32]"


def _sound_device() -> SoundDevice:
    """Import the optional playback library, giving it a typed surface."""
    import sounddevice as sd  # pyright: ignore[reportMissingTypeStubs]

    return cast("SoundDevice", sd)  # pyright: ignore[reportInvalidCast]


def as_object(value: object) -> dict[str, object]:
    """Treat a decoded JSON value as an object, failing loudly otherwise.

    Args:
        value: a value decoded from JSON.

    Returns:
        The object, with its values still to be checked by the caller.

    Raises:
        KeyError: if the value is not a JSON object.
    """
    if not isinstance(value, dict):
        raise KeyError("expected a JSON object")
    return cast("dict[str, object]", value)


def _fetch_text(url: str | urllib.request.Request, timeout: int) -> str:
    """Read an HTTP response as text, whatever bytes it answers with."""
    with cast(
        io.BufferedIOBase, urllib.request.urlopen(url, timeout=timeout)
    ) as response:
        return response.read().decode("utf-8", errors="replace")


def _fetch_json(url: str | urllib.request.Request, timeout: int) -> object:
    """Read and decode an HTTP response as JSON."""
    return cast(object, json.loads(_fetch_text(url, timeout)))


def _reply_text(data: object) -> str:
    """Take the assistant's message out of a chat-completion response.

    Args:
        data: a value decoded from the model's JSON response.

    Returns:
        The text of the first choice.

    Raises:
        KeyError: if the response does not have the expected shape.
    """
    choices = as_object(data)["choices"]
    if not isinstance(choices, list) or not choices:
        raise KeyError("choices")
    message = as_object(as_object(cast("list[object]", choices)[0])["message"])
    content = message["content"]
    if not isinstance(content, str):
        raise KeyError("content")
    return content


# Configuration: model, API endpoint, history limit, search service
MODEL: str = "gemma4:latest"
# The OpenAI-compatible endpoint, not /api/chat: it is the only one that
# accepts an audio prompt, which the model transcribes on its own.
OLLAMA_URL: str = "http://localhost:11434/v1/chat/completions"
OLLAMA_TIMEOUT: int = 300  # audio prompts make the model think before answering
HISTORY_LIMIT: int = 32  # cap history to stay within model context
HISTORY_FILE: str = str(
    Path.home() / ".local" / "share" / "ai-python-agent" / "history"
)
# The request sent to the model on every turn, so the prompt that produced the
# last answer can be read afterwards, system prompt and history included.
LAST_PROMPT_FILE: str = str(
    Path.home() / ".local" / "share" / "ai-python-agent" / "last_prompt.json"
)
# Web server mode (`--serve`): the same agent over HTTP, one conversation per
# session id. Conversations are dropped when this many exist, the least
# recently used first, so a server left running cannot grow without end.
SERVER_HOST: str = "0.0.0.0"
SERVER_PORT: int = 8765
SESSION_LIMIT: int = 64
# A request body bigger than this is refused instead of read into memory.
REQUEST_MAX_BYTES: int = 8_000_000
DDG_URL: str = "https://html.duckduckgo.com/html/"
# The forecast page of the village of Khimosi, Leningrad oblast. It is the one
# place this tool reads: another place would need another page of the site.
WEATHER_URL: str = "https://ru-meteo.ru/khimozi"
WEATHER_PLACE: str = "Химози"
WEATHER_PLACE_NAMES: frozenset[str] = frozenset(
    {
        "химози",
        "khimozi",
        "деревня химози",
        "д химози",
        "derevnya khimozi",
    }
)
WEATHER_TIMEOUT: int = 20  # the page is small, but the site may be slow
# A tool tag counts only on a line of its own, the way the system prompt asks
# for it: a model that quotes the syntax in an answer is not asking for a tool.
SEARCH_RE: re.Pattern[str] = re.compile(
    r"^[ \t]*\[SEARCH:\s*(.+?)\][ \t]*$", re.MULTILINE
)

READ_RE: re.Pattern[str] = re.compile(r"^[ \t]*\[READ:\s*(.+?)\][ \t]*$", re.MULTILINE)
# The date and time need no argument, so the tag stands on its own: [DATE].
# An IANA timezone may follow it, as in [DATE: Europe/Moscow], when the time
# of another place is asked for; without one the local time is told.
DATE_RE: re.Pattern[str] = re.compile(
    r"^[ \t]*\[DATE(?::\s*(.*?))?\][ \t]*$", re.MULTILINE
)
# The weather is read from the forecast page of Khimosi, so the tag needs no
# argument: [WEATHER]. The name of the place may follow it, but only Khimosi
# is on that page, so another place is refused and left to [SEARCH: ...].
WEATHER_TAG_RE: re.Pattern[str] = re.compile(
    r"^[ \t]*\[WEATHER(?::\s*(.*?))?\][ \t]*$", re.MULTILINE
)
# An image is not read as text: it is attached to the request, so the model can
# look at it.
IMAGE_RE: re.Pattern[str] = re.compile(
    r"^[ \t]*\[IMAGE:\s*(.+?)\][ \t]*$", re.MULTILINE
)
# Image formats the model can look at, by suffix; anything else is refused
# rather than sent as something the model would only fail to decode.
IMAGE_MIME_TYPES: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}
IMAGE_MAX_BYTES: int = 5_000_000  # a bigger image is not attached
# How many images stay in the history with their bytes: an image is hundreds of
# kilobytes of base64 in every later request, so only the newest ones are kept
# and the model can ask for an older one again.
IMAGE_HISTORY_KEEP: int = 1
# Said along with the binary files a prompt names, when one of them is an image
# the model could look at.
IMAGE_HINT: str = "An image among them can be attached with [IMAGE: path] to be seen."
# Said in place of an image that was dropped from the history to keep it small.
IMAGE_DROPPED: str = "The image is not attached any more, ask for it again if needed."
# Stands in for the base64 of an image or a recording in the saved prompt.
MEDIA_LOGGED: str = "base64 not saved"
# Where the model may read files: None confines it to the directory the agent
# was started in, a list of directories widens that, an empty list opens the
# reads up to the whole filesystem.
READ_ROOTS: list[str] | None = None
READ_MAX_BYTES: int = 200_000  # a bigger file is sent truncated
# How much of a file is looked at to tell text from binary: a binary file is
# never read any further, the model only gets its path.
READ_PROBE_BYTES: int = 8_192
# A file name written in a prompt, e.g. "blood.jpg", "~/pics/a.png" or
# "data/1.bin": the agent notes the binary ones, since their contents are not
# sent and the model would not know what the prompt was about.
PROMPT_PATH_RE: re.Pattern[str] = re.compile(r"[~\w./\\-]*[\w-]\.[A-Za-z0-9]{1,8}\b")
BINARY_PATH_NOTE: str = (
    "Files named in this prompt that are binary, given by path and size only: {paths}."
)
MAX_TOOL_ROUNDS: int = 4  # tool results fed back per user prompt
# Added to a tool result, since a small model tends to ask for another tool
# instead of answering from what it just got.
ANSWER_FROM_RESULT: str = "Answer from this result, do not write a tool tag."

SYSTEM_PROMPT: str = """You are a helpful assistant with access to the internet
and to the files of the directory the agent was started in.
1st check your internal knowledge for general questions.
2nd when you need the current date or time: output exactly [DATE] on its own line.
3rd when you need the weather in Khimosi: output exactly [WEATHER] on its own line.
4th when you need real-time info: output exactly [SEARCH: query] on its own line.
5th when you need the content of a text file: output exactly [READ: path] on its own line.
6th when you need to see an image: output exactly [IMAGE: path] on its own line.
The time of another place is [DATE: IANA timezone], e.g. [DATE: Europe/Moscow].
The weather comes from ru-meteo.ru, and only for Khimosi; for another place
search the web instead. Search, date, weather and file results will be provided
in the next message as numbered title+snippet pairs, as the current date and
time, as the forecast, or as the file contents prefixed with line numbers, or
as the image itself.
Once a result is provided, answer from it — do not write another tag in the same turn.
Never guess the date, time or weather: ask with [DATE] or [WEATHER] first.
Paths are relative to the current directory; `~` is expanded.
Extract ALL facts from all snippets — dates, numbers, names, capabilities, features.
For service/website descriptions: summarize what they offer.
Weather example: if snippet says 'hourly forecast with precipitation/wind/UV',
report that info is available and describe the content.
Never say 'I cannot find' when results are provided.
Only search or read when needed — otherwise use general knowledge."""

# The answers are written in one language for the whole dialog, and that
# language is a line of the system prompt: a fixed "answer in Russian" in the
# prompt itself would fight /r, so the translate commands rewrite this line
# instead of adding a second, conflicting instruction.
DEFAULT_REPLY_LANGUAGE: str = "Russian"  # how this agent is used; /r switches
REPLY_LANGUAGE_EN: str = "English"
ANSWER_IN: str = "Answer in {language}, whatever language the prompt is written in."


def system_prompt(language: str = DEFAULT_REPLY_LANGUAGE) -> str:
    """Build the system prompt of a dialog answered in `language`.

    Args:
        language: the language the answers are written in.

    Returns:
        SYSTEM_PROMPT followed by the line that names the language.
    """
    return f"{SYSTEM_PROMPT}\n{ANSWER_IN.format(language=language)}"


def set_reply_language(messages: list[Message], language: str) -> None:
    """Make the model answer in `language` for the rest of the dialog.

    The system message is rewritten rather than a second one appended: a small
    model follows one system prompt far better than two that disagree, and the
    rewrite survives the history trimming, which never drops the first message.

    Args:
        messages: the conversation history, changed in place.
        language: the language the answers are to be written in.
    """
    messages[0] = {"role": "system", "content": system_prompt(language)}

MAX_SEARCH_RESULTS: int = 5  # max results to show per search
OPEN_METEO_GEO: str = "https://geocoding-api.open-meteo.com/v1/search"
OPEN_METEO_WX: str = "https://api.open-meteo.com/v1/forecast"

WEATHER_WORDS_RE: re.Pattern[str] = re.compile(
    r"\b(weather|temperature|forecast|rain|snow|wind|humid|cloud|sunny|storm)\b",
    re.IGNORECASE,
)

# Typing one of these sends the prompt of that language in place of the
# command, telling the model that the prompts to follow are written in it.
TRANSLATE_COMMAND: str = "/e"
TRANSLATE_PROMPT: str = "translate next prompts from English to Russian"
TRANSLATE_COMMAND_RU: str = "/r"
TRANSLATE_PROMPT_RU: str = "translate next prompts from Russian to English"

HELP_COMMAND: str = "/?"  # show help for slash commands
HELP_TEXT: str = """Commands:
  /? - show this help
  /q - quit (or empty prompt)
  /s - toggle voice output (on by default)
  /v - record voice prompt
  /f <path> - insert a file's contents into the prompt
  /o <path> - write every reply to a file (/o alone stops)
  /e - next prompts English -> answer Russian
  /r - next prompts Russian -> answer English
  /? - show this help
"""

# The contents of the file named after FILE_COMMAND are put in the prompt in
# place of the command, so the file can be the whole prompt or just a part of it.
FILE_COMMAND: str = "/f"
# FILE_COMMAND typed as a word of its own, anywhere in the prompt.
FILE_COMMAND_RE: re.Pattern[str] = re.compile(
    rf"(?<!\S){re.escape(FILE_COMMAND)}(?=\s|$)"
)

# OUTPUT_COMMAND names a file that every following assistant answer is appended
# to, so a dialog need not be copied out of the terminal by hand. Like /f, its
# path is confined to READ_ROOTS; /o with no path stops writing replies.
OUTPUT_COMMAND: str = "/o"
OUTPUT_COMMAND_RE: re.Pattern[str] = re.compile(
    rf"^{re.escape(OUTPUT_COMMAND)}(?:\s+(.*))?$"
)

VOICE_COMMAND: str = "/v"  # type the prompt instead of typing it
VOICE_SAMPLE_RATE: int = 16000  # sample rate of the WAV sent to the model
VOICE_BLOCK_MS: int = 100  # microphone read block size
# A pause this long ends the prompt on its own, so it can be dictated
# without touching the keyboard.
VOICE_SILENCE_MS: int = 2000
# What counts as a pause is decided against the room, not against a fixed
# level: the quietest of the last VOICE_NOISE_BLOCKS blocks is the noise
# the microphone hears, and only what is VOICE_NOISE_FACTOR times louder
# than that is speech. A fan, a hiss or a hot mic gain therefore cannot
# drown out the pause, and a quiet microphone is not deafened by the
# threshold either. VOICE_SPEECH_RMS is the last resort for a dead-silent
# input, where there is no noise to compare against.
VOICE_NOISE_BLOCKS: int = 10
VOICE_NOISE_FACTOR: float = 2.5
VOICE_SPEECH_RMS: float = 0.003
# The bar is raised at once when the room gets louder, but lowered only
# slowly, so one unvoiced syllable does not make the noise look like speech.
VOICE_NOISE_FALL: float = 0.1
VOICE_POLL_S: float = 0.1  # how often Enter and the pause are looked at
VOICE_HINT: str = "Voice input needs sounddevice: pip install sounddevice"
# A recording is turned up to this peak before it is sent, because speech
# spoken quietly from across the desk reaches the model's audio tower as a
# whisper it can only guess at, and a guess is what comes back as the
# transcript. The gain is capped, or a recording of nothing but room noise
# would be blown up into noise worth transcribing.
VOICE_PEAK: float = 0.95
VOICE_MAX_GAIN: float = 100.0
# The model transcribes the recording itself, so it is only asked to write
# down what it hears, in the language it hears it in, and thinking is off so
# the reply is short and quick.
TRANSCRIBE_PROMPT: str = (
    "Transcribe the audio verbatim, in the language it is spoken in."
    " Output the transcription only."
)

SPEAK_COMMAND: str = "/s"  # toggle spoken replies
SPEAK_DEFAULT: bool = True  # spoken replies are on unless muted with /s
# One Piper voice per language, picked automatically from the reply's script.
# Any name from `python -m piper.download_voices` works.
PIPER_VOICE_EN: str = "en_US-lessac-medium"
PIPER_VOICE_RU: str = "ru_RU-irina-medium"
PIPER_USE_CUDA: bool = False  # "cuda" needs onnxruntime-gpu, keep False on CPU
TTS_DIR: str = str(Path.home() / ".local" / "share" / "ai-python-agent" / "voices")
TTS_MAX_CHARS: int = 1200  # speak at most this much of a long reply, ~1 minute
TTS_HINT: str = (
    "Voice output needs piper-tts and sounddevice: pip install piper-tts sounddevice"
)

CODE_BLOCK_RE: re.Pattern[str] = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
MARKDOWN_LINK_RE: re.Pattern[str] = re.compile(r"\[([^\]]*)\]\([^)]*\)")
URL_RE: re.Pattern[str] = re.compile(r"(?:https?://|www\.)\S+")
MARKUP_RE: re.Pattern[str] = re.compile(r"[*_#>~|\[\]]")
CYRILLIC_RE: re.Pattern[str] = re.compile(r"[Ѐ-ӿ]")
LATIN_RE: re.Pattern[str] = re.compile(r"[A-Za-z]")

# Voice and the word spoken in place of a URL, per detected language.
TTS_VOICES: dict[str, str] = {"en": PIPER_VOICE_EN, "ru": PIPER_VOICE_RU}
TTS_LINK_WORDS: dict[str, str] = {"en": "link", "ru": "ссылка"}


WEEKDAY_NAMES: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
MONTH_NAMES: tuple[str, ...] = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


def current_datetime(argument: str = "") -> str:
    """Tell the model the current date and time.

    The time is taken from the computer the agent runs on, so the model does
    not have to guess today's date or the hour. The names of the weekdays and
    the months are spelled out in English whatever the locale, so the model
    always gets the same words to answer with.

    Args:
        argument: an optional IANA timezone name such as "Europe/Moscow";
                  empty or blank means the local time of this computer.

    Returns:
        The date, the time, the timezone and the ISO 8601 form of the moment,
        or a message explaining that the timezone is not known.
    """
    zone = argument.strip()
    try:
        if zone:
            now = datetime.now(ZoneInfo(zone))
        else:
            now = datetime.now().astimezone()
    except (ZoneInfoNotFoundError, ValueError):
        return (
            f"Cannot tell the time in {zone}: no such timezone,"
            f" use an IANA name such as Europe/Moscow"
        )
    offset = now.strftime("%z")
    offset = f"UTC{offset[:3]}:{offset[3:]}" if offset else "UTC"
    abbr = f" {now.tzname()}" if now.tzname() else ""
    stamp = (
        f"{WEEKDAY_NAMES[now.weekday()]}, {now.day:02d} "
        f"{MONTH_NAMES[now.month - 1]} {now.year}, "
        f"{now:%H:%M:%S}{abbr} ({offset})"
    )
    return (
        f"Current date and time: {stamp}\n"
        f"ISO 8601: {now.isoformat(timespec='seconds')}\n"
        f"Timezone: {zone or 'local time'}"
    )


HTML_TAG_RE: re.Pattern[str] = re.compile(r"<[^>]+>")


def _findall(
    pattern: str | re.Pattern[str], text: str, flags: int = 0
) -> list[tuple[str, ...]]:
    """Find every match as a tuple of texts, one per capturing group.

    ``re.findall`` is typed as returning ``Any`` here, so the matches are read
    through ``finditer``, whose groups are known to be strings.
    """
    return [
        match.groups("") if match.groups() else (match.group(0),)
        for match in re.finditer(pattern, text, flags)
    ]


def _plain_html(fragment: str) -> str:
    """Turn an HTML fragment into one line of text.

    Args:
        fragment: the HTML to read, tags and all.

    Returns:
        The text of the fragment, with the tags and the extra spaces gone and
        the entities decoded, so "&minus;1&deg;" comes out as "−1°".
    """
    text = html.unescape(HTML_TAG_RE.sub(" ", fragment))
    return re.sub(r"\s+", " ", text).strip()


def parse_weather(page: str) -> str:
    """Read the forecast out of the ru-meteo.ru page of Khimosi.

    The page puts the current conditions in a `last-report` block and the
    forecast for the coming days in a table, one cell per day. Both are read
    as they are, in Russian, so the model can quote them; the labels are
    English, as the rest of the tool results. A page that has neither is not
    understood, rather than reported as good weather.

    Args:
        page: the HTML of the forecast page.

    Returns:
        The forecast as a few lines of text, or an empty string when nothing
        on the page could be read.
    """
    lines: list[str] = []
    current = re.search(
        r'<div class="last-report">(.*?)<div class="clear">', page, re.DOTALL
    )
    if current:
        block = current.group(1)
        temp = re.search(
            r'<div class="current-temp">\s*<span[^>]*>([^<]+)</span>', block
        )
        condition = re.search(r'<li class="condition-descr">([^<]*)</li>', block)
        feels = re.search(r'<span class="apparent">([^<]+)</span>', block)
        now = ", ".join(
            filter(
                None,
                (
                    _plain_html(temp.group(1)) if temp else "",
                    _plain_html(condition.group(1)) if condition else "",
                ),
            )
        )
        if now:
            feels_like = (
                _plain_html(feels.group(1)).removeprefix("Ощущается как ")
                if feels
                else ""
            )
            lines.append(
                f"Now: {now}" + (f" (feels like {feels_like})" if feels_like else "")
            )
        # The wind, the pressure and the humidity are the list items of the
        # block; their labels are Russian, their values are what is shown.
        for (item,) in _findall(r"<li[^>]*>(.*?)</li>", block, re.DOTALL):
            text = _plain_html(item)
            for label, english in (
                ("Ветер:", "Wind:"),
                ("Давление:", "Pressure:"),
                ("Влажность воздуха:", "Humidity:"),
            ):
                if text.startswith(label):
                    lines.append(text.replace(label, english, 1))
        # The time of day ("Днём", "Вечером", "Ночью") with its weather.
        parts = [
            " ".join(filter(None, (_plain_html(part) for part in found)))
            for found in _findall(
                r'<span class="ext-time">([^<]*)</span>'
                + r'<span class="ext-cond">(.*?)</span>'
                + r'<span class="ext-text">([^<]*)</span>',
                block,
                re.DOTALL,
            )
        ]
        if parts:
            lines.append("Day parts: " + "; ".join(parts))
        report = re.search(
            r'<div class="report-time">\s*<p>(.*?)</p>', block, re.DOTALL
        )
        if report:
            lines.append(f"Report: {_plain_html(report.group(1))}")

    days: list[str] = []
    forecast = re.search(r'<table id="forecast">(.*?)</table>', page, re.DOTALL)
    for cell in (forecast.group(1).split("<td>") if forecast else []):
        if 'class="dt' not in cell:
            continue
        date = re.search(
            r'<div class="dt[^"]*">\s*<big[^>]*>([^<]*)</big>\s*([^<]*?)\s*</div>',
            cell,
        )
        weather = re.search(
            r'<div class="wtr[^"]*">.*?<big>([^<]+)</big>\s*<p>([^<]*)</p>',
            cell,
            re.DOTALL,
        )
        night = re.search(
            r'<div class="nprt[^"]*">\s*Ночью:\s*'
            + r'<span class="n_tmp">([^<]+)</span>(.*?)</div>',
            cell,
            re.DOTALL,
        )
        details = re.search(r'<div class="inf[^"]*">(.*?)</div>', cell, re.DOTALL)
        parts: list[str] = []
        if date:
            weekday = _plain_html(date.group(1))
            day_month = _plain_html(date.group(2))
            parts.append(f"{weekday}, {day_month}" if weekday else day_month)
        if weather:
            day_temperature = _plain_html(weather.group(1))
            day_condition = _plain_html(weather.group(2))
            parts.append(f"day {day_temperature} {day_condition}".strip())
        if night:
            text = f"night {_plain_html(night.group(1))}"
            night_condition = re.search(
                r'class="nPh"[^>]*title="([^"]*)"', night.group(2)
            )
            if night_condition:
                text += f" ({_plain_html(night_condition.group(1))})"
            parts.append(text)
        if details:
            bits = [
                _plain_html(f"<p>{paragraph}</p>")
                for (paragraph,) in _findall(
                    r"<p[^>]*>(.*?)</p>", details.group(1), re.DOTALL
                )
            ]
            bits = [bit for bit in bits if bit]
            if bits:
                parts.append(", ".join(bits))
        if parts:
            days.append("; ".join(parts))

    if days:
        lines.append("Forecast:")
        lines.extend(f"  {day}" for day in days)
    return "\n".join(lines)


def weather_forecast(argument: str = "") -> str:
    """Fetch the weather forecast of Khimosi from ru-meteo.ru.

    The page the tool reads is the forecast of one place, so another place is
    refused with a note to search for it instead, rather than answered with
    the weather of Khimosi.

    Args:
        argument: the place the model named, if any; empty means Khimosi.

    Returns:
        The forecast as text, or a message explaining why it could not be
        fetched or read.
    """
    place = argument.strip()
    if place and place.casefold() not in WEATHER_PLACE_NAMES:
        return (
            f"The forecast is read only for {WEATHER_PLACE}, not for {place};"
            f" use [SEARCH: weather {place}] for another place"
        )
    request = urllib.request.Request(
        WEATHER_URL,
        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"},
    )
    try:
        page = _fetch_text(request, WEATHER_TIMEOUT)
    except (urllib.error.URLError, OSError) as e:
        return f"Cannot fetch the weather from {WEATHER_URL}: {e}"
    forecast = parse_weather(page)
    if not forecast:
        return (
            f"Cannot read the weather forecast from {WEATHER_URL}:"
            f" the page is not understood"
        )
    return f"Weather forecast for {WEATHER_PLACE}, from {WEATHER_URL}:\n{forecast}"


def _get_weather(location: str) -> str:
    """Fetch and format current weather for a location using Open-Meteo APIs.

    Uses two steps:
    1. Geocoding API: find lat/lon/name for the given location string.
    2. Forecast API: get current weather (temperature, wind, condition).

    Returns a formatted string with weather info, or empty string on any error.
    """
    try:
        geo_url = (
            OPEN_METEO_GEO
            + "?"
            + urllib.parse.urlencode({"name": location, "count": 1})
        )
        geo = as_object(_fetch_json(geo_url, 10))
        results = geo.get("results", [])
        if not isinstance(results, list) or not results:
            return ""
        first = as_object(cast("list[object]", results)[0])
        lat, lon = first["latitude"], first["longitude"]
        name = first.get("name", location)

        wx_url = (
            OPEN_METEO_WX
            + "?"
            + urllib.parse.urlencode(
                {
                    "latitude": lat,
                    "longitude": lon,
                    "current_weather": "true",
                }
            )
        )
        wx = as_object(_fetch_json(wx_url, 10))

        cw = as_object(wx.get("current_weather", {}))
        temp = cw.get("temperature")
        wind = cw.get("windspeed")
        desc = cw.get("weathercode")
        WMO: dict[object, str] = {
            0: "Clear sky",
            1: "Mainly clear",
            2: "Partly cloudy",
            3: "Overcast",
            45: "Fog",
            48: "Rime fog",
            51: "Light drizzle",
            53: "Moderate drizzle",
            55: "Dense drizzle",
            61: "Slight rain",
            63: "Moderate rain",
            65: "Heavy rain",
            71: "Slight snow",
            73: "Moderate snow",
            75: "Heavy snow",
            80: "Slight rain showers",
            81: "Moderate rain showers",
            82: "Violent rain showers",
            95: "Thunderstorm",
            96: "Thunderstorm with hail",
            99: "Severe thunderstorm with hail",
        }
        condition = WMO.get(desc, f"Code {desc}") if desc is not None else "Unknown"

        lines = [f"Current weather in {name}:"]
        if temp is not None:
            lines.append(f"  Temperature: {temp}°C")
        lines.append(f"  Condition: {condition}")
        if wind is not None:
            lines.append(f"  Wind speed: {wind} km/h")
        return "\n".join(lines)
    except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError):
        return ""


def search_web(query: str) -> str:
    """Search the web for the given query using DuckDuckGo, optionally fetching weather.

    Returns a formatted string with up to MAX_SEARCH_RESULTS (5) entries:
    each entry has a numbered title and a snippet.

    If the query mentions weather (via WEATHER_WORDS_RE), extracts the location string
    from the query (stripping common prepositions and country names), then calls
    _get_weather() and prepends the weather info to the results.

    Returns:
        Formatted search results string, or error message if the search fails.
    """
    data = urllib.parse.urlencode({"q": query}).encode("utf-8")
    req = urllib.request.Request(
        DDG_URL,
        data=data,
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
            "Content-Type": "application/x-www-form-urlencoded",
            "Referer": "https://html.duckduckgo.com/",
        },
    )
    try:
        page = _fetch_text(req, 30)
    except (urllib.error.URLError, OSError) as e:
        return f"Search error: {e}"

    titles = _findall(r'class="result__a"[^>]*>(.*?)</a>', page)
    snippets = _findall(r'class="result__snippet"[^>]*>(.*?)</a>', page)

    results: list[str] = []
    for i in range(min(len(titles), len(snippets), MAX_SEARCH_RESULTS)):
        title = html.unescape(re.sub(r"<[^>]+>", "", titles[i][0])).strip()
        snippet = html.unescape(re.sub(r"<[^>]+>", "", snippets[i][0])).strip()
        results.append(f"{i + 1}. {title}\n   {snippet}")

    if not results:
        return "No search results found."

    output = "Search results:\n" + "\n".join(results)

    if WEATHER_WORDS_RE.search(query):
        location = re.sub(WEATHER_WORDS_RE, "", query).strip()
        location = re.sub(
            r"\b(in|at|for|today|now|tomorrow|yesterday|this|current|russia|usa|uk|canada|germany|france|china|japan|india|australia|brazil)\b",
            "",
            location,
            flags=re.IGNORECASE,
        )
        location = re.sub(r"[,]", " ", location)
        location = re.sub(r"\s+", " ", location).strip(" ,.-")
        if location:
            wx = _get_weather(location)
            if wx:
                output = wx + "\n\n" + output

    return output


def resolve_read_path(path: str) -> tuple[Path | None, str]:
    """Resolve a path the model or the user named, keeping it inside the roots.

    A relative path is taken from the first READ_ROOTS directory, `~` is
    expanded, and symlinks are followed, but the result must still sit inside
    one of the READ_ROOTS directories, so neither can walk out with `../`.

    Args:
        path: the file to reach, as it was written.

    Returns:
        The resolved file, or None and the reason it is not readable.
    """
    roots = [Path.cwd()] if READ_ROOTS is None else READ_ROOTS
    allowed = [Path(root).expanduser().resolve() for root in roots]
    base = allowed[0] if allowed else Path.cwd()
    try:
        target = Path(path).expanduser()
        target = (target if target.is_absolute() else base / target).resolve()
    except (OSError, ValueError) as e:
        return None, str(e)
    if not any(target == root or root in target.parents for root in allowed):
        return None, f"outside {', '.join(str(r) for r in allowed)}"
    if target.is_dir():
        return None, "it is a directory"
    return target, ""


def is_binary(target: Path) -> bool:
    """Tell a binary file from a text one by the first bytes of its content.

    Only READ_PROBE_BYTES are looked at, and a file that cannot be opened is
    not binary, so the caller reports it as unreadable instead.

    Args:
        target: an already resolved path.

    Returns:
        True if the file looks binary, False if it looks like text or is
        missing.
    """
    try:
        with target.open("rb") as handle:
            return b"\0" in handle.read(READ_PROBE_BYTES)
    except OSError:
        return False


def binary_paths_note(prompt: str) -> str:
    """Add the paths of the binary files a prompt names, with their sizes.

    The contents of a binary file never reach the model, so a prompt such as
    "what is in blood.jpg?" would otherwise leave it guessing which file is
    meant. The path and the size are appended to the message instead, plus a
    hint when one of them is an image the model can ask to see. A name that is
    not a file, or a text file, is left out.

    Args:
        prompt: the prompt as typed or transcribed.

    Returns:
        A note to append to the message, or an empty string when the prompt
        names no binary file.
    """
    noted: list[str] = []
    seeable: bool = False
    for (name,) in dict.fromkeys(_findall(PROMPT_PATH_RE, prompt)):
        target, _ = resolve_read_path(name)
        if target is None or not is_binary(target):
            continue
        try:
            size = target.stat().st_size
        except OSError:
            continue
        noted.append(f"{name} ({size} bytes)")
        seeable = seeable or target.suffix.lower() in IMAGE_MIME_TYPES
    if not noted:
        return ""
    note = BINARY_PATH_NOTE.format(paths=", ".join(noted))
    return f"\n{note} {IMAGE_HINT}" if seeable else f"\n{note}"


def read_file(path: str) -> str:
    """Read a local file on behalf of the model and return its contents.

    The path is resolved inside the READ_ROOTS directories (see
    resolve_read_path). Directories and unreadable files are reported as a
    short sentence the model can report back, a binary file is not read at all
    and only its path and size are sent, and a file bigger than READ_MAX_BYTES
    is sent truncated rather than dropped.

    Args:
        path: the file to read, as the model asked for it.

    Returns:
        The file contents prefixed with line numbers, or a message explaining
        why it could not be read.
    """
    target, reason = resolve_read_path(path)
    if target is None:
        return f"Cannot read {path}: {reason}"
    if is_binary(target):
        return (
            f"{path} is a binary file of {target.stat().st_size} bytes; it was not "
            f"read, only its path {target} is known"
        )
    try:
        with target.open("rb") as handle:
            data = handle.read(READ_MAX_BYTES + 1)
    except OSError as e:
        return f"Cannot read {path}: {e.strerror or e}"
    truncated = len(data) > READ_MAX_BYTES
    text = data[:READ_MAX_BYTES].decode("utf-8", errors="replace")
    lines = text.splitlines()
    numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(lines, 1))
    note = "\n... truncated, file is bigger than READ_MAX_BYTES" if truncated else ""
    return f"Contents of {path} ({len(lines)} lines):\n{numbered}{note}"


def read_prompt_file(argument: str) -> str:
    """Read the file named after FILE_COMMAND to use its contents as the prompt.

    The path is resolved inside the READ_ROOTS directories (see
    resolve_read_path), so the command cannot walk out of them. The content is
    sent as written, without line numbers, so a report, a letter or a code
    sample can be handed to the model as the prompt itself. A binary file or a
    directory is reported and nothing is sent, and a file bigger than
    READ_MAX_BYTES is sent truncated.

    Args:
        argument: the path of the file, taken out of the prompt (see
            take_file_path).

    Returns:
        The file contents to send as the prompt, or an empty string when there
        is nothing to send (the reason is printed).
    """
    path = argument.strip().strip("\"'")
    if not path:
        print(
            f"Usage: {FILE_COMMAND} <path> - insert a file's contents into the prompt"
        )
        return ""
    target, reason = resolve_read_path(path)
    if target is None:
        print(f"Cannot read {path}: {reason}")
        return ""
    if is_binary(target):
        try:
            size = target.stat().st_size
        except OSError:
            size = 0
        print(f"Cannot use {path} as a prompt: it is a binary file of {size} bytes")
        return ""
    try:
        with target.open("rb") as handle:
            data = handle.read(READ_MAX_BYTES + 1)
    except OSError as e:
        print(f"Cannot read {path}: {e.strerror or e}")
        return ""
    text = data[:READ_MAX_BYTES].decode("utf-8", errors="replace")
    if len(data) > READ_MAX_BYTES:
        text += "\n... truncated, file is bigger than READ_MAX_BYTES"
    if not text.strip():
        print(f"Cannot use {path} as a prompt: it is empty")
        return ""
    return text


def take_file_path(rest: str) -> tuple[str, str]:
    """Take the path typed after FILE_COMMAND off the rest of the prompt.

    A path wrapped in quotes may contain spaces, and the prompt goes on after
    the closing quote ('Compare /f "my results.txt" with this'). Without
    quotes the path ends at the first whitespace.

    Args:
        rest: the prompt right after FILE_COMMAND.

    Returns:
        The path and the rest of the prompt after it. The path is empty when
        the command has no argument.
    """
    rest = rest.lstrip()
    if not rest:
        return "", ""
    quote = rest[0]
    if quote in "\"'":
        end = rest.find(quote, 1)
        if end != -1:
            return rest[1:end], rest[end + 1 :]
        return rest[1:], ""
    path = rest.split(None, 1)[0]
    return path, rest[len(path) :]


def reply_output_path(argument: str) -> Path | None:
    """Choose the file the assistant's answers will be written to.

    The path is resolved like the path of FILE_COMMAND (see resolve_read_path),
    so replies can only be written inside READ_ROOTS, the working directory by
    default. An existing binary file is refused: appending text to it would
    only spoil it. A missing file is fine; it is created at the first answer.

    Args:
        argument: the path typed after OUTPUT_COMMAND, possibly quoted.

    Returns:
        The resolved file to append answers to, or None when the command has
        no path or the path cannot be used (the reason is printed).
    """
    path = argument.strip().strip("\"'")
    if not path:
        print(
            f"Usage: {OUTPUT_COMMAND} <path> - write every assistant reply to"
            + f" that file ({OUTPUT_COMMAND} alone stops writing)"
        )
        return None
    target, reason = resolve_read_path(path)
    if target is None:
        print(f"Cannot write replies to {path}: {reason}")
        return None
    if target.exists() and is_binary(target):
        print(f"Cannot write replies to {path}: it is a binary file")
        return None
    if not target.parent.is_dir():
        print(f"Cannot write replies to {path}: no such directory {target.parent}")
        return None
    return target


def append_reply(target: Path, reply: str) -> None:
    """Append one assistant answer to the file named by OUTPUT_COMMAND.

    A blank line goes between answers, so one multi-line answer still reads as
    one block, and a file that already holds something is kept as it is. A
    write that fails is reported but never breaks the dialog: printing and
    speaking the answer go on as usual.

    Args:
        target: the file chosen by reply_output_path().
        reply: the answer just returned by the model.

    Returns:
        None
    """
    try:
        size = target.stat().st_size if target.exists() else 0
        separator = "\n" if size else ""
        with target.open("a", encoding="utf-8") as handle:
            _ = handle.write(f"{separator}{reply}\n")
    except OSError as e:
        print(f"Error: cannot write the reply to {target}: {e.strerror or e}")


def expand_file_commands(line: str) -> str:
    """Replace every FILE_COMMAND in a prompt with the contents of its file.

    FILE_COMMAND may be typed anywhere in the prompt, not only at the start:
    `/f report.txt` alone sends the file as the prompt, while
    `Summarize /f report.txt in one line` sends the question with the report
    inside it, and `Compare /f a.txt with /f b.txt` sends both files. A file
    that cannot be read (outside READ_ROOTS, binary, empty, ...) stops the
    whole prompt from being sent, exactly as when the command is typed alone;
    the reason is printed.

    Args:
        line: the prompt as typed, with zero or more file commands in it.

    Returns:
        The prompt with every file command replaced by its file's contents, or
        an empty string when a file cannot be read or a path is missing (the
        reason is printed).
    """
    parts: list[str] = []
    rest = line
    while True:
        match = FILE_COMMAND_RE.search(rest)
        if match is None:
            parts.append(rest)
            break
        parts.append(rest[: match.start()])
        path, rest = take_file_path(rest[match.end() :])
        contents = read_prompt_file(path)
        if not contents:
            return ""
        parts.append(contents)
    return "".join(parts)


def read_image(path: str) -> str | list[ContentPart]:
    """Attach an image file so the model can look at it.

    The model takes images as base64 data URLs in an `image_url` part of a
    message, which is what this builds: the file is read from inside the
    READ_ROOTS directories (see resolve_read_path) and returned as the content
    parts of the next message. A path outside the roots, a file that is not one
    of the IMAGE_MIME_TYPES formats, or one bigger than IMAGE_MAX_BYTES is
    reported as a short sentence the model can pass on.

    Args:
        path: the image to attach, as the model asked for it.

    Returns:
        The content parts of the next message, with the image attached, or a
        message explaining why it could not be attached.
    """
    target, reason = resolve_read_path(path)
    if target is None:
        return f"Cannot attach {path}: {reason}"
    mime = IMAGE_MIME_TYPES.get(target.suffix.lower())
    if mime is None:
        known = ", ".join(sorted(IMAGE_MIME_TYPES))
        return f"Cannot attach {path}: not an image format ({known} are supported)"
    try:
        size = target.stat().st_size
        if size > IMAGE_MAX_BYTES:
            return (
                f"Cannot attach {path}: it is {size} bytes, at most "
                f"{IMAGE_MAX_BYTES} are attached — tell the user to make it smaller"
            )
        encoded = base64.b64encode(target.read_bytes()).decode("ascii")
    except OSError as e:
        return f"Cannot attach {path}: {e.strerror or e}"
    return [
        {"type": "text", "text": f"Image: {path} ({mime}, {size} bytes)"},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
    ]


def image_note(parts: list[ContentPart]) -> str:
    """Return the text of a message built by read_image, without the image.

    Args:
        parts: the content parts of the message.

    Returns:
        The text of the first text part, or an empty string.
    """
    texts = [part["text"] for part in parts if part["type"] == "text"]
    return texts[0] if texts else ""


def drop_stale_images(messages: list[Message]) -> None:
    """Keep the bytes of the newest IMAGE_HISTORY_KEEP images only.

    An image costs hundreds of kilobytes of base64 in every request made after
    it, so the data of the older ones is dropped and their text note says so:
    the model can ask for such a file again with [IMAGE: path]. A limit of 0
    drops every image as soon as the turn is answered.

    Args:
        messages: the conversation history, edited in place.

    Returns:
        None
    """
    if IMAGE_HISTORY_KEEP <= 0:
        return
    attached = [
        message
        for message in messages
        if isinstance(message["content"], list)
        and any(part["type"] == "image_url" for part in message["content"])
    ]
    for message in attached[:-IMAGE_HISTORY_KEEP]:
        content = message["content"]
        if isinstance(content, list):
            note = image_note(content)
            message["content"] = [{"type": "text", "text": f"{note}\n{IMAGE_DROPPED}"}]


# Tools the model can ask for by writing a tag into its reply: the tag name, the
# pattern that recognizes it, and the function that carries it out. Each returns
# the content of the next message: text for the tools that answer with text,
# content parts for the ones that attach an image.
TOOLS: dict[str, tuple[re.Pattern[str], Callable[[str], str | list[ContentPart]]]] = {
    "DATE": (DATE_RE, current_datetime),
    "WEATHER": (WEATHER_TAG_RE, weather_forecast),
    "SEARCH": (SEARCH_RE, search_web),
    "READ": (READ_RE, read_file),
    "IMAGE": (IMAGE_RE, read_image),
}


def chat(messages: list[Message], session_id: str) -> str:
    """Send a chat request to Ollama and return the model's response.

    The request is also written to LAST_PROMPT_FILE, so the prompt behind the
    answer can be read afterwards.

    Args:
        messages: list of message dicts with "role" ("system" | "user" | "assistant")
                  and "content" keys.
        session_id: unique session identifier for the conversation.

    Returns:
        The model's response content.

    Raises:
        URLError, KeyError, or json.JSONDecodeError if the request fails.
    """
    request: ChatRequest = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "session_id": session_id,
    }
    save_last_prompt(request)
    payload = json.dumps(request).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    return _reply_text(_fetch_json(req, OLLAMA_TIMEOUT))


def without_media_data(content: Content) -> Content:
    """Copy a message content with the payload of its media parts taken out.

    An image or a recording is a long base64 string that would make the saved
    prompt unreadable and huge, so each media part keeps its type and a
    placeholder. The text parts are left as they are.

    Args:
        content: the content of a message, text or a list of parts.

    Returns:
        The same content with the media payloads replaced, the very same
        object when it is plain text.
    """
    if not isinstance(content, list):
        return content
    parts: list[ContentPart] = []
    for part in content:
        if part["type"] == "image_url":
            parts.append(
                {"type": "image_url", "image_url": {"url": f"data:...{MEDIA_LOGGED}"}}
            )
        elif part["type"] == "input_audio":
            parts.append(
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": MEDIA_LOGGED,
                        "format": part["input_audio"]["format"],
                    },
                }
            )
        else:
            parts.append(part)
    return parts


# The saved prompt is one file, so writes are serialized: a server answering
# several requests at a time must not interleave them into a broken JSON.
LAST_PROMPT_LOCK = threading.Lock()


def save_last_prompt(request: ChatRequest) -> None:
    """Write the request sent to the model to LAST_PROMPT_FILE.

    The file is replaced on every request, so it always holds the prompt the
    last answer was made from: the system prompt, the whole history and the
    last user message, as JSON. It is written indented and unescaped, to stay
    readable, and the base64 of an image or a recording is replaced by a
    placeholder, which would otherwise fill the whole file. A file that cannot
    be written is ignored, since keeping the prompt must never break the
    dialog.

    Args:
        request: the request body sent to Ollama.

    Returns:
        None
    """
    logged = {
        **request,
        "messages": [
            {**message, "content": without_media_data(message["content"])}
            for message in request["messages"]
        ],
    }
    with LAST_PROMPT_LOCK:
        try:
            path = Path(LAST_PROMPT_FILE)
            path.parent.mkdir(parents=True, exist_ok=True)
            _ = path.write_text(
                json.dumps(logged, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError:
            pass


def init_input_history() -> None:
    """Enable readline line editing and restore prompts from previous sessions.

    With readline available, Up/Down arrows walk through previously submitted
    prompts. The history is loaded from HISTORY_FILE, so prompts entered in
    earlier runs of the agent are available too, and is limited to
    HISTORY_LIMIT entries.
    """
    if readline is None:
        return
    readline.set_history_length(HISTORY_LIMIT)
    load_input_history()


def load_input_history() -> None:
    """Load prompts from previous sessions into the readline history.

    Reads HISTORY_FILE, keeping only the most recent HISTORY_LIMIT entries.
    A missing or unreadable file is not an error: the agent simply starts
    with an empty history.
    """
    if readline is None:
        return
    try:
        readline.read_history_file(HISTORY_FILE)
    except OSError:
        return
    # Older files may hold more entries than the cap: drop the oldest ones.
    while readline.get_current_history_length() > HISTORY_LIMIT:
        readline.remove_history_item(0)


def save_input_history() -> None:
    """Persist the prompt history for the next session.

    Writes HISTORY_FILE, creating its directory when needed. Failures are
    ignored: losing the history must never break the agent.
    """
    if readline is None:
        return
    try:
        Path(HISTORY_FILE).parent.mkdir(parents=True, exist_ok=True)
        readline.write_history_file(HISTORY_FILE)
    except OSError:
        pass


def read_prompt(prompt: str = "You: ") -> str:
    """Read one line from stdin, recording it in the command history.

    Args:
        prompt: text shown before the input cursor.

    Returns:
        The entered line, or an empty string on EOF (Ctrl+D) or Ctrl+C.
    """
    try:
        line = input(prompt)
    except (EOFError, KeyboardInterrupt):
        print()
        return ""

    remember_prompt(line)
    return line


def remember_prompt(line: str) -> None:
    """Add a submitted prompt to the readline history.

    Blank lines, the quit command and immediate repeats (Up + Enter) are
    skipped, so the history stays free of noise.

    Args:
        line: the prompt to remember, as typed or transcribed.

    Returns:
        None
    """
    if readline is None:
        return
    stripped = line.strip()
    if (
        not stripped
        or stripped == "/q"
        or stripped == HELP_COMMAND
        or stripped == SPEAK_COMMAND
        or OUTPUT_COMMAND_RE.match(stripped)
    ):
        return
    length = readline.get_current_history_length()
    if not length or readline.get_history_item(length) != line:
        readline.add_history(line)


class PauseWatcher:
    """Notice the pause that ends a dictated prompt.

    Whether a block is speech is decided against the room instead of against
    a fixed level: the quietest of the last VOICE_NOISE_BLOCKS blocks is the
    noise the microphone hears, and a block has to be VOICE_NOISE_FACTOR
    times louder than that to count as speech. Room noise — a fan, a hiss, a
    microphone gain turned up — therefore stays silence, and a quiet
    microphone is not made deaf by the threshold. A loud block restarts the
    clock; while nothing but quieter blocks arrive the pause keeps growing,
    and once it reaches VOICE_SILENCE_MS the recording is over, so the
    prompt can be dictated without pressing Enter. The clock itself only
    starts at the first word, and silence before it ends nothing, or a
    quiet room would stop the recording before anything was said. The first
    VOICE_NOISE_BLOCKS blocks only go to measuring the room, since a word
    cannot be told from the room before the room is known.
    """

    def __init__(self) -> None:
        self.levels: deque[float] = deque(maxlen=VOICE_NOISE_BLOCKS)
        self.blocks: int = 0  # blocks seen
        self.spoken: bool = False  # a word was heard, so the pause means one
        self.voice_blocks: int = 0  # blocks up to and including the last word
        self.silent_ms: int = 0  # how long the pause has been going on
        self.threshold: float = VOICE_SPEECH_RMS  # level that counts as speech

    @property
    def noise(self) -> float:
        """What the room itself sounds like, as the recent blocks see it.

        The quietest of the last VOICE_NOISE_BLOCKS blocks, with the very
        quietest fifth ignored: a block that dropped to nothing would
        otherwise pass for a silent room and let the noise look like speech.
        """
        levels = sorted(self.levels)
        return levels[len(levels) // 5] if levels else 0.0

    def _follow(self) -> None:
        """Move the speech bar towards what the room turns out to be."""
        wanted = max(VOICE_SPEECH_RMS, self.noise * VOICE_NOISE_FACTOR)
        if wanted > self.threshold:
            self.threshold = wanted  # louder room: raise the bar at once
        else:
            self.threshold += (wanted - self.threshold) * VOICE_NOISE_FALL

    def add(self, level: float, samples: int) -> None:
        """Account one recorded block of `samples` values at RMS `level`.

        Args:
            level: RMS level of the block, 0.0 to 1.0.
            samples: number of samples in the block.

        Returns:
            None
        """
        self.blocks += 1
        self.levels.append(level)
        # The level is weighed against the bar the previous blocks left
        # behind, so a block cannot pass itself off as the noise it is, and
        # the opening blocks only measure the room: a microphone that comes
        # up with a bang in its first block would otherwise pass for a word
        # and set the level the whole recording is judged against too high
        # to ever hear another one.
        loud = self.blocks > VOICE_NOISE_BLOCKS and level > self.threshold
        if loud:
            self.spoken = True
            self.voice_blocks = self.blocks
            self.silent_ms = 0
        elif self.spoken:
            # The clock only runs once a word has been heard: the silence
            # before the first word belongs to no pause, so it is not counted.
            self.silent_ms += samples * 1000 // VOICE_SAMPLE_RATE
        self._follow()

    @property
    def paused(self) -> bool:
        """True once the speaker has paused long enough to end the prompt."""
        return self.spoken and self.silent_ms >= VOICE_SILENCE_MS


def wait_for_stop(is_done: Callable[[], bool]) -> bool:
    """Block until Enter is pressed or `is_done` turns true.

    The terminal is switched to cbreak mode, so a single keypress is
    delivered without waiting for a newline while Ctrl+C keeps working.
    Stdin is polled instead of read in one blocking go, so the pause of a
    voice prompt can end the wait on its own. Every keypress that comes in
    while the wait is on belongs to the recording: a prompt typed ahead of
    it is swallowed rather than answered after the recording. When terminal
    control is unavailable the call falls back to reading a whole line, and
    only Enter stops the wait.

    Args:
        is_done: called between keypresses; when it turns true the wait
                 ends even if nothing was typed.

    Returns:
        True if Enter (or the end of input) stopped the wait, False if
        `is_done` did.
    """
    if termios is None or tty is None or select is None:
        _ = sys.stdin.readline()
        return True
    fd = sys.stdin.fileno()
    try:
        saved = termios.tcgetattr(fd)
    except (termios.error, OSError, ValueError):  # not a terminal (piped input)
        _ = sys.stdin.readline()
        return True
    try:
        _ = tty.setcbreak(fd)
        while True:
            if is_done():
                # A keypress that raced with the pause belongs to the
                # recording, not to the prompt that comes after it.
                while select.select([fd], [], [], 0)[0]:
                    if os.read(fd, 1) in (b"", b"\r", b"\n"):
                        break
                return False
            if select.select([fd], [], [], VOICE_POLL_S)[0]:
                # Straight from the terminal, never through sys.stdin: the
                # buffered reader takes every byte that is waiting at once,
                # and select then reports nothing while the rest of what was
                # typed sits unread in the buffer, so the wait would never end.
                char = os.read(fd, 1)
                if char in (b"", b"\r", b"\n"):  # Enter, or end of input
                    return True
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def record_voice() -> AudioSamples:
    """Record mono 16 kHz audio from the default microphone.

    Recording ends on Enter or on a pause of VOICE_SILENCE_MS, whichever
    comes first, and the silence of the closing pause is left out of the
    samples. A recording without a word in it is not returned at all.

    Returns:
        A numpy float32 array with the recorded samples, empty if nothing
        was captured.

    Raises:
        ImportError: if sounddevice is not installed.
        OSError: if the microphone cannot be opened.
    """
    import numpy as np

    sd = _sound_device()
    blocks: list[AudioSamples] = []
    watcher = PauseWatcher()

    def callback(
        indata: AudioSamples, frames: int, time_info: object, status: object
    ) -> None:
        _ = frames, time_info, status
        # A raw stream hands out a buffer over memory that PortAudio reuses
        # for the next block, so the samples have to be copied out.
        block: AudioSamples = np.frombuffer(indata, dtype="float32").copy()
        blocks.append(block)
        watcher.add(math.sqrt(float(np.mean(block * block))), len(block))

    block_size = int(VOICE_SAMPLE_RATE * VOICE_BLOCK_MS / 1000)
    try:
        with sd.RawInputStream(
            samplerate=VOICE_SAMPLE_RATE,
            blocksize=block_size,
            dtype="float32",
            channels=1,
            callback=callback,
        ):
            print(
                "Recording... press Enter to stop, a"
                + f" {VOICE_SILENCE_MS // 1000}s pause ends it, Ctrl+C to cancel",
                flush=True,
            )
            by_enter = wait_for_stop(lambda: watcher.paused)
    except sd.PortAudioError as e:
        raise OSError(f"cannot open microphone: {e}") from e

    if not blocks:
        return np.empty(0, dtype="float32")
    if not by_enter:
        print("Heard a pause, ending the prompt.", flush=True)
    if not watcher.spoken:
        # Nothing was said, so the pause could never have been noticed. The
        # room is not sent to the model either: it would only come back as a
        # word guessed out of the noise. The levels involved are printed
        # instead, to make a threshold easy to tune.
        print(
            f"Nothing said over the noise: {watcher.noise:.4f} is the noise,"
            + f" {watcher.threshold:.4f} is what counts as speech.",
            flush=True,
        )
        return np.empty(0, dtype="float32")
    # Whatever came after the last word is silence, so it is not sent.
    return np.concatenate(blocks[: watcher.voice_blocks])


def encode_wav(audio: AudioSamples) -> bytes:
    """Wrap recorded samples into a WAV file held in memory.

    The microphone hands out float samples, while the model wants a WAV
    container, so the samples are scaled to signed 16-bit PCM and written
    into a 44-byte header. A quiet recording is first turned up to
    VOICE_PEAK, since the model transcribes a whisper badly.

    Args:
        audio: mono float32 samples at VOICE_SAMPLE_RATE, as returned by
               record_voice().

    Returns:
        The recording as a WAV file, ready to be sent to the model.

    Raises:
        ImportError: if numpy is not installed.
    """
    import numpy as np

    pcm = np.clip(audio, -1.0, 1.0)
    peak = cast(float, np.max(np.abs(pcm))) if pcm.size else 0.0
    if 0.0 < peak < VOICE_PEAK:
        pcm = np.clip(pcm * min(VOICE_PEAK / peak, VOICE_MAX_GAIN), -1.0, 1.0)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(VOICE_SAMPLE_RATE)
        wav.writeframes((pcm * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


def decode_wav(data: bytes) -> AudioSamples:
    """Decode a mono 16-bit WAV file into float32 samples.

    The recordings of the Android app are mono, signed 16-bit PCM at
    VOICE_SAMPLE_RATE, so they can be fed to transcribe_voice() exactly like
    the recordings of the CLI.

    Args:
        data: the WAV file bytes.

    Returns:
        float32 samples at VOICE_SAMPLE_RATE.

    Raises:
        ValueError: if the WAV is not a mono 16-bit recording at
        VOICE_SAMPLE_RATE, which the model cannot transcribe reliably.
    """
    import numpy as np

    with wave.open(io.BytesIO(data), "rb") as wav:
        if wav.getnchannels() != 1:
            raise ValueError("the recording must be mono")
        if wav.getsampwidth() != 2:
            raise ValueError("the recording must be 16-bit PCM")
        if wav.getframerate() != VOICE_SAMPLE_RATE:
            raise ValueError(f"the recording must be at {VOICE_SAMPLE_RATE} Hz")
        pcm = wav.readframes(wav.getnframes())
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def transcribe_voice(audio: AudioSamples) -> str:
    """Let the model transcribe the recording, by sending it the WAV itself.

    The audio is attached to a single request as an `input_audio` block, so
    no local speech recognition is involved. The reply of that request is
    the transcript, which then takes the place of the recording in the
    conversation history.

    Args:
        audio: mono float32 samples at VOICE_SAMPLE_RATE, as returned by
               record_voice().

    Returns:
        The recognized text, stripped of surrounding whitespace.

    Raises:
        URLError, KeyError, or json.JSONDecodeError if the request fails.
    """
    encoded = base64.b64encode(encode_wav(audio)).decode("ascii")
    payload = json.dumps(
        {
            "model": MODEL,
            "stream": False,
            "reasoning_effort": "none",
            "options": {"temperature": 0},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": TRANSCRIBE_PROMPT},
                        {
                            "type": "input_audio",
                            "input_audio": {"data": encoded, "format": "wav"},
                        },
                    ],
                }
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    return _reply_text(_fetch_json(req, OLLAMA_TIMEOUT)).strip()


def voice_prompt() -> str:
    """Record a prompt by voice and return its transcription.

    Handles a missing microphone, missing packages, a model that cannot be
    reached and Ctrl+C, reporting them to the user instead of raising, so
    the dialog can continue.

    Returns:
        The transcribed prompt, or an empty string if nothing was captured.
    """
    try:
        audio = record_voice()
        seconds = len(audio) / VOICE_SAMPLE_RATE
        if not seconds:
            print("Nothing recorded.", flush=True)
            return ""
        print(f"Recorded {seconds:.1f}s, transcribing with the model...", flush=True)
        text = transcribe_voice(audio)
    except ImportError as e:
        print(f"Error: {VOICE_HINT} (missing: {e.name})")
        return ""
    except KeyboardInterrupt:
        print("\nRecording cancelled.")
        return ""
    except (OSError, RuntimeError, ValueError) as e:
        print(f"Error: voice input failed ({e})")
        return ""

    if not text:
        print("Nothing recognized, try again.", flush=True)
        return ""
    print(f"You (voice): {text}")
    remember_prompt(text)
    return text


def detect_language(text: str) -> str:
    """Guess the language of a reply from the script it is written in.

    Russian is spoken with a Russian voice, everything else with the English
    one. A reply that mixes both is named after the script it mostly uses, so
    a Russian answer with a couple of English words still gets a Russian voice.

    Args:
        text: the raw assistant reply.

    Returns:
        "ru" for mostly Cyrillic text, "en" otherwise.
    """
    if len(CYRILLIC_RE.findall(text)) > len(LATIN_RE.findall(text)):
        return "ru"
    return "en"


def speakable_text(text: str, link_word: str = "link") -> str:
    """Turn an assistant reply into plain text a TTS voice can read out.

    Code blocks are dropped and raw URLs are replaced by link_word, since a
    voice reading them aloud is noise; inline markup is stripped and the
    result is whitespace-collapsed and capped at TTS_MAX_CHARS, cutting on a
    word boundary.

    Args:
        text: the raw assistant reply.
        link_word: what to say instead of a URL, in the spoken language.

    Returns:
        The speakable part of the reply, possibly an empty string.
    """
    text = CODE_BLOCK_RE.sub(" ", text)
    text = MARKDOWN_LINK_RE.sub(r"\1", text)
    text = URL_RE.sub(f" {link_word} ", text)
    text = text.replace("`", " ")
    text = MARKUP_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > TTS_MAX_CHARS:
        text = text[:TTS_MAX_CHARS].rsplit(" ", 1)[0] + ", and more."
    return text


@functools.cache
def load_piper(voice: str) -> PiperVoice:
    """Load a Piper TTS voice, reusing it on later calls.

    The voice (an ONNX model plus its config) is downloaded to TTS_DIR on the
    first call and cached on disk, so following calls (and later sessions)
    work without internet access. Voices are cached one by one, so only the
    languages actually spoken are downloaded.

    Args:
        voice: Piper voice name, e.g. PIPER_VOICE_EN.

    Returns:
        A piper.PiperVoice instance.

    Raises:
        ImportError: if piper-tts is not installed.
        OSError: if the voice cannot be downloaded.
    """
    from piper import PiperVoice
    from piper.download_voices import download_voice

    voice_dir = Path(TTS_DIR)
    voice_dir.mkdir(parents=True, exist_ok=True)
    model_path = voice_dir / f"{voice}.onnx"
    config_path = voice_dir / f"{voice}.onnx.json"
    if not (model_path.exists() and config_path.exists()):
        print(f"Downloading voice {voice} (once, ~60 MB)...", flush=True)
        download_voice(voice, voice_dir)
    return PiperVoice.load(
        model_path,
        config_path=config_path,
        use_cuda=PIPER_USE_CUDA,
        download_dir=voice_dir,
    )


def speak(text: str) -> None:
    """Read the reply out loud with Piper, in the language it is written in.

    The voice matching the reply's script is used and loaded on first use.
    Playback blocks until it finishes, so the next prompt appears only when the
    voice is done. Ctrl+C stops the audio and propagates, so the caller can go
    back to the prompt and keep the dialog going.

    Args:
        text: the assistant reply; only its speakable part is rendered.

    Returns:
        None

    Raises:
        ImportError: if piper-tts or sounddevice is not installed.
        OSError, RuntimeError, ValueError: if synthesis or playback fails.
    """
    language = detect_language(text)
    spoken = speakable_text(text, TTS_LINK_WORDS[language])
    if not spoken:
        return
    sd = _sound_device()
    chunks = list(load_piper(TTS_VOICES[language]).synthesize(spoken))
    if not chunks:
        return
    try:
        for chunk in chunks:
            audio = cast("AudioSamples", chunk.audio_float_array)
            sd.play(audio, chunk.sample_rate)
            _ = sd.wait()
    finally:
        sd.stop()


def enable_voice_output() -> bool:
    """Turn spoken replies on and preload the default voice.

    Only the default language is loaded, so enabling is quick; a voice for
    another language is downloaded and loaded the first time it is needed.

    Returns:
        True if voice output is ready to use, False if it could not be enabled
        (the reason is printed).
    """
    try:
        _ = _sound_device()  # verify playback is possible
        _ = load_piper(PIPER_VOICE_EN)
    except ImportError as e:
        print(f"Error: {TTS_HINT} (missing: {e.name})")
        return False
    except (OSError, RuntimeError, ValueError) as e:
        print(f"Error: cannot enable voice output ({e})")
        return False
    print(
        f"Voice output on — {PIPER_VOICE_EN} / {PIPER_VOICE_RU}, "
        + f"picked per reply. Type {SPEAK_COMMAND} again to mute."
    )
    return True


def ask_model(
    messages: list[Message], session_id: str, errors: list[str] | None = None
) -> str | None:
    """Send the history to the model and report the usual failures.

    Args:
        messages: the conversation history, sent as is.
        session_id: unique session identifier for the conversation.
        errors: when given, the reason of a failure is appended to it, for a
                caller that shows the failure somewhere else than the terminal
                (the web server sends it back as the HTTP error).

    Returns:
        The model's reply, or None if the model could not be reached or
        answered something unexpected (the reason is printed).
    """
    message: str = ""
    try:
        return chat(messages, session_id)
    except urllib.error.URLError as e:
        message = f"cannot reach Ollama ({e.reason})"
    except (KeyError, json.JSONDecodeError) as e:
        message = f"unexpected response from Ollama ({e})"
    print(f"Error: {message}")
    if errors is not None:
        errors.append(message)
    return None


def agent_turn(
    messages: list[Message],
    session_id: str,
    errors: list[str] | None = None,
) -> str | None:
    """Answer the last user message, running the tools the model asks for.

    A reply carrying a tool tag such as [SEARCH: query], [READ: path], [DATE]
    or [WEATHER] is not shown as the answer: the tool runs, its result is
    appended to the history and the model is asked again, up to
    MAX_TOOL_ROUNDS times. The reply that carries no tag is the answer, and
    the history is trimmed afterwards.

    Args:
        messages: the conversation history, extended in place.
        session_id: unique session identifier for the conversation.
        errors: when given, the reason of a failure is appended to it (see
                ask_model).

    Returns:
        The answer to show to the user, or None if a request failed (the
        reason is printed and the dialog ends).
    """
    reply = ask_model(messages, session_id, errors)
    if reply is None:
        return None
    messages.append({"role": "assistant", "content": reply})

    for _ in range(MAX_TOOL_ROUNDS):
        call = next(
            (
                (name, tool, match.group(1) or "")
                for name, (pattern, tool) in TOOLS.items()
                if (match := pattern.search(reply))
            ),
            None,
        )
        if call is None:
            break
        _, tool, argument = call
        # The name printed is the tool's own, the one its function carries, so
        # the log says what actually ran rather than which tag asked for it.
        called = f"[{tool.__name__}]" + (f" {argument}" if argument else "")
        print(called, flush=True)
        # A tool answers with text, or with content parts when it attaches an
        # image. Either way a reminder to answer follows, since a small model
        # tends to write another tag instead of answering.
        result = tool(argument)
        if isinstance(result, str):
            result = f"{result}\n\n{ANSWER_FROM_RESULT}"
        else:
            reminder: ContentPart = {"type": "text", "text": ANSWER_FROM_RESULT}
            result = [*result, reminder]
        messages.append({"role": "user", "content": result})
        reply = ask_model(messages, session_id, errors)
        if reply is None:
            return None
        messages.append({"role": "assistant", "content": reply})

    # Enforce history limit by dropping oldest messages after index 1
    if len(messages) > HISTORY_LIMIT:
        del messages[1 : len(messages) - (HISTORY_LIMIT - 1)]
    drop_stale_images(messages)

    return reply


def main() -> None:
    """Main entry point for the interactive CLI agent.

    Runs an infinite loop prompting for user input, sending the full conversation
    history to Ollama, and displaying the assistant's response.

    The loop exits on:
      - empty prompt (just press Enter)
      - /q command
      - Ctrl+C

    Ctrl+C pressed while a reply is being read out loud is different: it stops
    the audio, prints "Voice stopped." and shows the prompt again.

    Up/Down arrows recall previously entered commands, including prompts from
    earlier sessions, when readline is available. Typing /v instead of a prompt
    records it from the microphone, has the model transcribe the recording and
    sends the transcript as the prompt. Typing /f <path> puts the contents of
    that file into the prompt where the command is, so the file can be the
    whole prompt or a part of it. Typing /o <path> appends every answer that
    follows to that file, inside the read roots, until /o is typed alone.
    Spoken replies are on
    from the start: every answer is read out loud with Piper in addition to
    being printed, and typing /s mutes and unmutes them. Typing /e sends
    TRANSLATE_PROMPT to the model, which then answers the English prompts to
    follow in Russian; /r sends TRANSLATE_PROMPT_RU, for Russian prompts
    answered in English. The answer language is the last line of the system
    prompt, which the command rewrites, so the translate prompt and the system
    prompt never name two languages.

    Args:
        None

    Returns:
        None
    """
    session_id = uuid.uuid4().hex
    init_input_history()
    # Initialize conversation with system prompt and at least one dummy message
    # to ensure context is available on first user input
    messages: list[Message] = [
        {"role": "system", "content": system_prompt()},
    ]
    output_file: Path | None = None  # /o names the file replies are appended to
    print(f"AI agent — using model: {MODEL}")
    print(f"Type {VOICE_COMMAND} to speak your prompt, or {HELP_COMMAND} for help.")
    print("Press Enter with an empty prompt to exit.\n")
    # Spoken replies start on unless SPEAK_DEFAULT says otherwise; /s mutes
    # and unmutes them, so a missing voice package only mutes the dialog
    speak_replies = enable_voice_output() if SPEAK_DEFAULT else False

    try:
        while True:
            line = read_prompt()

            # Exit conditions: empty input or /q command
            if not line or line.strip() == "/q":
                break

            # Language command: send its prompt in place of the command, so the
            # model is told which language the prompts to follow are written
            # in, and name the language the answers are written in, so the two
            # instructions agree instead of fighting each other
            stripped = line.strip()
            if stripped == TRANSLATE_COMMAND:
                line = TRANSLATE_PROMPT
                set_reply_language(messages, DEFAULT_REPLY_LANGUAGE)
            elif stripped == TRANSLATE_COMMAND_RU:
                line = TRANSLATE_PROMPT_RU
                set_reply_language(messages, REPLY_LANGUAGE_EN)

            # Help: show available commands
            if stripped == HELP_COMMAND:
                print(HELP_TEXT)
                continue

            # Voice output toggle: speak every reply, or mute again
            if stripped == SPEAK_COMMAND:
                if speak_replies:
                    speak_replies = False
                    print("Voice output off.\n")
                else:
                    speak_replies = enable_voice_output()
                    print()
                continue

            # Reply output: /o <path> appends every answer from now on to the
            # named file, inside READ_ROOTS. /o alone stops writing, and a
            # path that cannot be used leaves the previous file in place.
            output_match = OUTPUT_COMMAND_RE.match(stripped)
            if output_match is not None:
                argument, _ = take_file_path(output_match.group(1) or "")
                target = reply_output_path(argument)
                if target is not None:
                    output_file = target
                    print(f"Writing replies to {target}.\n")
                elif not argument:
                    output_file = None
                    print("Writing replies to a file off.\n")
                else:
                    print()
                continue

            # File prompts: put the contents of every file named after /f into
            # the prompt, so a whole report can be sent, or a question can be
            # asked about it, or several files can be compared at once
            if FILE_COMMAND_RE.search(line):
                line = expand_file_commands(line)
                if not line:
                    continue

            # Voice prompt: replace the typed command with its transcription
            if stripped == VOICE_COMMAND:
                line = voice_prompt()
                if not line:
                    continue

            # Add user message to conversation history, telling the model which
            # of the files it names are binary, since they are not read.
            messages.append({"role": "user", "content": line + binary_paths_note(line)})

            print("Thinking...", flush=True)

            # Answer, running whatever tools the model asks for on the way
            reply = agent_turn(messages, session_id)
            if reply is None:
                break

            # Debug: print full message history (uncomment to inspect)
            # print(messages)

            print(f"Assistant: {reply}\n")

            # Keep the answer in a file when /o named one; printing comes
            # first, and a failed write must not interrupt the dialog.
            if output_file is not None:
                append_reply(output_file, reply)

            # Read the reply out loud when voice output is on; a TTS problem is
            # reported and mutes the voice, but never breaks the dialog, and
            # Ctrl+C only cuts the speech short.
            if speak_replies:
                try:
                    speak(reply)
                except ImportError as e:
                    print(f"Error: {TTS_HINT} (missing: {e.name})")
                    speak_replies = False
                except KeyboardInterrupt:
                    # Ctrl+C cuts the speech short; the audio is already
                    # stopped by speak() and the dialog goes on
                    print("Voice stopped.")
                except (OSError, RuntimeError, ValueError) as e:
                    print(f"Error: voice output failed ({e})")
                    speak_replies = False
    finally:
        save_input_history()
        print("Bye!")


# Web server mode (`--serve`): the same agent over HTTP. A conversation is
# kept per session id, so a client that sends the id back keeps its history;
# a request without one gets a conversation of its own.


class Conversation:
    """One client's dialog with the model: its history, guarded by a lock."""

    def __init__(self) -> None:
        self.session_id: str = uuid.uuid4().hex
        self.messages: list[Message] = [
            {"role": "system", "content": system_prompt()}
        ]
        # Held for a whole turn, so two requests of one session never run
        # against the same history at once.
        self.lock: threading.Lock = threading.Lock()

    def ask(self, content: Content) -> tuple[str | None, str | None]:
        """Answer one prompt with this conversation's history.

        Args:
            content: the user message, plain text or content parts.

        Returns:
            (reply, error): the answer, or None and the reason of the failure.
            A prompt that got no answer is taken back, so the history keeps
            only turns that were answered.
        """
        with self.lock:
            before = len(self.messages)
            self.messages.append({"role": "user", "content": content})
            errors: list[str] = []
            reply = agent_turn(self.messages, self.session_id, errors)
            if reply is None:
                del self.messages[before:]
                return None, (errors[0] if errors else "the model did not answer")
            return reply, None


# The conversations of a running server. CONVERSATIONS_LOCK guards the dict,
# its order and the taking of a conversation lock; it is never held while a
# turn is running.
CONVERSATIONS: dict[str, Conversation] = {}
CONVERSATIONS_LOCK = threading.Lock()


def conversation(session_id: str | None) -> Conversation:
    """Find the conversation of a session, or start a new one.

    Args:
        session_id: the session the client asks to continue, None for a new
                    conversation — and also for an id that has been forgotten.

    Returns:
        The conversation to ask, its lock still free for the caller.
    """
    with CONVERSATIONS_LOCK:
        conv = CONVERSATIONS.get(session_id) if session_id else None
        if conv is None:
            conv = Conversation()
            CONVERSATIONS[conv.session_id] = conv
            while len(CONVERSATIONS) > SESSION_LIMIT:
                if not drop_oldest_conversation():
                    break  # every conversation is answering: keep them all
        else:
            # A plain dict keeps insertion order, so putting the conversation
            # back marks it as the most recently used one.
            CONVERSATIONS[conv.session_id] = CONVERSATIONS.pop(conv.session_id)
    return conv


def drop_oldest_conversation() -> bool:
    """Forget the least recently used conversation that is not answering now.

    One in the middle of a turn is skipped, since its client is waiting for
    the reply. Called with CONVERSATIONS_LOCK held, which is also what makes
    taking a conversation lock here safe: no other thread can pick it up.

    Returns:
        True when a conversation was dropped, False when all are busy.
    """
    for session_id, old in list(CONVERSATIONS.items()):
        if old.lock.acquire(blocking=False):
            _ = CONVERSATIONS.pop(session_id, None)
            old.lock.release()
            return True
    return False


def parse_request(
    body: bytes, media_type: str, session_header: str | None = None
) -> tuple[Content | None, str | None, str | None]:
    """Take the prompt and the session out of a request body.

    Args:
        body: the request body.
        media_type: the media type of the body, without its parameters.
        session_header: the session id sent as X-Session-Id, used when the
                        body does not name one.

    Returns:
        (content, session_id, error): the user message — plain text, or
        content parts — the session to continue (None starts a new one), and
        the reason the request cannot be answered (the first two are None
        then).
    """
    session = session_header
    if media_type == "application/json":
        try:
            decoded = cast(object, json.loads(body.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            return None, None, f"invalid JSON body ({e})"
        if not isinstance(decoded, dict):
            return None, None, "the JSON body must be an object"
        data = cast("dict[str, object]", decoded)
        if "session" in data:
            if not isinstance(data["session"], str):
                return None, None, '"session" must be a string'
            session = data["session"]
        if isinstance(data.get("prompt"), str):
            prompt = cast(str, data["prompt"])
            # The model is told which of the named files are binary, the same
            # way the CLI tells it, since their contents are not sent.
            content: Content = prompt + binary_paths_note(prompt)
        elif isinstance(data.get("content"), list):
            content = cast("Content", data["content"])
        else:
            return None, None, 'the body needs "prompt" (text) or "content" (parts)'
    else:
        content = body.decode("utf-8", errors="replace")

    if isinstance(content, str) and not content.strip():
        return None, session, "the prompt is empty"
    return content, session, None


USAGE_TEXT: str = """AI agent over HTTP.

POST /chat with a prompt and get the reply back as JSON:
  curl -s http://127.0.0.1:8765/chat -d "hello"
  curl -s http://127.0.0.1:8765/chat -H 'Content-Type: application/json' \\
       -d '{"prompt": "hello"}'

The body is plain text, or JSON with "prompt" (text) or "content" (content
parts, as the model API takes them). The answer is {"reply": ..., "session":
"..."}: send the session back to keep the conversation, or leave it out to
start a new one. With a plain text body the session can be sent as the
X-Session-Id header instead.

POST /transcribe with a raw WAV file (16 kHz, mono, 16-bit PCM) and get the
spoken text back as {"text": ...}:
  curl -s http://127.0.0.1:8765/transcribe -H 'Content-Type: audio/wav' \\
       --data-binary @recording.wav

GET /health tells whether the server is up. GET / is this text.
"""


class AgentHandler(http.server.BaseHTTPRequestHandler):
    """Answers HTTP requests with the reply of the model.

    A turn runs the tools the model asks for just like the CLI does, and the
    tool calls it prints are the log of the running server. Voice output is
    off: nobody is at the terminal to hear it or to stop it with Ctrl+C.
    """

    def do_GET(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if path == "/":
            self._send_text(200, USAGE_TEXT)
        elif path == "/health":
            self._send_json(200, {"status": "ok", "model": MODEL})
        else:
            self._send_json(404, {"error": "unknown path"})

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if path == "/transcribe":
            self._handle_transcribe()
            return
        if path not in ("/", "/chat"):
            self._send_json(404, {"error": "unknown path, POST the prompt to /chat"})
            return

        body, error, status = self._read_body()
        if error is not None:
            self._send_json(status, {"error": error})
            return

        media_type = (
            (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        )
        content, session_id, error = parse_request(
            body, media_type, self.headers.get("X-Session-Id")
        )
        if error is not None:
            self._send_json(400, {"error": error})
            return
        if content is None:  # only an invalid request gets here without content
            self._send_json(400, {"error": "the prompt is empty"})
            return

        conv = conversation(session_id)
        reply, error = conv.ask(content)
        if reply is None:
            self._send_json(502, {"error": error or "the model did not answer"})
            return
        self._send_json(200, {"reply": reply, "session": conv.session_id})

    def _handle_transcribe(self) -> None:
        """Transcribe a WAV file in the body and answer with its text.

        The body is a raw WAV file, mono 16-bit PCM at VOICE_SAMPLE_RATE,
        as the Android app records it. The model transcribes the recording
        itself, the same way /v does in the CLI.
        """
        body, error, status = self._read_body()
        if error is not None:
            self._send_json(status, {"error": error})
            return
        try:
            audio = decode_wav(body)
        except (ValueError, wave.Error) as e:
            self._send_json(400, {"error": str(e)})
            return
        if audio.size == 0:
            self._send_json(400, {"error": "the recording is empty"})
            return
        try:
            text = transcribe_voice(audio)
        except Exception as e:
            self._send_json(502, {"error": f"transcription failed ({e})"})
            return
        if not text:
            self._send_json(502, {"error": "the recording was not heard"})
            return
        self._send_json(200, {"text": text})

    def _read_body(self) -> tuple[bytes, str | None, int]:
        """Read the request body, refusing one that is missing or too big.

        Returns:
            (body, error, status): the body, and the reason and status to
            answer with when there is no body to read.
        """
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return b"", "invalid Content-Length", 400
        if length <= 0:
            return b"", "the request has no body", 400
        if length > REQUEST_MAX_BYTES:
            return b"", f"a body of {length} bytes is too big", 413
        return self.rfile.read(length), None, 200

    def _send_json(self, status: int, payload: JsonObject) -> None:
        """Answer with a JSON body."""
        self._send(status, json.dumps(payload, ensure_ascii=False), "application/json")

    def _send_text(self, status: int, text: str) -> None:
        """Answer with a plain text body."""
        self._send(status, text, "text/plain")

    def _send(self, status: int, text: str, media_type: str) -> None:
        """Answer with a body of the given media type."""
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", f"{media_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        _ = self.wfile.write(body)


def serve(host: str = SERVER_HOST, port: int = SERVER_PORT) -> None:
    """Run the agent as a web server, answering prompts over HTTP.

    Args:
        host: address to listen on, SERVER_HOST by default.
        port: port to listen on, SERVER_PORT by default; 0 picks a free one.

    Returns:
        None
    """
    try:
        server = http.server.ThreadingHTTPServer((host, port), AgentHandler)
    except OSError as e:
        print(f"Error: cannot listen on {host}:{port} ({e})")
        return
    server.daemon_threads = True
    served_host, served_port = server.server_address[0], server.server_address[1]
    print(f"AI agent — using model: {MODEL}")
    print(f"Serving on http://{served_host}:{served_port}/chat — Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
        print("Bye!")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line: the default run is the interactive CLI.

    Args:
        argv: the arguments to parse, sys.argv[1:] by default.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        prog="agent.py",
        description="An AI agent in the terminal, or the same one over HTTP.",
    )
    _ = parser.add_argument(
        "--serve",
        action="store_true",
        help="answer prompts sent in HTTP requests instead of at the terminal",
    )
    _ = parser.add_argument(
        "--host",
        default=SERVER_HOST,
        help=f"address to listen on with --serve (default: {SERVER_HOST})",
    )
    _ = parser.add_argument(
        "--port",
        type=int,
        default=SERVER_PORT,
        help=f"port to listen on with --serve (default: {SERVER_PORT})",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    serve_flag = cast(bool, args.serve)
    host = cast(str, args.host)
    port = cast(int, args.port)
    if serve_flag:
        serve(host, port)
    else:
        main()
