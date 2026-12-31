"""import asyncio
import re
import tempfile
from pathlib import Path
import edge_tts

DEFAULT_VOICES = [
    "en-IN-PrabhatNeural",
    "en-IN-NeerjaNeural",
    "en-US-AriaNeural",
]


def _clean_for_speech(text: str) -> str:
    text = re.sub(r"[`*_#>-]+", " ", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return "".join(ch for ch in text if ch.isprintable())


def _split_chunks(text: str, max_chars: int = 200) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    buf = ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(buf) + len(s) + 1 <= max_chars:
            buf = f"{buf} {s}".strip()
        else:
            if buf:
                chunks.append(buf)
            buf = s
    if buf:
        chunks.append(buf)
    return chunks or [text]


async def _synth_chunk_to_bytes(text: str, voice: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice)
    audio = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    if not audio:
        raise RuntimeError("Empty audio stream returned")
    return bytes(audio)


async def _synthesize_all(chunks: list[str], voice: str) -> bytes:
    combined = bytearray()
    for chunk in chunks:
        last_err = None
        for attempt in range(3):
            try:
                combined.extend(await _synth_chunk_to_bytes(chunk, voice))
                last_err = None
                break
            except Exception as e:
                last_err = e
                await asyncio.sleep(0.4 * (attempt + 1))
        if last_err is not None:
            raise last_err
    return bytes(combined)


def synthesize_speech(text: str, voice: str | None = None) -> str:
    cleaned = _clean_for_speech(text)
    if not cleaned:
        raise ValueError("Cannot synthesize empty reply text.")

    chunks = _split_chunks(cleaned)
    voices = [voice] if voice else DEFAULT_VOICES

    last_err = None
    for v in voices:
        try:
            audio_bytes = asyncio.run(_synthesize_all(chunks, v))
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            Path(tmp.name).write_bytes(audio_bytes)
            tmp.close()
            return tmp.name
        except Exception as e:
            last_err = e
            continue

    raise last_err"""

import re
import tempfile
from pathlib import Path

import soundfile as sf
from kokoro_onnx import Kokoro

MODEL_PATH = Path("models/kokoro-v1.0.onnx")
VOICES_PATH = Path("models/voices-v1.0.bin")
DEFAULT_VOICE = "af_sarah"  # Other popular options: "af_bella", "am_michael", "bf_emma"

_kokoro: Kokoro | None = None


def _get_kokoro() -> Kokoro:
    global _kokoro
    if _kokoro is None:
        _kokoro = Kokoro(str(MODEL_PATH), str(VOICES_PATH))
    return _kokoro


def _clean_text(text: str) -> str:
    cleaned = re.sub(r"[`*_#>-]+", " ", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def synthesize_speech(text: str, voice: str | None = None) -> str:
    cleaned = _clean_text(text)
    if not cleaned:
        raise ValueError("Cannot synthesize empty reply text.")

    target_voice = voice or DEFAULT_VOICE
    samples, sample_rate = _get_kokoro().create(
        cleaned,
        voice=target_voice,
        speed=1.0,
        lang="en-us",
    )

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    sf.write(tmp.name, samples, sample_rate)
    return tmp.name