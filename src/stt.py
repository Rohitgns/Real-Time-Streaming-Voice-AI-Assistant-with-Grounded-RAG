from __future__ import annotations

import os
import re
from pathlib import Path
from openai import OpenAI
from src.config import settings

# Common Whisper hallucinations on silence / background hiss
HALLUCINATION_PHRASES = {
    "thank you",
    "thank you for watching",
    "thanks for watching",
    "you",
    "bye",
    "subtitles by",
    "amara.org",
}

def _is_hallucination(text: str) -> bool:
    cleaned = re.sub(r"[^a-z0-9\s]", "", (text or "").lower()).strip()
    if not cleaned:
        return True
    if cleaned in HALLUCINATION_PHRASES:
        return True
    return len(cleaned) <= 2

def _get_groq_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or getattr(settings, "LLM_API_KEY", "")
    if not api_key:
        raise ValueError("LLM_API_KEY is missing from environment / config.")
    return OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )

def transcribe_audio(audio_filepath: str, domain_hint: str = "") -> str:
    if not audio_filepath or not Path(audio_filepath).exists():
        return ""

    # Skip tiny/empty recordings (< 4 KB usually means no real speech)
    if Path(audio_filepath).stat().st_size < 4096:
        return ""

    client = _get_groq_client()
    with open(audio_filepath, "rb") as audio_file:
        resp = client.audio.transcriptions.create(
            model="whisper-large-v3-turbo",
            file=audio_file,
            prompt=domain_hint.strip() or None,
            response_format="text",
            temperature=0.0,
        )

    text = (resp if isinstance(resp, str) else getattr(resp, "text", "")).strip()
    if _is_hallucination(text):
        return ""
    return text