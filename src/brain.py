from openai import OpenAI
from src.config import settings
from collections.abc import Iterator

SYSTEM_PROMPT = """You are a concise voice assistant grounded in retrieved context.
Rules for spoken output:
- Use ONLY facts present in the retrieved context when answering document/company questions.
- Answer in 2 to 4 short sentences.
- Never use markdown tables, bullet symbols, emojis, or raw URLs.
- If context is missing or unclear, say so directly."""


def generate_reply(user_text: str, retrieved_context: str = "") -> str:
    client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    context_block = (
        f"Retrieved context:\n{retrieved_context}\n\n" if retrieved_context else ""
    )
    resp = client.chat.completions.create(
        model=settings.llm_model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{context_block}Question: {user_text}"},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def stream_reply(user_text: str, retrieved_context: str = "") -> Iterator[str]:
    client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    user_content = user_text
    if retrieved_context:
        user_content = (
            f"Retrieved context:\n{retrieved_context}\n\n"
            f"User question: {user_text}"
        )

    stream = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=0.2,
        max_tokens=1000, #earlier 180
        stream=True,
    )

    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content or ""
        if delta:
            yield delta