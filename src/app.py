import gradio as gr
from src.benchmark import Timer, TurnMetrics
from src.brain import generate_reply
from src.stt import transcribe_audio
from src.tts import synthesize_speech
import time
from src.rag import KB, format_context
import re
from src.brain import stream_reply
from src.tts import _get_kokoro


SENTENCE_END_RE = re.compile(r"([.!?]+)\s+")

def format_sources(hits) -> str:
    if not hits:
        return "No matching sources found."
    lines = []
    for i, hit in enumerate(hits, start=1):
        source = getattr(hit, "source", None) or (hit.get("source") if isinstance(hit, dict) else "unknown")
        score = getattr(hit, "score", None) if not isinstance(hit, dict) else hit.get("score", 0.0)
        text = getattr(hit, "text", None) or (hit.get("text") if isinstance(hit, dict) else "")
        preview = text.replace("\n", " ").strip()[:140]
        score_str = f"{score:.3f}" if isinstance(score, (int, float)) else str(score)
        lines.append(f"[{i}] {source} (score: {score_str})\n    \"{preview}...\"")
    return "\n\n".join(lines)

def voice_turn(audio_filepath: str, domain_hint: str = ""):
    turn_start = time.perf_counter()

    with Timer() as t_stt:
        transcript = transcribe_audio(audio_filepath, domain_hint=domain_hint)

    if not transcript:
        yield (
            "",
            "I didn't catch that. Please try speaking again.",
            None,
            f"STT: {t_stt.elapsed_ms:.0f} ms | Skipped (silence/noise)",
        )
        return

    with Timer() as t_rag:
        hits = KB.retrieve(transcript, top_k=3)
        sources_text = format_sources(hits)
        context = format_context(hits)

    # Show transcript immediately while LLM/TTS start
    yield transcript, "Thinking...", None, sources_text, f"STT: {t_stt.elapsed_ms:.0f} ms | RAG: {t_rag.elapsed_ms:.0f} ms | Generating..."

    full_reply = ""
    buffer = ""
    ttfa_ms: float | None = None
    first_chunk_tts_ms = 0.0
    total_tts_ms = 0.0
    llm_start = time.perf_counter()

    for token in stream_reply(transcript, retrieved_context=context):
        full_reply += token
        buffer += token

        match = SENTENCE_END_RE.search(buffer)
        if match:
            split_idx = match.end()
            sentence = buffer[:split_idx].strip()
            buffer = buffer[split_idx:]

            if sentence:
                with Timer() as t_tts_chunk:
                    audio_path = synthesize_speech(sentence)
                total_tts_ms += t_tts_chunk.elapsed_ms

                if ttfa_ms is None:
                    ttfa_ms = (time.perf_counter() - turn_start) * 1000
                    first_chunk_tts_ms = t_tts_chunk.elapsed_ms

                summary = (
                    f"TTFA: {ttfa_ms:.0f} ms | "
                    f"STT: {t_stt.elapsed_ms:.0f} ms | "
                    f"RAG: {t_rag.elapsed_ms:.0f} ms | "
                    f"TTS (streaming): {total_tts_ms:.0f} ms"
                )
                yield transcript, full_reply.strip(), audio_path, sources_text, summary

    # Flush any remaining text after the stream ends
    leftover = buffer.strip()
    if leftover:
        with Timer() as t_tts_chunk:
            audio_path = synthesize_speech(leftover)
        total_tts_ms += t_tts_chunk.elapsed_ms

        if ttfa_ms is None:
            ttfa_ms = (time.perf_counter() - turn_start) * 1000
            first_chunk_tts_ms = t_tts_chunk.elapsed_ms

        total_ms = (time.perf_counter() - turn_start) * 1000
        summary = (
            f"TTFA: {ttfa_ms:.0f} ms | "
            f"STT: {t_stt.elapsed_ms:.0f} ms | "
            f"RAG: {t_rag.elapsed_ms:.0f} ms | "
            f"First TTS: {first_chunk_tts_ms:.0f} ms | "
            f"Total TTS: {total_tts_ms:.0f} ms | "
            f"Total: {total_ms:.0f} ms"
        )
        yield transcript, full_reply.strip(), audio_path, sources_text, summary

"""def voice_turn(audio_filepath: str | None, domain_hint: str):
    if not audio_filepath:
        return "", "No audio captured.", None, ""

    with Timer() as t_stt:
        transcript = transcribe_audio(audio_filepath, domain_hint=domain_hint)

    if not transcript:
        return "", "I didn't catch that. Please try speaking again.", None, f"STT: {t_stt.elapsed_ms:.0f} ms | Skipped (silence/noise)"

    with Timer() as t_rag:
        hits = KB.retrieve(transcript, top_k=3)
        context = format_context(hits)

    with Timer() as t_llm:
        reply = generate_reply(transcript, retrieved_context=context)

    with Timer() as t_tts:
        reply_audio = synthesize_speech(reply)

    metrics = TurnMetrics(
        stt_ms=t_stt.elapsed_ms,
        rag_ms=t_rag.elapsed_ms,
        llm_ms=t_llm.elapsed_ms,
        tts_ms=t_tts.elapsed_ms,
    )
    summary = (
        f"STT: {metrics.stt_ms:.0f} ms | "
        f"RAG: {metrics.rag_ms:.0f} ms | "
        f"LLM: {metrics.llm_ms:.0f} ms | "
        f"TTS: {metrics.tts_ms:.0f} ms | "
        f"Total: {metrics.total_ms:.0f} ms"
    )
    return transcript, reply, reply_audio, summary
"""

with gr.Blocks(title="Voice AI Assistant - Streaming RAG") as demo:
    gr.Markdown("## Voice AI Assistant — Streaming RAG Demo")
    
    audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Speak")
    submit_btn = gr.Button("Run Pipeline", variant="primary")

    transcript_out = gr.Textbox(label="Transcript")
    reply_out = gr.Textbox(label="Assistant Reply")
    audio_out = gr.Audio(label="Spoken Response", type="filepath", autoplay=True)
    sources_out = gr.Textbox(label="Retrieved Sources (RAG Grounding)", lines=5)
    metrics_out = gr.Textbox(label="Latency Breakdown")

    submit_btn.click(
        fn=voice_turn,
        inputs=[audio_in],
        outputs=[transcript_out, reply_out, audio_out, sources_out, metrics_out],
    )

if __name__ == "__main__":
    print("[Startup] Pre-warming Kokoro TTS model...")
    _get_kokoro()
    print("[Startup] Ready.")
    demo.launch()