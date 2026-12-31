import re
import time
from pathlib import Path

from src.brain import stream_reply
from src.rag import KnowledgeBase, format_context  # adjust if your class/fn names differ
from src.tts import _get_kokoro, synthesize_speech

SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")

TEST_QUERIES = [
    ("In-scope (multi-sentence)", "How do library borrowing limits and fines work?"),
    ("In-scope (short)", "Are libraries open on Mondays?"),
    ("In-scope (tea)", "How long can I steep green tea and what water temperature should I use?"),
    ("In-scope (commute)", "How much is the security deposit for a metro smart card?"),
    ("Out-of-scope (abstention)", "What is the baggage fee on domestic flights?"),
]


def run_single_benchmark(kb: KnowledgeBase, query: str) -> dict:
    turn_start = time.perf_counter()

    # 1. RAG
    t0 = time.perf_counter()
    hits = kb.retrieve(query, top_k=3)
    context = format_context(hits)
    rag_ms = (time.perf_counter() - t0) * 1000
    top_score = hits[0]["score"] if hits else 0.0

    # 2. LLM Streaming + First-Sentence TTS
    full_reply = ""
    buffer = ""
    first_tts_ms = 0.0
    total_tts_ms = 0.0
    ttfa_ms = None

    for token in stream_reply(query, retrieved_context=context):
        full_reply += token
        buffer += token

        if ttfa_ms is None:
            match = SENTENCE_END_RE.search(buffer)
            if match:
                split_idx = match.end()
                first_sentence = buffer[:split_idx].strip()
                buffer = buffer[split_idx:]
                if first_sentence:
                    t_tts = time.perf_counter()
                    synthesize_speech(first_sentence)
                    first_tts_ms = (time.perf_counter() - t_tts) * 1000
                    total_tts_ms += first_tts_ms
                    ttfa_ms = (time.perf_counter() - turn_start) * 1000

    # 3. Remaining text TTS
    leftover = buffer.strip()
    if leftover:
        t_tts = time.perf_counter()
        synthesize_speech(leftover)
        rem_tts_ms = (time.perf_counter() - t_tts) * 1000
        total_tts_ms += rem_tts_ms
        if ttfa_ms is None:
            first_tts_ms = rem_tts_ms
            ttfa_ms = (time.perf_counter() - turn_start) * 1000

    total_ms = (time.perf_counter() - turn_start) * 1000
    return {
        "query": query,
        "top_score": top_score,
        "rag_ms": rag_ms,
        "first_tts_ms": first_tts_ms,
        "ttfa_ms": ttfa_ms or total_ms,
        "total_tts_ms": total_tts_ms,
        "total_ms": total_ms,
        "reply_len": len(full_reply.strip()),
    }


def main():
    print("[Benchmark] Pre-warming Kokoro TTS model...")
    _get_kokoro()
    kb = KnowledgeBase()  # adjust if your app initializes KB with a folder path

    rows = []
    for label, query in TEST_QUERIES:
        print(f"[Benchmark] Running: {label}...")
        res = run_single_benchmark(kb, query)
        res["label"] = label
        rows.append(res)

    lines = [
        "# Voice AI RAG — Latency Benchmark (Warm, Local Kokoro-onnx)",
        "",
        "| Case | Top RAG Score | RAG (ms) | First TTS (ms) | TTFA (ms) | Total TTS (ms) | Total (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} | {r['top_score']:.3f} | {r['rag_ms']:.1f} | "
            f"{r['first_tts_ms']:.0f} | {r['ttfa_ms']:.0f} | "
            f"{r['total_tts_ms']:.0f} | {r['total_ms']:.0f} |"
        )

    out_path = Path("benchmarks/results.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(lines))
    print(f"\n[Benchmark] Saved to {out_path}")


if __name__ == "__main__":
    main()