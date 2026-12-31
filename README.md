# Real-Time Streaming Voice AI Assistant with Grounded RAG

Local-first voice pipeline combining speech-to-text, TF-IDF retrieval with source observability and abstention, streaming LLM responses, and local ONNX speech synthesis (`kokoro-v1.0.onnx`, `fp32`).

## Architecture

`Audio Input -> Groq Whisper (STT) -> TF-IDF RAG -> Streaming LLM -> Kokoro-ONNX (fp32 TTS) -> Audio Output`

## TTS & Runtime Evaluation Notes

- **Transport stability:** Migrated from network-based `edge-tts` (subject to WebSocket stalls up to ~48 s) to local `kokoro-onnx` for deterministic offline playback and zero per-character TTS cost.
- **CPU quantization check:** Retained `kokoro-v1.0.onnx` (`fp32`) after local CPU benchmarking showed it outperformed `int8` in this setup.

## Latency Benchmark (Warm, Local `kokoro-onnx`)

| Case                      | Top RAG Score | RAG (ms) | First TTS (ms) | TTFA (ms) | Total TTS (ms) | Total (ms) |
| :---                      | :---:         | :---:    | :---:          | :---:     | :---:          | :---: |
| In-scope (multi-sentence) | 0.240         | 3.6      | 6190           | 7046      | 23231          | 24096 |
| In-scope (short)          | 0.190         | 3.2      | 4889           | 5252      | 12691          | 13060 |
| In-scope (tea)            | 0.302         | 3.1      | 3885           | 4550      | 9571           | 10239 |
| In-scope (commute)        | 0.205         | 1.5      | 5622           | 5974      | 9608           | 9962 |
| Out-of-scope (abstention) | 0.247         | 2.7      | 4411           | 4750      | 4411           | 4752 |

> **Retrieval note:** TF-IDF cosine scores are low-to-moderate and overlap between in-scope (`0.190–0.302`) and out-of-scope (`0.247`) queries, so out-of-scope rejection relies on grounding/abstention instructions rather than score thresholding alone.

## Reproduce

```bash
python scripts/benchmark.py