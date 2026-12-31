from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

KB_DIR = Path("knowledge_base")
CACHE_DIR = Path("index_cache")


@dataclass
class Chunk:
    source: str
    chunk_id: int
    text: str


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _chunk_text(text: str, chunk_size: int = 600, overlap: int = 120) -> list[str]:
    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks


class KnowledgeBase:
    def __init__(self, kb_dir: Path = KB_DIR, cache_dir: Path = CACHE_DIR) -> None:
        self.kb_dir = kb_dir
        self.cache_dir = cache_dir
        self.chunks: list[Chunk] = []
        self._doc_tf: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}
        self._norms: list[float] = []
        self._fingerprint = ""

    def _compute_fingerprint(self) -> str:
        h = hashlib.sha256()
        if not self.kb_dir.exists():
            return ""
        files = sorted(
            p for p in self.kb_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"}
        )
        for p in files:
            stat = p.stat()
            h.update(f"{p.relative_to(self.kb_dir)}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        return h.hexdigest()

    def build_or_load(self) -> None:
        fp = self._compute_fingerprint()
        if fp == self._fingerprint and self.chunks:
            return

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / f"kb_{fp[:16]}.json"

        if fp and cache_file.exists():
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            self.chunks = [Chunk(**item) for item in payload["chunks"]]
            self._idf = payload["idf"]
            self._finalize_vectors()
            self._fingerprint = fp
            return

        chunks: list[Chunk] = []
        if self.kb_dir.exists():
            files = sorted(
                p for p in self.kb_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"}
            )
            for path in files:
                raw = path.read_text(encoding="utf-8", errors="ignore")
                for idx, piece in enumerate(_chunk_text(raw)):
                    chunks.append(Chunk(source=str(path.name), chunk_id=idx, text=piece))

        self.chunks = chunks
        df: dict[str, int] = {}
        raw_tfs: list[dict[str, int]] = []
        for ch in self.chunks:
            counts: dict[str, int] = {}
            for tok in _tokenize(ch.text):
                counts[tok] = counts.get(tok, 0) + 1
            raw_tfs.append(counts)
            for tok in counts:
                df[tok] = df.get(tok, 0) + 1

        n_docs = max(1, len(self.chunks))
        self._idf = {
            tok: math.log((1 + n_docs) / (1 + count)) + 1.0
            for tok, count in df.items()
        }
        self._raw_tfs = raw_tfs
        self._finalize_vectors()
        self._fingerprint = fp

        if fp:
            cache_file.write_text(
                json.dumps(
                    {
                        "chunks": [c.__dict__ for c in self.chunks],
                        "idf": self._idf,
                    }
                ),
                encoding="utf-8",
            )

    def _finalize_vectors(self) -> None:
        self._doc_tf = []
        self._norms = []
        for ch in self.chunks:
            counts: dict[str, int] = {}
            for tok in _tokenize(ch.text):
                counts[tok] = counts.get(tok, 0) + 1
            length = max(1, sum(counts.values()))
            weights = {
                tok: (cnt / length) * self._idf.get(tok, 1.0)
                for tok, cnt in counts.items()
            }
            norm = math.sqrt(sum(v * v for v in weights.values())) or 1.0
            self._doc_tf.append(weights)
            self._norms.append(norm)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        self.build_or_load()
        if not self.chunks or not query.strip():
            return []

        q_counts: dict[str, int] = {}
        for tok in _tokenize(query):
            q_counts[tok] = q_counts.get(tok, 0) + 1
        q_len = max(1, sum(q_counts.values()))
        q_weights = {
            tok: (cnt / q_len) * self._idf.get(tok, 1.0)
            for tok, cnt in q_counts.items()
        }
        q_norm = math.sqrt(sum(v * v for v in q_weights.values())) or 1.0

        scored: list[tuple[float, int]] = []
        for i, doc_w in enumerate(self._doc_tf):
            dot = sum(w * doc_w.get(tok, 0.0) for tok, w in q_weights.items())
            score = dot / (q_norm * self._norms[i])
            if score > 0:
                scored.append((score, i))

        scored.sort(reverse=True)
        results: list[dict[str, Any]] = []
        for score, idx in scored[:top_k]:
            ch = self.chunks[idx]
            results.append(
                {
                    "source": ch.source,
                    "chunk_id": ch.chunk_id,
                    "score": round(score, 4),
                    "text": ch.text,
                }
            )
        return results


KB = KnowledgeBase()


def format_context(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return ""
    blocks = [
        f"[{h['source']}#chunk{h['chunk_id']} score={h['score']}]\n{h['text']}"
        for h in hits
    ]
    return "\n\n".join(blocks)