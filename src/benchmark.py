import time
from dataclasses import dataclass


@dataclass
class TurnMetrics:
    stt_ms: float
    rag_ms: float = 0.0
    llm_ms: float = 0.0
    tts_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.stt_ms + self.rag_ms + self.llm_ms + self.tts_ms


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed_ms = (time.perf_counter() - self.start) * 1000.0