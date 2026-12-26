"""Request totals. Never bill simulated calls or invent missing usage."""
from collections import Counter
from dataclasses import dataclass, field
from math import isfinite


@dataclass
class Metrics:
    counts: Counter = field(default_factory=Counter)
    usage: Counter = field(default_factory=Counter)
    reported: Counter = field(default_factory=Counter)

    def add(self, **values):
        for key, value in values.items():
            if type(value) in (int, float) and isfinite(value) and value >= 0:
                self.usage[key] += value
                self.reported[key] += 1

    def summary(self):
        c = self.counts
        totals = {key: c[key] for key in (
            "agents", "llm", "simulated", "tools", "embeddings", "database",
            "chunks", "cache_hits", "errors",
        )}
        for key in ("input_tokens", "output_tokens", "cost_usd", "embedding_tokens"):
            calls = c["embeddings" if key == "embedding_tokens" else "llm"]
            totals[key] = self.usage[key] if self.reported[key] == calls else None
        return totals
