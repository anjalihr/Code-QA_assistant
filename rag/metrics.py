"""Retrieval metrics. A hit is relevant if its source path contains any expected substring."""


def is_relevant(source: str, expected: list[str]) -> bool:
    s = source.lower()
    return any(e.lower() in s for e in expected)


def recall_at_k(sources: list[str], expected: list[str], k: int) -> float:
    return float(any(is_relevant(s, expected) for s in sources[:k]))


def reciprocal_rank(sources: list[str], expected: list[str], k: int = 10) -> float:
    for rank, s in enumerate(sources[:k], start=1):
        if is_relevant(s, expected):
            return 1.0 / rank
    return 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
