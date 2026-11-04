"""Run the eval set through each retrieval config and print/save a markdown table.

Usage:
  python -m scripts.run_ablation
  python -m scripts.run_ablation --models BAAI/bge-small-en-v1.5 sentence-transformers/all-MiniLM-L6-v2
"""
import argparse
import json
import time
from pathlib import Path

import config
from rag.metrics import mean, recall_at_k, reciprocal_rank
from rag.retrieval import Retriever

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"

CONFIGS = [
    ("Dense only", dict(mode="dense", rerank=False)),
    ("BM25 only", dict(mode="bm25", rerank=False)),
    ("Hybrid (RRF)", dict(mode="hybrid", rerank=False)),
    ("Hybrid + rerank", dict(mode="hybrid", rerank=True)),
    ("Hybrid + rerank + threshold", dict(mode="hybrid", rerank=True, threshold=config.RERANK_THRESHOLD)),
]


def evaluate(retriever: Retriever, answerable: list[dict], offtopic: list[dict], **kw) -> dict:
    r1, r4, rr, times = [], [], [], []
    for item in answerable:
        t0 = time.perf_counter()
        hits = retriever.search(item["question"], k=10, candidates=config.CANDIDATES, **kw)
        times.append((time.perf_counter() - t0) * 1000)
        sources = [h.source for h in hits]
        r1.append(recall_at_k(sources, item["expected"], 1))
        r4.append(recall_at_k(sources, item["expected"], config.TOP_K))
        rr.append(reciprocal_rank(sources, item["expected"], 10))
    abstain = None
    if "threshold" in kw and offtopic:
        abstain = mean(
            [float(not retriever.search(o["question"], k=10, candidates=config.CANDIDATES, **kw)) for o in offtopic]
        )
    return {"r1": mean(r1), "r4": mean(r4), "mrr": mean(rr), "ms": mean(times), "abstain": abstain}


def table(rows: list[tuple[str, dict]]) -> str:
    out = [f"| Config | Recall@1 | Recall@{config.TOP_K} | MRR | Off-topic refused | ms/query |", "|---|---|---|---|---|---|"]
    for name, m in rows:
        ab = "–" if m["abstain"] is None else f"{m['abstain']:.2f}"
        out.append(f"| {name} | {m['r1']:.2f} | {m['r4']:.2f} | {m['mrr']:.2f} | {ab} | {m['ms']:.0f} |")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=[config.EMBED_MODEL])
    parser.add_argument("--questions", default=str(EVAL_DIR / "questions.json"))
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text())
    answerable = [q for q in questions if q["expected"]]
    offtopic = [q for q in questions if not q["expected"]]
    print(f"{len(answerable)} answerable + {len(offtopic)} off-topic questions\n")

    main_ret = Retriever(args.models[0])

    # Sanity check: an expected path that matches nothing makes the metrics meaningless.
    for q in answerable:
        if not any(e.lower() in s for e in q["expected"] for s in main_ret.sources):
            print(f"WARNING: no indexed doc matches {q['expected']} for: {q['question']!r}")

    rows = []
    for name, kw in CONFIGS:
        print(f"Running: {name}")
        rows.append((name, evaluate(main_ret, answerable, offtopic, **kw)))
    report = f"### Retrieval ablation ({args.models[0]})\n\n{table(rows)}\n"

    if len(args.models) > 1:
        emb_rows = []
        for model in args.models:
            try:
                ret = main_ret if model == args.models[0] else Retriever(model)
            except Exception as exc:
                print(f"Skipping {model}: {exc}")
                continue
            print(f"Running dense-only: {model}")
            emb_rows.append((model, evaluate(ret, answerable, offtopic, mode="dense", rerank=False)))
        report += f"\n### Embedding models (dense only)\n\n{table(emb_rows)}\n"

    print("\n" + report)
    (EVAL_DIR / "results.md").write_text(report)
    print(f"Saved to {EVAL_DIR / 'results.md'}")


if __name__ == "__main__":
    main()
