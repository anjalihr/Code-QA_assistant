# JS Docs Q&A: RAG over the MDN JavaScript docs

Ask a JavaScript question, get a streamed answer with `[n]` citations that link back to MDN.



## How it works

```
question ─► (follow-up? rewrite with LLM) ─► dense (bge-small) ─┐
                                              BM25 (code-aware) ─┴► RRF fusion ─► cross-encoder rerank
        ─► relevance threshold ─► top 4 passages ─► OpenAI's gpt-oss-120b (Groq, streamed) ─► answer + [n] citations
```

- **Corpus:** MDN JavaScript docs (`mdn/content`, sparse clone), pinned in `data/CORPUS_VERSION.txt`.
- **Chunking:** split on headings, code blocks never split, each chunk prefixed with `page title > heading path`.
- **Retrieval:** Chroma (cosine) for dense, `rank_bm25` with camelCase-aware tokens for keyword, fused with reciprocal rank fusion, then reranked by `ms-marco-MiniLM-L-6-v2`.
- **Refusal:** if no passage clears the reranker threshold, the app says so instead of calling the LLM.
- **Memory:** last 3 turns; follow-ups are rewritten into standalone queries before retrieval.

## Results

Eval set: `eval/questions.json` (answerable questions with expected doc paths, plus off-topic ones).
Reproduce with `python -m scripts.run_ablation`.
### Retrieval ablation (BAAI/bge-small-en-v1.5)

| Config | Recall@1 | Recall@4 | MRR | Off-topic refused | ms/query |
|---|---|---|---|---|---|
| Dense only | 0.47 | 0.76 | 0.62 | – | 11 |
| BM25 only | 0.29 | 0.56 | 0.43 | – | 5 |
| Hybrid (RRF) | 0.47 | 0.82 | 0.63 | – | 16 |
| Hybrid + rerank | 0.56 | 0.74 | 0.65 | – | 199 |
| Hybrid + rerank + threshold | 0.56 | 0.74 | 0.65 | 0.83 | 133 |

## Run locally

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
create your .env file   # add GROQ_API_KEY 
python -m scripts.download_corpus
python -m scripts.ingest
streamlit run app.py
pytest

python -m scripts.check_llm # to verify if the LLM's working

```
## Screenshots
## Screenshots

!(screenshots/1.png)

!(screenshots/2.png)

!(screenshots/3.png)

## Limitations / future work

Docker deployment, incremental indexing, LLM-as-judge faithfulness evaluation, passage-level relevance.

## Credits

Documentation content from [MDN Web Docs](https://developer.mozilla.org) by Mozilla contributors, licensed CC-BY-SA 2.5.
