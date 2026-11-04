"""Thin wrapper around sentence-transformers that handles the bge query prefix."""
import config


class Embedder:
    def __init__(self, model_name: str = config.EMBED_MODEL):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.query_prefix = config.QUERY_PREFIXES.get(model_name, "")

    def embed_documents(self, texts: list[str], batch_size: int = 32, progress: bool = True) -> list[list[float]]:
        vecs = self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=progress
        )
        return vecs.tolist()

    def embed_query(self, query: str) -> list[float]:
        vec = self.model.encode(self.query_prefix + query, normalize_embeddings=True)
        return vec.tolist()
