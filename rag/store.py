"""Chroma helpers. One collection per embedding model so models can be compared side by side."""
import re

import config


def collection_name(model_name: str) -> str:
    return "mdn_" + re.sub(r"[^a-zA-Z0-9]+", "_", model_name.split("/")[-1]).strip("_")


def _client():
    import chromadb
    from chromadb.config import Settings

    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR), settings=Settings(anonymized_telemetry=False))


def reset_collection(model_name: str):
    client = _client()
    name = collection_name(model_name)
    try:
        client.delete_collection(name)
    except Exception:
        pass  # didn't exist
    return client.create_collection(name, metadata={"hnsw:space": "cosine"})


def get_collection(model_name: str):
    """Raises if the model hasn't been ingested yet."""
    return _client().get_collection(collection_name(model_name))
