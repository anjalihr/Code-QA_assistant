"""Central configuration. Everything tunable lives here; override via .env."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # keeps unit tests light
    pass

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# ── Corpus: MDN JavaScript docs (CC-BY-SA 2.5) ──
CORPUS_REPO = "https://github.com/mdn/content.git"
CORPUS_DIR = DATA_DIR / "mdn_content"
JS_DOCS_DIR = CORPUS_DIR / "files" / "en-us" / "web" / "javascript"
MDN_BASE_URL = "https://developer.mozilla.org/en-US/docs"
CHROMA_DIR = DATA_DIR / "chroma"

# ── Models ──
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# bge models want this prefix on QUERIES only (not documents).
_BGE_PREFIX = "Represent this sentence for searching relevant passages: "
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": _BGE_PREFIX,
    "BAAI/bge-base-en-v1.5": _BGE_PREFIX,
}

# ── Chunking ──
CHUNK_MAX_CHARS = 1500
CHUNK_MIN_CHARS = 200

# ── Retrieval ──
CANDIDATES = 20  # fetched from each retriever before fusion/reranking
TOP_K = 4  # passages given to the LLM
# Cross-encoder logit cutoff. UNCALIBRATED default: tune it with the ablation table.
RERANK_THRESHOLD = float(os.getenv("RERANK_THRESHOLD", "-2.0"))

# ── App limits ──
MAX_QUESTION_CHARS = 500
HISTORY_TURNS = 3
MAX_QUESTIONS_PER_SESSION = 25
COOLDOWN_SECONDS = 2.0
