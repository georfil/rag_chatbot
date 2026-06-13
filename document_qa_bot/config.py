from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

@dataclass
class Config:
    """Central configuration for all pipeline components.

    Holds settings for the LLM, embeddings, chunking, retrieval, reranking, and database.
    Mutate attributes directly to change behaviour at runtime without recreating the pipeline.
    """

    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.3

    embedding_model: str = "text-embedding-3-small"
    chroma_db_path: Path  = Path("./storage")

    chunk_size: int = 1000
    chunk_overlap: int = 200

    k_docs_to_retrieve: int = 10 #for each of the two: bm25 , dense
    dense_weight: float = 0.5
    bm25_weight: float = 0.5

    k_docs_after_ranking: int = 5
    rerank_model: str = "rerank-english-v3.0"
    fallback_local_rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    sqllite_url: str = "sqlite:///./storage/files.db"


@lru_cache(maxsize=1)
def get_config():
    """Return the global Config singleton, creating it on first call."""
    return Config()