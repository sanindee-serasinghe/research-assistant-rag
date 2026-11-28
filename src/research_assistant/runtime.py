"""Build the embedder and vector store the UI uses.

Swap the classes here to use another embedder or a FAISS store. The Streamlit
page should not import those libraries itself.
"""

from __future__ import annotations

from pathlib import Path

from research_assistant.config import Settings
from research_assistant.embeddings import Embedder, SentenceTransformerEmbedder
from research_assistant.vector_store import ChromaVectorStore


def build_runtime(settings: Settings) -> tuple[Embedder, ChromaVectorStore]:
    """Open the configured local model and the persistent Chroma folder."""
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    store = ChromaVectorStore(Path(settings.chroma_dir), embedder.model_name)
    return embedder, store
