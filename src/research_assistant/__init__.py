"""Research assistant library.

Phase 2 extracts PDF text and chunks it. Embeddings, retrieval, generation,
and evaluation are later phases and are not imported from here.
"""

from importlib.metadata import PackageNotFoundError, version

from research_assistant.config import LLMProvider, Settings
from research_assistant.models import Chunk, ChunkStrategy, Document, Page

try:
    __version__ = version("research-assistant-rag")
except PackageNotFoundError:
    __version__ = "0.2.0"

__all__ = [
    "Chunk",
    "ChunkStrategy",
    "Document",
    "LLMProvider",
    "Page",
    "Settings",
    "__version__",
]
