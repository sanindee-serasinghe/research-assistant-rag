"""Research assistant library.

Phase 3 embeds chunks and stores them in Chroma. Generation and evaluation
are later phases and are not imported from here, so importing this package
does not load a model.
"""

from importlib.metadata import PackageNotFoundError, version

from research_assistant.config import LLMProvider, Settings
from research_assistant.models import Chunk, ChunkStrategy, Document, Page

try:
    __version__ = version("research-assistant-rag")
except PackageNotFoundError:
    __version__ = "0.3.0"

__all__ = [
    "Chunk",
    "ChunkStrategy",
    "Document",
    "LLMProvider",
    "Page",
    "Settings",
    "__version__",
]
