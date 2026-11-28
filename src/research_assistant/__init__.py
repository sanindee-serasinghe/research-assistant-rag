"""Research assistant library.

Phase 1 provides configuration and logging. PDF processing, embeddings,
retrieval, generation, and evaluation are later phases and are not imported
from here, because they do not exist yet.
"""

from importlib.metadata import PackageNotFoundError, version

from research_assistant.config import LLMProvider, Settings

try:
    __version__ = version("research-assistant-rag")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = ["LLMProvider", "Settings", "__version__"]
