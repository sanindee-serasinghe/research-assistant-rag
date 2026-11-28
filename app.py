"""Phase 1 placeholder UI.

Running this file shows whether configuration loaded, and which free LLM
provider is selected. It does not upload PDFs or call a model. The API key is
never written to the page.
"""

from __future__ import annotations

import logging

import streamlit as st
from pydantic import ValidationError

from research_assistant.config import Settings, format_validation_errors
from research_assistant.logging_config import configure_logging


def main() -> None:
    st.set_page_config(page_title="Research assistant", layout="centered")
    st.title("Research assistant")
    st.caption("Phase 1 of 9: project setup")

    try:
        settings = Settings()
    except ValidationError as exc:
        configure_logging()
        safe_errors = format_validation_errors(exc)
        logging.getLogger("research_assistant.app").warning(
            "Configuration is invalid: %s",
            " | ".join(safe_errors),
        )
        st.warning("The application started, but the configuration is not valid yet.")
        for line in safe_errors:
            st.error(line)
        st.markdown(
            "Copy `.env.example` to `.env`, then set the provider and any key it needs. "
            "Keys stay in the environment and are not shown on this page. "
            "PDF upload and cited answers are planned for later phases."
        )
        return

    if settings.public_summary_contains_secret():
        st.error("Refusing to render configuration because a secret would be visible.")
        return

    configure_logging(settings.log_level)
    summary = settings.public_summary()
    logging.getLogger("research_assistant.app").info(
        "Setup complete for provider %s, model %s",
        summary["llm_provider"],
        summary["model"],
    )
    st.success("Setup is complete.")
    st.subheader("Configured LLM")
    st.markdown(f"**Provider:** {summary['llm_provider']}")
    st.markdown(f"**Model:** `{summary['model']}`")
    st.markdown(f"**API key:** {summary['api_key']}")
    st.markdown(
        "The key itself is not displayed. Gemini and Groq keys are read from the environment only."
    )
    with st.expander("Settings that later phases will use"):
        st.markdown(f"**Embedding model:** `{summary['embedding_model']}`")
        st.markdown(
            f"**Chunk size / overlap:** {summary['chunk_size']} / {summary['chunk_overlap']}"
        )
        st.markdown(f"**Top K:** {summary['top_k']}")
        st.markdown(f"**Chroma directory:** `{summary['chroma_dir']}`")
        st.markdown(f"**Max upload:** {summary['max_upload_mb']} MB")
        st.markdown(f"**Ollama base URL:** `{summary['ollama_base_url']}`")
        st.markdown(f"**Log level:** {summary['log_level']}")
    st.info(
        "Uploading PDFs, retrieval, answers, and citations are planned. "
        "This page only confirms that phase 1 setup is in place."
    )


main()
