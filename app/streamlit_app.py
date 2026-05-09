import sys
from pathlib import Path

import streamlit as st


# Allow imports from src/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))


from config import GENERATION_MODEL, EMBEDDING_MODEL, TOP_K_RESULTS
from rag_pipeline import answer_question
from vector_store import get_collection_count


st.set_page_config(
    page_title="Industrial RAG Assistant",
    page_icon="🏭",
    layout="wide",
)


CUSTOM_CSS = """
<style>
    .main {
        background-color: #0E1117;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    .hero-card {
        padding: 1.5rem 1.7rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #111827 0%, #1F2937 100%);
        border: 1px solid #374151;
        margin-bottom: 1.2rem;
    }

    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #F9FAFB;
        margin-bottom: 0.2rem;
    }

    .hero-subtitle {
        font-size: 1rem;
        color: #CBD5E1;
    }

    .metric-card {
        padding: 1rem;
        border-radius: 14px;
        background-color: #111827;
        border: 1px solid #374151;
        text-align: center;
    }

    .metric-label {
        font-size: 0.75rem;
        color: #9CA3AF;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .metric-value {
        font-size: 1.1rem;
        color: #F9FAFB;
        font-weight: 700;
    }

    .source-box {
        padding: 0.85rem;
        border-radius: 12px;
        background-color: #111827;
        border: 1px solid #374151;
        margin-bottom: 0.75rem;
        font-size: 0.9rem;
    }

    .source-preview {
        color: #CBD5E1;
        font-size: 0.85rem;
    }
</style>
"""


st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def initialize_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "last_context" not in st.session_state:
        st.session_state.last_context = ""

    if "last_sources" not in st.session_state:
        st.session_state.last_sources = []


def render_header() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">🏭 Industrial RAG Assistant</div>
            <div class="hero-subtitle">
                Local AI assistant for technical manuals, reliability-centered maintenance,
                industrial procedures, and operational documentation.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[int, bool]:
    with st.sidebar:
        st.header("System Status")

        stored_chunks = get_collection_count()

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Vector DB Chunks</div>
                <div class="metric-value">{stored_chunks}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">LLM</div>
                <div class="metric-value">{GENERATION_MODEL}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Embedding Model</div>
                <div class="metric-value">{EMBEDDING_MODEL}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        top_k = st.slider(
            "Retrieved chunks",
            min_value=1,
            max_value=10,
            value=TOP_K_RESULTS,
            help="Number of document chunks retrieved as context for the LLM.",
        )

        show_context = st.toggle(
            "Show full retrieved context",
            value=False,
            help="Display the full retrieved source chunks used by the model.",
        )

        st.divider()

        if st.button("Clear chat history"):
            st.session_state.messages = []
            st.session_state.last_context = ""
            st.session_state.last_sources = []
            st.rerun()

        st.caption(
            "Runs locally with Ollama, ChromaDB, and Streamlit. "
            "No paid cloud API is required."
        )

    return top_k, show_context


def render_example_questions() -> None:
    st.write("Try asking:")

    examples = [
        "What is reliability-centered maintenance?",
        "What are condition-based maintenance tasks?",
        "What is age exploration in maintenance?",
        "Why can time-based maintenance be ineffective?",
    ]

    cols = st.columns(2)

    for index, example in enumerate(examples):
        with cols[index % 2]:
            st.code(example, language=None)


def render_chat_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def ask_rag(question: str, top_k: int) -> dict:
    with st.spinner("Retrieving technical context and generating answer..."):
        return answer_question(question=question, top_k=top_k)


def render_retrieved_sources(sources: list[dict]) -> None:
    if not sources:
        return

    with st.expander("Retrieved sources", expanded=True):
        for source in sources:
            distance = source.get("distance")

            if isinstance(distance, float):
                distance_text = f"{distance:.2f}"
            else:
                distance_text = str(distance)

            preview = source.get("preview", "")

            st.markdown(
                f"""
                <div class="source-box">
                    <strong>Rank {source.get("rank")}</strong><br>
                    <strong>Source:</strong> {source.get("source")}<br>
                    <strong>Page:</strong> {source.get("page")}<br>
                    <strong>Chunk:</strong> {source.get("chunk_index")}<br>
                    <strong>Distance:</strong> {distance_text}<br><br>
                    <div class="source-preview"><em>{preview}...</em></div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_context(context: str) -> None:
    if not context:
        return

    with st.expander("Full retrieved technical context", expanded=False):
        st.text(context)


def main() -> None:
    initialize_session_state()
    render_header()

    top_k, show_context = render_sidebar()

    stored_chunks = get_collection_count()

    if stored_chunks == 0:
        st.error(
            "The vector database is empty. Run `python src/ingest.py` before using the assistant."
        )
        return

    if not st.session_state.messages:
        render_example_questions()

    render_chat_history()

    user_question = st.chat_input("Ask a question about the technical documents...")

    if user_question:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_question,
            }
        )

        with st.chat_message("user"):
            st.markdown(user_question)

        try:
            response = ask_rag(question=user_question, top_k=top_k)
            answer = response["answer"].strip()
            context = response["context"]
            sources = response.get("retrieved_sources", [])

        except Exception as error:
            answer = f"Error while generating answer: {error}"
            context = ""
            sources = []

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

        st.session_state.last_context = context
        st.session_state.last_sources = sources

        with st.chat_message("assistant"):
            st.markdown(answer)

    if st.session_state.last_sources:
        render_retrieved_sources(st.session_state.last_sources)

    if show_context and st.session_state.last_context:
        render_context(st.session_state.last_context)


if __name__ == "__main__":
    main()
