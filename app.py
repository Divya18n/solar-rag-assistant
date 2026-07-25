"""
Streamlit interface for the Solar Feasibility Assistant.

Run with:
    streamlit run app.py
"""

import streamlit as st

from src import config
from src.rag_chain import get_answer, get_vector_store

st.set_page_config(
    page_title="Solar Feasibility Assistant",
    page_icon="☀️",
    layout="centered",
)

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("☀️ Solar Feasibility Assistant")
    st.caption(
        "A RAG-powered advisory tool that helps rural and semi-urban users "
        "evaluate whether solar adoption is a good fit for their home or farm."
    )
    st.divider()

    st.subheader("How it works")
    st.markdown(
        "1. Your question is embedded and matched against a knowledge base of "
        "solar feasibility, subsidy, and regional performance documents.\n"
        "2. The most relevant passages are retrieved from ChromaDB.\n"
        "3. An LLM answers **using only those passages** - no invented figures.\n"
        "4. Every answer lists the source document(s) it drew from."
    )
    st.divider()

    top_k = st.slider("Passages to retrieve (k)", min_value=2, max_value=8, value=config.TOP_K)
    show_sources = st.checkbox("Show retrieved source snippets", value=True)

    st.divider()
    st.caption("Built for the 1M1B - IBM SkillsBuild Internship.")
    st.caption("Tech: Python · LangChain · ChromaDB · HuggingFace · Streamlit")

# --------------------------------------------------------------------------
# Vector store health check
# --------------------------------------------------------------------------
try:
    get_vector_store()
    vector_store_ready = True
except FileNotFoundError:
    vector_store_ready = False

st.title("Solar Feasibility Assistant")
st.write(
    "Ask a question about rooftop solar feasibility, costs, subsidies, or expected "
    "performance in your region. Answers are grounded strictly in the assistant's "
    "reference documents."
)

if not vector_store_ready:
    st.warning(
        "The knowledge base hasn't been built yet. Run the ingestion pipeline first:\n\n"
        "```bash\npython -m src.ingest\n```\n\nThen restart this app.",
        icon="⚠️",
    )
    st.stop()

# --------------------------------------------------------------------------
# Example prompts
# --------------------------------------------------------------------------
st.markdown("**Try asking:**")
example_cols = st.columns(3)
example_questions = [
    "Is my north-facing roof suitable for solar?",
    "What subsidy can I get for a 3 kW system?",
    "How much does dust reduce output in dry regions?",
]
clicked_example = None
for col, question in zip(example_cols, example_questions):
    if col.button(question, use_container_width=True):
        clicked_example = question

# --------------------------------------------------------------------------
# Chat history
# --------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("Sources used for this answer"):
                for s in message["sources"]:
                    st.markdown(f"**{s.source}** (page {s.page})")
                    st.caption(s.snippet)

# --------------------------------------------------------------------------
# Handle new input
# --------------------------------------------------------------------------
user_question = st.chat_input("Ask about solar feasibility, costs, or subsidies...") or clicked_example

if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant passages and generating a grounded answer..."):
            result = get_answer(user_question, k=top_k)
        st.markdown(result.answer)

        if show_sources and result.sources:
            with st.expander("Sources used for this answer"):
                for s in result.sources:
                    st.markdown(f"**{s.source}** (page {s.page})")
                    st.caption(s.snippet)

    st.session_state.messages.append(
        {"role": "assistant", "content": result.answer, "sources": result.sources}
    )
