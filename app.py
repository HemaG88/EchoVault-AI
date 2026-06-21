"""
Streamlit front-end for the Personal Knowledge Base.

Run with:  streamlit run app.py
"""

import os
import streamlit as st

from rag_pipeline import RAGPipeline
from contradiction_detector import ContradictionDetector
import config

st.set_page_config(page_title="Personal Knowledge Base", layout="wide")


@st.cache_resource(show_spinner="Loading models (first run downloads ~1-3GB, please wait)...")
def get_pipeline():
    return RAGPipeline()


pipeline = get_pipeline()
detector = ContradictionDetector(pipeline)

st.title("📄 Personal Knowledge Base — RAG Chat")
st.caption("Upload PDFs or notes, chat with them, find contradictions, and get cross-document summaries.")

# ---------------- Sidebar: document management ----------------
with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader(
        "Upload PDF, TXT, or MD files", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    if uploaded and st.button("Add to knowledge base"):
        os.makedirs(config.DOCS_DIR, exist_ok=True)
        for f in uploaded:
            path = os.path.join(config.DOCS_DIR, f.name)
            with open(path, "wb") as out:
                out.write(f.getbuffer())
            with st.spinner(f"Indexing {f.name}..."):
                n = pipeline.add_document(path, f.name)
            st.success(f"Indexed {f.name} ({n} chunks)")

    st.divider()
    docs = pipeline.store.list_documents()
    st.write(f"**Indexed documents ({len(docs)}):**")
    for d in docs:
        st.write(f"- {d}")

    if st.button("Reset knowledge base", type="secondary"):
        pipeline.store.reset()
        st.rerun()

# ---------------- Main tabs ----------------
tab_chat, tab_synthesis, tab_contradictions, tab_summary = st.tabs(
    ["💬 Chat", "🔗 Cross-Document Synthesis", "⚠️ Contradiction Finder", "📝 Summaries"]
)

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources"):
                    for s in msg["sources"]:
                        page = f", page {s['page']}" if s.get("page") else ""
                        st.markdown(f"**{s['doc_name']}{page}** (score {s['score']:.2f})")
                        st.caption(s["text"][:300] + "...")

    question = st.chat_input("Ask a question about your documents...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            stream, sources = pipeline.answer_question_stream(question)
            answer = st.write_stream(stream)
            if sources:
                with st.expander("Sources"):
                    for s in sources:
                        page = f", page {s['page']}" if s.get("page") else ""
                        st.markdown(f"**{s['doc_name']}{page}** (score {s['score']:.2f})")
                        st.caption(s["text"][:300] + "...")
        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})

with tab_synthesis:
    st.write("Get a synthesized view of a topic across all your documents at once.")
    topic = st.text_input("Topic to synthesize", key="synth_topic")
    if st.button("Synthesize") and topic:
        with st.spinner("Synthesizing..."):
            result = pipeline.synthesize_across_documents(topic)
        st.markdown(result)

with tab_contradictions:
    st.write("Check whether your documents agree or disagree on a topic.")
    contra_topic = st.text_input("Topic to check for contradictions", key="contra_topic")
    if st.button("Find contradictions") and contra_topic:
        with st.spinner("Comparing documents..."):
            result = detector.find_contradictions(contra_topic)
        st.markdown(result)

with tab_summary:
    docs = pipeline.store.list_documents()
    if docs:
        selected = st.selectbox("Choose a document to summarize", docs)
        if st.button("Summarize"):
            with st.spinner("Summarizing..."):
                summary = pipeline.summarize_document(selected)
            st.markdown(summary)
    else:
        st.info("Upload documents first.")