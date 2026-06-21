"""
The core RAG pipeline: ingest documents, retrieve relevant chunks for a
query, and generate grounded answers/summaries using the local LLM.
"""

from ingestion import process_document
from embeddings import Embedder
from vector_store import VectorStore
from llm import LocalLLM
import config


class RAGPipeline:
    def __init__(self):
        self.embedder = Embedder(config.EMBEDDING_MODEL)
        self.store = VectorStore(self.embedder.dim, config.INDEX_PATH, config.METADATA_PATH)
        self.llm = None  # lazy-loaded on first generation call, keeps app startup fast

    def _ensure_llm(self):
        if self.llm is None:
            self.llm = LocalLLM(config.LLM_MODEL, config.MAX_NEW_TOKENS)

    # ---------- ingestion ----------

    def add_document(self, file_path, doc_name):
        chunks = process_document(file_path, doc_name, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        if not chunks:
            return 0
        texts = [c["text"] for c in chunks]
        vectors = self.embedder.embed(texts)
        self.store.add(vectors, chunks)
        return len(chunks)

    # ---------- retrieval ----------

    def retrieve(self, query, top_k=None, doc_filter=None):
        top_k = top_k or config.TOP_K
        qvec = self.embedder.embed(query)[0]
        return self.store.search(qvec, top_k, doc_filter)

    # ---------- question answering ----------

    def answer_question(self, question, doc_filter=None):
        self._ensure_llm()
        results = self.retrieve(question, doc_filter=doc_filter)
        if not results:
            return "I don't have any relevant documents to answer this yet. Upload some documents first.", []

        context = "\n\n".join(
            f"[Source: {r['doc_name']}{', page ' + str(r['page']) if r.get('page') else ''}]\n{r['text']}"
            for r in results
        )
        system = (
            "You are a careful research assistant. Answer the user's question using ONLY the "
            "provided source passages. Cite sources inline like (Source: doc_name). "
            "If the passages don't contain the answer, say so honestly instead of guessing."
        )
        user = f"Source passages:\n{context}\n\nQuestion: {question}"
        answer = self.llm.generate(system, user)
        return answer, results

    def answer_question_stream(self, question, doc_filter=None):
        """
        Streaming version of answer_question(). Returns (generator, sources)
        instead of (answer_text, sources) -- the generator yields text chunks
        as they're produced, for use with st.write_stream() in the UI.
        """
        self._ensure_llm()
        results = self.retrieve(question, doc_filter=doc_filter)
        if not results:
            def empty():
                yield "I don't have any relevant documents to answer this yet. Upload some documents first."
            return empty(), []

        context = "\n\n".join(
            f"[Source: {r['doc_name']}{', page ' + str(r['page']) if r.get('page') else ''}]\n{r['text']}"
            for r in results
        )
        system = (
            "You are a careful research assistant. Answer the user's question using ONLY the "
            "provided source passages. Cite sources inline like (Source: doc_name). "
            "If the passages don't contain the answer, say so honestly instead of guessing."
        )
        user = f"Source passages:\n{context}\n\nQuestion: {question}"
        return self.llm.generate_stream(system, user), results

    # ---------- summarization ----------

    def summarize_document(self, doc_name, max_words=3000):
        self._ensure_llm()
        chunks = [m for m in self.store.metadata if m["doc_name"] == doc_name]
        if not chunks:
            return "Document not found."

        text_blocks = [c["text"] for c in chunks]
        total_doc_words = sum(len(b.split()) for b in text_blocks)

        selected, used_words = [], 0
        for block in text_blocks:
            words = len(block.split())
            if used_words + words > max_words:
                break
            selected.append(block)
            used_words += words

        combined = " ".join(selected) if selected else text_blocks[0]
        summary = self._summarize_block(combined)

        if used_words < total_doc_words:
            summary += (
                f"\n\n*(This summary covers roughly the first {used_words} of "
                f"{total_doc_words} words in the document, kept short for speed.)*"
            )
        return summary

    def _summarize_block(self, text):
        system = "You are a concise summarizer. Produce a clear, well-organized summary in your own words."
        user = f"Summarize the following text:\n\n{text}"
        return self.llm.generate(system, user)

    # ---------- cross-document synthesis ----------

    def synthesize_across_documents(self, topic):
        self._ensure_llm()
        qvec = self.embedder.embed(topic)[0]
        per_doc_context = []
        for doc_name in self.store.list_documents():
            results = self.store.search(qvec, top_k=3, doc_filter=[doc_name])
            if results:
                snippet = " ".join(r["text"] for r in results)
                per_doc_context.append(f"From {doc_name}:\n{snippet}")

        if not per_doc_context:
            return f"None of your documents seem to discuss '{topic}'."

        context = "\n\n".join(per_doc_context)
        system = "Synthesize the key points on this topic across all provided documents, noting where sources agree."
        user = f"{context}\n\nTopic: {topic}"
        return self.llm.generate(system, user)