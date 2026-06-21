"""
The "stands out" feature: given a topic, pull relevant passages from each
document SEPARATELY (reusing the doc_filter search from VectorStore), then
ask the LLM to act as a fact-checker comparing them side by side.

Key idea: we don't just dump everything into one big context. We keep
each document's passages grouped and labeled, so the model can reason
about "what does document A say vs document B" rather than blending
everything into mush.
"""


class ContradictionDetector:
    def __init__(self, pipeline):
        self.pipeline = pipeline  # a RAGPipeline instance; reuses its embedder/store/llm

    def find_contradictions(self, topic, per_doc_chunks=4):
        self.pipeline._ensure_llm()
        store = self.pipeline.store
        doc_names = store.list_documents()

        if len(doc_names) < 2:
            return "Need at least two documents in the knowledge base to compare for contradictions."

        qvec = self.pipeline.embedder.embed(topic)[0]
        per_doc_passages = {}
        for doc_name in doc_names:
            results = store.search(qvec, top_k=per_doc_chunks, doc_filter=[doc_name])
            if results:
                per_doc_passages[doc_name] = results

        relevant_docs = list(per_doc_passages.keys())
        if len(relevant_docs) < 2:
            return f"Only one document seems to discuss '{topic}', so there's nothing to cross-check yet."

        context_blocks = []
        for doc_name in relevant_docs:
            passages = "\n".join(f"- {r['text']}" for r in per_doc_passages[doc_name])
            context_blocks.append(f"### {doc_name}\n{passages}")
        context = "\n\n".join(context_blocks)

        system = (
            "You are a meticulous fact-checking analyst. You will be given passages from "
            "multiple documents on the same topic, grouped by source. Identify SPECIFIC factual "
            "contradictions or inconsistencies between the documents (e.g. different numbers, "
            "dates, conclusions, or recommendations). For each contradiction: name the documents "
            "involved and briefly state the conflicting claims. If the documents actually agree, "
            "or there isn't a real contradiction, say so plainly. Do not invent contradictions "
            "that aren't supported by the text."
        )
        user = f"Topic: {topic}\n\n{context}\n\nList any contradictions you find, document by document."
        return self.pipeline.llm.generate(system, user, max_new_tokens=700)