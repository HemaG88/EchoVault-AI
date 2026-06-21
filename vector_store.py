"""
FAISS-backed vector store. Handles adding embedded chunks, similarity
search, and persisting the index to disk so it survives app restarts.

We use IndexFlatIP (inner product) on L2-normalized vectors, which is
mathematically equivalent to cosine similarity search — the standard
choice for sentence-embedding retrieval.
"""

import os
import pickle
import numpy as np
import faiss


class VectorStore:
    def __init__(self, dim, index_path, metadata_path):
        self.dim = dim
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.metadata = []  # list of dicts, parallel to vectors in the index

        if os.path.exists(index_path) and os.path.exists(metadata_path):
            self.index = faiss.read_index(index_path)
            with open(metadata_path, "rb") as f:
                self.metadata = pickle.load(f)
        else:
            self.index = faiss.IndexFlatIP(dim)

    def add(self, vectors, metadatas):
        """vectors: array-like of shape (n, dim). metadatas: list of n dicts."""
        vectors = np.array(vectors).astype("float32")
        faiss.normalize_L2(vectors)
        self.index.add(vectors)
        self.metadata.extend(metadatas)
        self._save()

    def search(self, query_vector, top_k=5, doc_filter=None):
        """
        Returns the top_k most similar chunks. If doc_filter (a list of
        doc_names) is given, only chunks from those documents are returned —
        this is what lets the contradiction detector search "within just
        this one document" for each source separately.
        """
        if self.index.ntotal == 0:
            return []

        query_vector = np.array([query_vector]).astype("float32")
        faiss.normalize_L2(query_vector)

        # if filtering, over-fetch then filter down, since FAISS itself
        # doesn't know about our doc_name metadata
        k = min(top_k * 5 if doc_filter else top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vector, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            meta = self.metadata[idx]
            if doc_filter and meta["doc_name"] not in doc_filter:
                continue
            results.append({**meta, "score": float(score)})
            if len(results) >= top_k:
                break
        return results

    def list_documents(self):
        return sorted(set(m["doc_name"] for m in self.metadata))

    def reset(self):
        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata = []
        for p in (self.index_path, self.metadata_path):
            if os.path.exists(p):
                os.remove(p)

    def _save(self):
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)