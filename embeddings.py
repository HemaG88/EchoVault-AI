"""
Thin wrapper around sentence-transformers so the rest of the codebase
doesn't need to know which embedding model is in use.
"""

from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts):
        """Accepts a string or list of strings, returns a numpy array of vectors."""
        if isinstance(texts, str):
            texts = [texts]
        return self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True)