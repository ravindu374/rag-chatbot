import faiss
import numpy as np

class VectorStore:
    def __init__(self, dimension):
        self.index = faiss.IndexFlatL2(dimension)
        self.text_chunks = []

    def add(self, embeddings, texts):
        embeddings = embeddings.astype("float32")
        self.index.add(embeddings)
        self.text_chunks.extend(texts)

    def search(self, query_embedding, k=3):
        query_embedding = query_embedding.astype("float32")
        k = min(k, len(self.text_chunks))
        distances, indices = self.index.search(query_embedding, k)
        return [self.text_chunks[i] for i in indices[0]]