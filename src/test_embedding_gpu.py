from sentence_transformers import SentenceTransformer
import torch

print("Using device:", "cuda" if torch.cuda.is_available() else "cpu")

model = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")

sentences = [
    "Retrieval augmented generation improves factual grounding.",
    "Vector search uses cosine similarity."
]

embeddings = model.encode(sentences)

print("Embedding shape:", embeddings.shape)