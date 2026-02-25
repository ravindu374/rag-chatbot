from src.chunker import chunk_text
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.generator import Generator
from src.loader import load_document
import os


def build_prompt(context_chunks, question):
    context = "\n".join(context_chunks)

    return f"""
Use the following context to answer the question.

Context:
{context}

Question:
{question}

Answer:
"""


def main():

    documents_path = "data"
    all_chunks = []

    # Load all TXT and PDF files
    for filename in os.listdir(documents_path):
        file_path = os.path.join(documents_path, filename)

        if os.path.isfile(file_path):
            print(f"Loading: {filename}")
            text = load_document(file_path)
            chunks = chunk_text(text)
            all_chunks.extend(chunks)

    if len(all_chunks) == 0:
        print("No documents found.")
        return

    # Create embedder
    embedder = Embedder()

    # Generate embeddings
    embeddings = embedder.encode(all_chunks)

    # Create vector store
    dimension = embeddings.shape[1]
    vector_store = VectorStore(dimension)
    vector_store.add(embeddings, all_chunks)

    # Create retriever
    retriever = Retriever(embedder, vector_store)

    # Create generator
    generator = Generator()

    # Query
    query = "Why did the authors remove recurrence and convolution from the model architecture?"
    retrieved_chunks = retriever.retrieve(query, k=3)

    print("\nRetrieved Chunks:\n")
    for chunk in retrieved_chunks:
        print("-", chunk)

    prompt = build_prompt(retrieved_chunks, query)

    answer = generator.generate(prompt)

    print("\nFinal Answer:\n")
    print(answer)


if __name__ == "__main__":
    main()