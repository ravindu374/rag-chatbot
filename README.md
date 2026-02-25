# Retrieval-Augmented Generation (RAG) Chatbot

This project implements a lightweight Retrieval-Augmented Generation (RAG) system using:

- Sentence Transformers for embeddings
- FAISS for vector similarity search
- TinyLlama (1.1B) for generation
- GPU acceleration (CUDA)

## Architecture

User Query  
→ Embedding  
→ FAISS Retrieval  
→ Top-k Context  
→ Prompt Construction  
→ Transformer Generation  

## Features

- PDF and TXT ingestion
- GPU-accelerated embeddings
- FAISS vector database
- Lightweight LLM integration
- Modular project structure

## Setup

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt