# 📘 RAG Project — Local, Ollama + FastAPI

## 📌 Overview
This project is a **production-ready Retrieval Augmented Generation (RAG) system** built entirely with **local models**.  
It supports **multi-PDF ingestion**, **intent-aware extraction**, and **question answering**, exposed via a **FastAPI API**.

No OpenAI dependency. No cloud lock-in.

---


## 📌 How to Rebuild This Project From Scratch

# Create venv
# Install dependencies
# Install Ollama
# Add PDFs
# Run python ingest.py
# Run uvicorn app:app --reload
# Test via http://127.0.0.1:8000/docs




## ✨ Features

- 📄 Ingest multiple PDFs from a folder
- 🔍 Per-document retrieval using FAISS
- 🧠 Local LLM via **Ollama (Llama 3)**
- 🎯 Intent-aware extraction:
  - Contacts (names, emails, phones)
  - Projects
- 🧪 QA mode for natural language questions
- 🚀 FastAPI backend
- 🌐 Swagger UI for testing
- ❌ Zero hallucination for extraction tasks

---

## 🧱 Tech Stack

- **Python** 3.11+
- **LangChain**
- **LangGraph**
- **spaCY NER based extraction**
- **FAISS**
- **HuggingFace embeddings**
- **Ollama (Llama 3)**
- **FastAPI + Uvicorn**
- **Sentence Transformers**
  
---

## 📁 Project Structure

RAG_Project/
├── app.py
├── query_engine.py
├── ingest.py
├── data/ # Place all PDFs here
├── faiss_index/ # Vector store (auto-generated)
├── venv/
├── requirements.txt
└── README.md




---

## 🧩 1️⃣ System Requirements

- OS: Windows / macOS / Linux
- Python **3.11 recommended**
- Minimum **16 GB RAM**
- Ollama installed

---

## 🐍 2️⃣ Python Environment Setup

### Create virtual environment
```bash
python -m venv venv

source venv/bin/activate
venv\Scripts\activate


pip install -U pip

pip install \
fastapi \
uvicorn \
langchain \
langchain-community \
langchain-huggingface \
langchain-text-splitters \
langchain-ollama \
faiss-cpu \
sentence-transformers \
pypdf \
python-dotenv


FastAPI + Uvicorn → API layer
LangChain → RAG orchestration
FAISS → Vector search
Embeddings → Text → vectors
Ollama → Local LLM
PDF Loader → Input documents
dotenv → Config handling

ollama pull llama3



