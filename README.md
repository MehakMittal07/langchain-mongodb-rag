# 📚 LangChain MongoDB RAG Pipeline

A robust Retrieval-Augmented Generation (RAG) system built from scratch to chat with PDF documents. This project extracts text from a document, converts it into vector embeddings, stores them in a cloud database, and uses an advanced LLM to answer user questions based *only* on the provided context.

## ✨ Features
* **Document Ingestion:** Parses and splits PDF documents into manageable semantic chunks.
* **Vector Embeddings:** Utilizes Google's generative AI to convert text chunks into 768-dimensional vector representations.
* **Cloud Vector Search:** Stores embeddings in MongoDB Atlas and performs mathematical similarity searches (Cosine Similarity) to find the most relevant information.
* **Contextual Q&A:** Employs LCEL (LangChain Expression Language) and Gemini 2.5 Flash to generate accurate, context-aware answers.

## 🛠️ Tech Stack
* **Language:** Python 3
* **Framework:** LangChain & LangChain Core (LCEL)
* **LLM & Embeddings:** Google Gemini 2.5 Flash (`gemini-2.5-flash`, `gemini-embedding-001`)
* **Database:** MongoDB Atlas (Vector Search Index)
* **Environment Management:** `python-dotenv`

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone [https://github.com/MehakMittal07/langchain-mongodb-rag.git](https://github.com/MehakMittal07/langchain-mongodb-rag.git)
cd langchain-mongodb-rag
