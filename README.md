# 📊 Financial Document Q&A Assistant

This is a local web-based assistant that allows you to **upload financial documents (PDF or Excel)** and then **ask natural language questions** 

It uses **Retrieval-Augmented Generation (RAG)** with **Ollama small language models** to answer questions based on the content of your uploaded document.

---

## ✨ Features

- 📁 Upload both **PDF** and **Excel** financial documents
- 📋 Automatically shows the **extracted tables** from the file
- 💬 Ask natural language questions 
- 🔁 Supports **follow-up questions** using conversation memory
- ⚡ Works fully **offline using local models (Ollama)**
- 📊 Simple and clean **Streamlit interface**

---

## ⚙️ Tech Stack

Interface - Streamlit
LLM(Local) - Ollama(mistral)
Embeddings - Ollama(nomic-embed-text)
Vector Database - ChromaDB
PDF Processing - pdfplumber
Excel Processing - pandas

---

## 📦 Setup Instructions

 Clone this Repository
```bash
git clone https://github.com/BudharamShirdeesh/Soothsayer-Assignment.git
cd Soothsayer-Assignment

## Install Dependencies
pip install -r requirements.txt

## Install Ollama
Download from: https://ollama.com/download
start ollama
pull ollama models
ollama pull model-name

## How to run
streamlit run app.py

