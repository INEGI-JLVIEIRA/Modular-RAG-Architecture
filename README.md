# RAG-Based Document Chatbot

This repository contains an implementation of a **Retrieval-Augmented Generation (RAG) chatbot architecture**, based on the architecture described in the associated research paper. The system enables users to upload document collections (e.g., PDFs), process them into a retrieval-ready knowledge base, and interact with them through a conversational interface.

The implementation follows a **fully local execution paradigm**, relying on **locally hosted language models** for all LLM-dependent stages of the pipeline.

---

## 📐 Architecture Overview

The chatbot follows a structured RAG pipeline composed of three main stages:

1. **Document Processing and Storage**

   * Uploaded documents are parsed and transformed into text.
   * Text is split into semantically meaningful chunks.
   * Chunks are embedded and stored in a vector database to support contextual retrieval.

2. **Retrieval**

   * User queries trigger the retrieval of relevant chunks from the vector database.
   * The retrieval strategy combines different signals to capture both lexical and semantic relevance.
   * Retrieved chunks are optionally filtered before being passed to generation.

3. **Generation**

   * A Large Language Model (LLM) generates an answer grounded on the retrieved document content.

This architecture is designed to handle both simple, single-document questions and more complex queries that require evidence distributed across multiple documents.

---

## 🧠 Local-Only LLM Assumption

A key design characteristic of this repository is that **all language model interactions are performed locally**.

* The system **does not rely on cloud-based APIs** (e.g., OpenAI, Anthropic).
* All LLM functionality (generation, relevance grading, query reformulation where applicable) is handled by **local models served via Ollama**.

As a result:

* Users of this architecture are expected to already have the required models available locally.
* The repository does not bundle models or manage model downloads.
* Model selection and availability are treated as an external dependency.

This choice aligns with the goals of reproducibility, privacy, and cost-free experimentation, and reflects the execution environment assumed in the accompanying paper.

---

## 🚀 Running the Application

The application exposes a Streamlit-based interface that allows interactive document-based question answering.

High-level execution flow:

1. Launch the Streamlit application
2. Upload one or more documents
3. Process the documents to build the retrieval index
4. Interact with the documents through a chat interface

---

## ⚠️ Hardware and Performance Considerations

Because all models run locally, performance depends heavily on the user’s hardware configuration. Larger models will increase latency and memory usage. The architecture itself is model-agnostic, but practical usability depends on selecting models compatible with available system resources.

---

## 🎯 Intended Use

This repository is intended as:

* A **research artifact** accompanying the described RAG architecture
* A **reference implementation** for document-level RAG systems
* A foundation for experimenting with retrieval orchestration and multi-document reasoning under local execution constraints

It is not intended as a plug-and-play application for end users without prior LLM infrastructure.

---

## 📚 Reference

This implementation follows the RAG architecture described in the associated research paper. The paper provides a detailed discussion of design decisions, retrieval strategies, and evaluation results.

---

## 📬 Contact

For questions regarding the architecture or implementation:

* **Jorge Vieira**
  📧 [jlvieira@inegi.up.pt](mailto:jlvieira@inegi.up.pt)
