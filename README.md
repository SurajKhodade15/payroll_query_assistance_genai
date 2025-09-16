# Payroll Gen AI Query Assistant | Globant

## Project Overview
A scalable, modular LLM-powered chatbot for payroll/HR queries. Integrates LangSmith for observability and Chroma DB for document retrieval. Automates payroll compliance explanations, reducing HR workload.

### Stack
- LangChain
- OpenAI / Hugging Face
- Chroma DB
- Python
- FastAPI
- LangSmith

## Architecture
- Modular pipelines: Data ingestion, embedding, vector DB, prompt/query, observability, scalability.
- FastAPI endpoints for integration.
- Dummy HR/payroll documents for testing.

## Key Features
- Context-aware responses to HR/payroll queries
- Observability with LangSmith
- Scalable and measurable response accuracy
- Easy integration with HR applications

## How It Works
1. Data ingestion loads and splits HR/payroll documents.
2. Embedding pipeline converts chunks to vectors using OpenAI/Hugging Face.
3. Chroma DB stores and retrieves embeddings.
4. Prompt/query pipeline uses LangChain and LLMs to answer user questions.
5. LangSmith provides tracing and observability.
6. FastAPI exposes endpoints for chatbot integration.
7. Scalability and accuracy metrics are logged for monitoring.

## Interview Talking Points
- Explain modular pipeline design and why it’s scalable.
- Discuss LangSmith observability and its impact on debugging/tracing.
- Show how Chroma DB enables fast, context-aware retrieval.
- Demonstrate FastAPI integration for real-world HR apps.
- Highlight accuracy/scalability metrics and their business value.

## Usage
- Set environment variables: `OPENAI_API_KEY`, `LANGSMITH_API_KEY`
- Run FastAPI app: `uvicorn app:app --reload`
- POST queries to `/ask` endpoint

---
This project is ready for review and interview demonstration.
