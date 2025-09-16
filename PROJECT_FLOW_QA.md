# Payroll Gen AI Query Assistant - Project Flow & Interview Q&A

## Project Flow (Step-by-Step)

1. **Document Preparation**
   - HR/payroll policies are stored as text files in the `data/` folder (e.g., `dummy_hr_payroll_policy.txt`).

2. **Data Ingestion Pipeline**
   - `pipelines/data_ingestion.py` loads documents and splits them into granular chunks (by lines) for better retrieval accuracy.

3. **Embedding Pipeline**
   - `pipelines/embedding_pipeline.py` generates vector embeddings for each chunk using OpenAI's embedding model.

4. **Vector DB Creation (ChromaDB)**
   - `pipelines/chroma_db_pipeline.py` stores the chunks and their embeddings in ChromaDB for fast similarity search.
   - This pipeline must be run after any document update to refresh the vector DB.

5. **Prompt/Query Pipeline**
   - `pipelines/prompt_query_pipeline.py` receives user queries, generates query embeddings, retrieves relevant chunks from ChromaDB, and constructs a prompt for the LLM.
   - The LLM is strictly instructed to answer only from the retrieved context, otherwise reply "I don't know."

6. **LangSmith Observability**
   - `pipelines/langsmith_observability.py` enables tracing and observability for LLM operations using LangSmith and environment variables.

7. **FastAPI Integration**
   - `app.py` exposes the assistant as a REST API with endpoints for chatbot queries and integration with HR applications.
   - The `/ask` endpoint receives a query and returns an answer based on the vector DB context.

8. **Scalability & Metrics**
   - `pipelines/scalability_metrics.py` logs query duration and dummy accuracy metrics for monitoring and scaling.

9. **Environment Setup**
   - API keys for OpenAI and LangSmith are stored in `.env` and loaded using `python-dotenv`.

10. **Usage**
    - Run the ingestion pipeline: `python -m pipelines.chroma_db_pipeline`
    - Start the FastAPI app: `uvicorn app:app --reload`
    - Send queries to `/ask` endpoint.

---

## Interview Q&A

### Q1: How does your project ensure accurate, context-aware answers?
**A:** The assistant retrieves relevant document chunks from ChromaDB using vector similarity, and the LLM is strictly instructed to answer only from this context. If the answer is not present, it replies "I don't know," preventing hallucinations.

### Q2: What is the role of ChromaDB in your solution?
**A:** ChromaDB acts as a vector database, storing embeddings of HR/payroll document chunks. It enables fast, semantic search for relevant context during query processing.

### Q3: How do you handle document updates?
**A:** After updating or adding documents, I re-run the ingestion pipeline to refresh the embeddings and vector DB, ensuring the assistant always uses the latest information.

### Q4: How is observability achieved in your project?
**A:** LangSmith tracing is integrated via environment variables, allowing detailed monitoring and debugging of LLM operations and query flows.

### Q5: How do you prevent the LLM from making up answers?
**A:** The prompt explicitly instructs the LLM to answer only from the provided context and reply "I don't know" if the answer is not present. Post-processing enforces this rule.

### Q6: How is scalability addressed?
**A:** The project logs query duration and accuracy metrics, making it easy to monitor performance and scale the solution as needed.

### Q7: How would you integrate this assistant with a real HR application?
**A:** The FastAPI app exposes REST endpoints, allowing easy integration with web/mobile HR platforms via API calls.

### Q8: What are the main advantages of using LangChain and ChromaDB?
**A:** LangChain simplifies LLM orchestration and prompt management, while ChromaDB provides efficient, semantic retrieval of relevant context for accurate answers.

---

This file provides a clear project flow and interview-ready Q&A for your Payroll Gen AI Query Assistant.
