from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
from pipelines.chroma_db_pipeline import ChromaDBPipeline
from pipelines.embedding_pipeline import EmbeddingPipeline
import os

class PayrollQueryAssistant:
    """Handles prompt/query processing using LangChain and LLMs."""
    def __init__(self, openai_api_key: str):
        self.llm = OpenAI(openai_api_key=openai_api_key)
        self.embedder = EmbeddingPipeline(openai_api_key)
        self.chroma = ChromaDBPipeline()

    def answer_query(self, query: str, n_results: int = 3) -> str:
        query_embedding = self.embedder.embed_chunks([query])[0]
        results = self.chroma.query(query_embedding, n_results=n_results)
        # Debug: print results structure
        print("ChromaDB results:", results)
        context = ""
        if results and 'documents' in results and results['documents']:
            # ChromaDB returns a list of lists for documents
            context = "\n".join(results['documents'][0])
        else:
            context = "No relevant context found in vector DB."
        print("Retrieved context:", context)
        prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
        response = self.llm(prompt)
        return response

if __name__ == "__main__":
    openai_api_key = os.getenv('OPENAI_API_KEY')
    assistant = PayrollQueryAssistant(openai_api_key)
    query = "What is the leave policy?"
    answer = assistant.answer_query(query)
    print(f"Q: {query}\nA: {answer}")
