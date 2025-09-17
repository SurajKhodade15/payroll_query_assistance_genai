
from langchain_openai import OpenAI
from langchain.chains import RetrievalQA
from pipelines.chroma_db_pipeline import ChromaDBPipeline
from pipelines.embedding_pipeline import EmbeddingPipeline
import os
import logging
logging.basicConfig(level=logging.INFO)
LOG_DIR = os.path.join(os.path.dirname(__file__), '../logs')
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, 'prompt_query_pipeline.log'),
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)
logger = logging.getLogger(__name__)


class PayrollQueryAssistant:
    """Handles prompt/query processing using LangChain and LLMs."""
    def __init__(self, openai_api_key: str, hf_token: str):
        self.llm = OpenAI(openai_api_key=openai_api_key)
        self.embedder = EmbeddingPipeline(hf_token)
        self.chroma = ChromaDBPipeline()


    def answer_query(self, query: str, n_results: int = 3) -> str:
        logging.info(f"Received query: {query}")
        query_embedding = self.embedder.embed_chunks([query])[0]
        logging.info(f"Query embedding: {query_embedding}")
        results = self.chroma.query(query_embedding, n_results=n_results)
        logging.info(f"ChromaDB results: {results}")
        context = ""
        if results and 'documents' in results and results['documents'] and any(results['documents'][0]):
            context = "\n".join(results['documents'][0])
            logging.info(f"Retrieved context from vector DB: {context}")
        else:
            logging.warning("No relevant context found in vector DB.")
            logging.warning(f"Query: {query} | Embedding: {query_embedding} | Results: {results}")
            return "I don't know."
        prompt = (
            "Answer the question using ONLY the context below. "
            "If the answer is not present in the context, reply with 'I don't know.'\n"
            f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
        )
        logging.info(f"Prompt sent to LLM: {prompt}")
        response = self.llm(prompt)
        logging.info(f"LLM response: {response}")
        # If the model still hallucinates, post-process to enforce rule
        if "I don't know" in response.strip():
            return "I don't know."
        return response


if __name__ == "__main__":
    openai_api_key = os.getenv('OPENAI_API_KEY')
    hf_token = os.getenv('HUGGINGFACEHUB_API_TOKEN')
    assistant = PayrollQueryAssistant(openai_api_key, hf_token)
    query = "What is the leave policy?"
    answer = assistant.answer_query(query)
    print(f"Q: {query}\nA: {answer}")
