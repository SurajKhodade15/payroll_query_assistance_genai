
from chromadb import Client
from chromadb.config import Settings
from typing import List
import os
import logging
LOG_DIR = os.path.join(os.path.dirname(__file__), '../logs')
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, 'chroma_db_pipeline.log'),
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)
logger = logging.getLogger(__name__)

class ChromaDBPipeline:
    """Handles storage and retrieval of embeddings using Chroma DB."""
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.client = Client(Settings(persist_directory=persist_directory))
        self.collection = self.client.get_or_create_collection(name="payroll_hr_docs")

    def add_embeddings(self, chunks: List[str], embeddings: List[List[float]]):
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            self.collection.add(
                embeddings=[embedding],
                documents=[chunk],
                ids=[f"doc_{i}"]
            )

    def query(self, query_embedding: List[float], n_results: int = 3):
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        return results

if __name__ == "__main__":
    from pipelines.data_ingestion import DocumentLoader
    from pipelines.embedding_pipeline import EmbeddingPipeline
    import os
    openai_api_key = os.getenv('OPENAI_API_KEY')
    loader = DocumentLoader()
    docs = loader.load_documents()
    chunks = loader.split_documents(docs)
    embedder = EmbeddingPipeline(openai_api_key)
    embeddings = embedder.embed_chunks(chunks)
    chroma = ChromaDBPipeline()
    chroma.add_embeddings(chunks, embeddings)
    print("Embeddings stored in Chroma DB.")
