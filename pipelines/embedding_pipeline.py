

import os
from typing import List
from dotenv import load_dotenv
load_dotenv()
from sentence_transformers import SentenceTransformer
LOG_DIR = os.path.join(os.path.dirname(__file__), '../logs')
os.makedirs(LOG_DIR, exist_ok=True)
import logging
logging.basicConfig(
    filename=os.path.join(LOG_DIR, 'embedding_pipeline.log'),
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)
logger = logging.getLogger(__name__)


class EmbeddingPipeline:
    """Embeds document chunks using Hugging Face and prepares for Chroma DB storage."""
    def __init__(self, hf_token: str):
        self.model = SentenceTransformer('all-MiniLM-L6-v2', use_auth_token=hf_token)

    def embed_chunks(self, chunks: List[str]) -> List[List[float]]:
        logger.info(f"Embedding {len(chunks)} chunks using Hugging Face model.")
        return self.model.encode(chunks, convert_to_numpy=True).tolist()


if __name__ == "__main__":
    from pipelines.data_ingestion import DocumentLoader
    hf_token = os.getenv('HUGGINGFACEHUB_API_TOKEN')
    loader = DocumentLoader()
    docs = loader.load_documents()
    chunks = loader.split_documents(docs)
    pipeline = EmbeddingPipeline(hf_token)
    embeddings = pipeline.embed_chunks(chunks)
    print(f"Embedded {len(chunks)} chunks.")
