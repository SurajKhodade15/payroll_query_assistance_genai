
import os
from typing import List
from dotenv import load_dotenv
load_dotenv()
from langchain_community.embeddings import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter
LOG_DIR = os.path.join(os.path.dirname(__file__), '../logs')
os.makedirs(LOG_DIR, exist_ok=True)
import logging
logging.basicConfig(
    filename=os.path.join(LOG_DIR, 'embedding_pipeline.log'),
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)
logger = logging.getLogger(__name__)

# For Hugging Face, you can use SentenceTransformer
# from sentence_transformers import SentenceTransformer
# model = SentenceTransformer('all-MiniLM-L6-v2')

class EmbeddingPipeline:
    """Embeds document chunks using OpenAI and prepares for Chroma DB storage."""
    def __init__(self, openai_api_key: str):
        self.embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
        # For Hugging Face, uncomment below
        # self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def embed_chunks(self, chunks: List[str]) -> List[List[float]]:
        return self.embeddings.embed_documents(chunks)
        # For Hugging Face, use:
        # return self.model.encode(chunks, convert_to_numpy=True).tolist()

if __name__ == "__main__":
    from pipelines.data_ingestion import DocumentLoader
    import os
    openai_api_key = os.getenv('OPENAI_API_KEY')
    loader = DocumentLoader()
    docs = loader.load_documents()
    chunks = loader.split_documents(docs)
    pipeline = EmbeddingPipeline(openai_api_key)
    embeddings = pipeline.embed_chunks(chunks)
    print(f"Embedded {len(chunks)} chunks.")
