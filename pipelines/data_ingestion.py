
import os
from typing import List
import logging
LOG_DIR = os.path.join(os.path.dirname(__file__), '../logs')
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, 'data_ingestion.log'),
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)
logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), '../data')


class DocumentLoader:
    """Loads and preprocesses HR/payroll documents for embedding."""
    def __init__(self, data_dir: str = DATA_DIR):
        self.data_dir = data_dir

    def load_documents(self) -> List[str]:
        docs = []
        try:
            for filename in os.listdir(self.data_dir):
                if filename.endswith('.txt'):
                    with open(os.path.join(self.data_dir, filename), 'r', encoding='utf-8') as f:
                        docs.append(f.read())
            logger.info(f"Loaded {len(docs)} documents from {self.data_dir}")
        except Exception as e:
            logger.error(f"Error loading documents: {e}")
        return docs

    def split_documents(self, docs: List[str]) -> List[str]:
        """Splits documents into sections/paragraphs for better context retrieval."""
        chunks = []
        try:
            for doc in docs:
                # Split by double newlines (paragraphs/sections)
                paragraphs = [p.strip() for p in doc.split('\n\n') if p.strip()]
                for para in paragraphs:
                    # Optionally, merge short lines within a section
                    if len(para.split()) < 15:
                        continue  # skip very short paragraphs
                    chunks.append(para)
            logger.info(f"Split documents into {len(chunks)} section-based chunks.")
        except Exception as e:
            logger.error(f"Error splitting documents: {e}")
        return chunks


if __name__ == "__main__":
    loader = DocumentLoader()
    docs = loader.load_documents()
    chunks = loader.split_documents(docs)
    logger.info(f"Loaded {len(docs)} documents, split into {len(chunks)} chunks.")
    print(f"Loaded {len(docs)} documents, split into {len(chunks)} chunks.")
