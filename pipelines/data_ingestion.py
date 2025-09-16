import os
from typing import List

DATA_DIR = os.path.join(os.path.dirname(__file__), '../data')

class DocumentLoader:
    """Loads and preprocesses HR/payroll documents for embedding."""
    def __init__(self, data_dir: str = DATA_DIR):
        self.data_dir = data_dir

    def load_documents(self) -> List[str]:
        docs = []
        for filename in os.listdir(self.data_dir):
            if filename.endswith('.txt'):
                with open(os.path.join(self.data_dir, filename), 'r', encoding='utf-8') as f:
                    docs.append(f.read())
        return docs

    def split_documents(self, docs: List[str], chunk_size: int = 500) -> List[str]:
        """Splits documents into chunks for embedding."""
        chunks = []
        for doc in docs:
            for i in range(0, len(doc), chunk_size):
                chunks.append(doc[i:i+chunk_size])
        return chunks

if __name__ == "__main__":
    loader = DocumentLoader()
    docs = loader.load_documents()
    chunks = loader.split_documents(docs)
    print(f"Loaded {len(docs)} documents, split into {len(chunks)} chunks.")
