

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from pipelines.langsmith_observability import ObservablePayrollQueryAssistant
from pipelines.data_ingestion import DocumentLoader
from pipelines.scalability_metrics import get_metrics
import os
from dotenv import load_dotenv
import logging
import asyncio
from datetime import datetime

LOG_DIR = os.path.join(os.path.dirname(__file__), 'logs')
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, 'app.log'),
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)
logger = logging.getLogger(__name__)
load_dotenv()


app = FastAPI()
loader = DocumentLoader()


class QueryRequest(BaseModel):
    query: str



openai_api_key = os.getenv('OPENAI_API_KEY')
langsmith_api_key = os.getenv('LANGCHAIN_API_KEY')
hf_token = os.getenv('HUGGINGFACEHUB_API_TOKEN')
assistant = ObservablePayrollQueryAssistant(openai_api_key, langsmith_api_key, hf_token)


@app.post("/ask")
async def ask_query(request: QueryRequest):
    logger.info(f"Received query: {request.query}")
    answer = await asyncio.to_thread(assistant.answer_query, request.query)
    logger.info(f"Answer generated: {answer}")
    return {"question": request.query, "answer": answer}

@app.post("/upload-document")
async def upload_document(file: UploadFile = File(...)):
    try:
        file_location = os.path.join(loader.data_dir, file.filename)
        with open(file_location, "wb") as f:
            content = await file.read()
            f.write(content)
        logger.info(f"Uploaded document: {file.filename}")
        return {"filename": file.filename, "status": "uploaded"}
    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/create-embedding")
async def create_embedding():
    try:
        docs = await asyncio.to_thread(loader.load_documents)
        chunks = await asyncio.to_thread(loader.split_documents, docs)
        # Placeholder: Call embedding pipeline here
        logger.info(f"Created embeddings for {len(chunks)} chunks.")
        return {"chunks": len(chunks), "status": "embeddings created"}
    except Exception as e:
        logger.error(f"Error creating embeddings: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/create-vectordb")
async def create_vectordb():
    try:
        # Placeholder: Call chroma_db_pipeline here
        logger.info("VectorDB creation triggered.")
        return {"status": "VectorDB created/refreshed"}
    except Exception as e:
        logger.error(f"Error creating VectorDB: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/")
async def root():
    logger.info("Health check root endpoint called.")
    return {"message": "Payroll Gen AI Query Assistant is running."}


@app.get("/health")
async def health_check():
    try:
        performance = await asyncio.to_thread(get_metrics)
        logger.info(f"Health check: {performance}")
        return {"status": "healthy", "performance": performance}
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})
