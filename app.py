from fastapi import FastAPI, Request
from pydantic import BaseModel
from pipelines.langsmith_observability import ObservablePayrollQueryAssistant
import os
from dotenv import load_dotenv
load_dotenv()

app = FastAPI()

class QueryRequest(BaseModel):
    query: str

openai_api_key = os.getenv('OPENAI_API_KEY')
langsmith_api_key = os.getenv('LANGCHAIN_API_KEY')
assistant = ObservablePayrollQueryAssistant(openai_api_key, langsmith_api_key)

@app.post("/ask")
async def ask_query(request: QueryRequest):
    answer = assistant.answer_query(request.query)
    return {"question": request.query, "answer": answer}

@app.get("/")
async def root():
    return {"message": "Payroll Gen AI Query Assistant is running."}
