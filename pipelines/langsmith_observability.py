
import os
import logging
from pipelines.prompt_query_pipeline import PayrollQueryAssistant
LOG_DIR = os.path.join(os.path.dirname(__file__), '../logs')
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, 'langsmith_observability.log'),
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)
logger = logging.getLogger(__name__)

class ObservablePayrollQueryAssistant(PayrollQueryAssistant):
    """Extends PayrollQueryAssistant with LangSmith observability via environment variables."""
    def __init__(self, openai_api_key: str, langsmith_api_key: str, hf_token: str):
        # Enable LangSmith tracing via environment variables
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = langsmith_api_key
        super().__init__(openai_api_key, hf_token)

    def answer_query(self, query: str, n_results: int = 3) -> str:
        return super().answer_query(query, n_results)


if __name__ == "__main__":
    openai_api_key = os.getenv('OPENAI_API_KEY')
    langsmith_api_key = os.getenv('LANGSMITH_API_KEY')
    hf_token = os.getenv('HUGGINGFACEHUB_API_TOKEN')
    assistant = ObservablePayrollQueryAssistant(openai_api_key, langsmith_api_key, hf_token)
    query = "What is the leave policy?"
    answer = assistant.answer_query(query)
    print(f"Q: {query}\nA: {answer}")
