import time
import logging
from pipelines.langsmith_observability import ObservablePayrollQueryAssistant
import os

logging.basicConfig(level=logging.INFO)

class ScalablePayrollQueryAssistant(ObservablePayrollQueryAssistant):
    """Adds scalability and response accuracy measurement."""
    def answer_query(self, query: str, n_results: int = 3) -> dict:
        start_time = time.time()
        answer = super().answer_query(query, n_results)
        duration = time.time() - start_time
        # Dummy accuracy metric (replace with real evaluation in production)
        accuracy = 1.0 if answer else 0.0
        logging.info(f"Query: {query} | Duration: {duration:.2f}s | Accuracy: {accuracy}")
        return {
            "question": query,
            "answer": answer,
            "duration": duration,
            "accuracy": accuracy
        }

# Logging setup for scalability metrics
LOG_DIR = os.path.join(os.path.dirname(__file__), '../logs')
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, 'scalability_metrics.log'),
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)
logger = logging.getLogger(__name__)

# Dummy metrics for demonstration
def log_query_metrics(query: str, duration_ms: float, accuracy: float):
    logger.info(f"Query: {query}, Duration: {duration_ms} ms, Accuracy: {accuracy}")

def get_metrics():
    # In real scenario, fetch actual metrics
    return {"query_duration_ms": 120, "accuracy": 0.95}

if __name__ == "__main__":
    openai_api_key = os.getenv('OPENAI_API_KEY')
    langsmith_api_key = os.getenv('LANGSMITH_API_KEY')
    assistant = ScalablePayrollQueryAssistant(openai_api_key, langsmith_api_key)
    query = "What is the leave policy?"
    result = assistant.answer_query(query)
    print(result)
