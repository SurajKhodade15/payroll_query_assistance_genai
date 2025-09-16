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

if __name__ == "__main__":
    openai_api_key = os.getenv('OPENAI_API_KEY')
    langsmith_api_key = os.getenv('LANGSMITH_API_KEY')
    assistant = ScalablePayrollQueryAssistant(openai_api_key, langsmith_api_key)
    query = "What is the leave policy?"
    result = assistant.answer_query(query)
    print(result)
