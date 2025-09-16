import os
from pipelines.prompt_query_pipeline import PayrollQueryAssistant

class ObservablePayrollQueryAssistant(PayrollQueryAssistant):
    """Extends PayrollQueryAssistant with LangSmith observability via environment variables."""
    def __init__(self, openai_api_key: str, langsmith_api_key: str):
        # Enable LangSmith tracing via environment variables
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = langsmith_api_key
        super().__init__(openai_api_key)

    def answer_query(self, query: str, n_results: int = 3) -> str:
        return super().answer_query(query, n_results)

if __name__ == "__main__":
    openai_api_key = os.getenv('OPENAI_API_KEY')
    langsmith_api_key = os.getenv('LANGSMITH_API_KEY')
    assistant = ObservablePayrollQueryAssistant(openai_api_key, langsmith_api_key)
    query = "What is the leave policy?"
    answer = assistant.answer_query(query)
    print(f"Q: {query}\nA: {answer}")
