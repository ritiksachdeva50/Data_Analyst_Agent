import importlib
import pandas as pd
from agent_pipeline import MLPipeline

OllamaLLM = None
try:
    from langchain_ollama import OllamaLLM
except ImportError:
    try:
        from langchain_community.llms import Ollama as OllamaLLM
    except ImportError:
        try:
            from langchain.llms.ollama import Ollama as OllamaLLM
        except ImportError:
            OllamaLLM = None

PromptTemplate = None
try:
    from langchain_core.prompts import PromptTemplate
except ImportError:
    try:
        from langchain.prompts import PromptTemplate
    except ImportError:
        PromptTemplate = None

try:
    from langgraph import Graph
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False


class LangGraphAgent:
    def __init__(
        self,
        model_name: str = "llama3",
        ollama_url: str = "http://localhost:11434",
    ):
        if OllamaLLM is None or PromptTemplate is None:
            raise ImportError(
                "LangChain Ollama support is unavailable in this environment. "
                "Install langchain-ollama or disable the agent summary feature."
            )

        self.llm = OllamaLLM(model=model_name, base_url=ollama_url)
        self.prompt = PromptTemplate(
            input_variables=["objective", "pipeline_report"],
            template=(
                "You are an analytics assistant.\n"
                "Objective: {objective}\n\n"
                "Pipeline report:\n"
                "{pipeline_report}\n\n"
                "Provide a short summary of the results, key insights, and action items."
            ),
        )

    def run(self, objective: str, df: pd.DataFrame, target_column: str) -> dict:
        pipeline = MLPipeline(df, target_column)
        pipeline.clean_data()
        pipeline.perform_eda()
        pipeline.select_model()
        pipeline.train()
        pipeline.evaluate()
        pipeline.explain()
        report_text = pipeline.create_report()

        prompt_text = self.prompt.format(objective=objective, pipeline_report=report_text)
        llm_summary = self.llm.invoke(prompt_text)

        return {
            "pipeline_report": report_text,
            "llm_summary": llm_summary,
            "selected_model": pipeline.model_name,
            "metrics": pipeline.metrics,
        }

    def build_graph(self, df: pd.DataFrame, target_column: str) -> object | None:
        if not LANGGRAPH_AVAILABLE:
            return None

        graph = Graph(name="agentic_ai_pipeline")
        graph.add_node("understand_dataset", description="Analyze schema, missing values, and variable types.")
        graph.add_node("clean_dataset", description="Perform imputation, encoding, and validation.")
        graph.add_node("compute_eda", description="Generate target distribution, correlation, and summary charts.")
        graph.add_node("select_model", description="Choose the best scikit-learn model for the task.")
        graph.add_node("train_and_evaluate", description="Train the model and compute performance metrics.")
        graph.add_node("explain_with_shap", description="Create SHAP explanations and feature importance.")
        graph.add_node("write_insights", description="Assemble an actionable report.")
        graph.link("understand_dataset", "clean_dataset")
        graph.link("clean_dataset", "compute_eda")
        graph.link("compute_eda", "select_model")
        graph.link("select_model", "train_and_evaluate")
        graph.link("train_and_evaluate", "explain_with_shap")
        graph.link("explain_with_shap", "write_insights")
        return graph
