import streamlit as st
import pandas as pd
from sklearn.datasets import load_breast_cancer, fetch_california_housing
from agent_pipeline import MLPipeline, load_sample_dataset
from langgraph_agent import LangGraphAgent

st.set_page_config(page_title="Agentic AI Pipeline", layout="wide")

TITLE = "Agentic AI Data Science Pipeline"
DESCRIPTION = "Understand data, clean it, perform EDA, select and train a model, evaluate results, generate SHAP explainability, and deliver insights."

st.title(TITLE)
st.markdown(DESCRIPTION)

with st.sidebar:
    st.header("Input")
    sample_dataset = st.selectbox(
        "Choose a sample dataset",
        ["breast_cancer", "california_housing"],
        format_func=lambda x: "Breast Cancer Classification" if x == "breast_cancer" else "California Housing Regression",
    )
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    target_column = st.text_input("Target column name", value="target")
    use_agent = st.checkbox("Enable LangChain + Ollama agent summary", value=False)
    objective = st.text_area("Agent objective", value="Summarize dataset insights, model performance, and recommendations.")


def load_data() -> pd.DataFrame:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return load_sample_dataset(sample_dataset)

try:
    df = load_data()
except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()

if target_column not in df.columns:
    st.warning(
        f"Target column '{target_column}' is not present in the dataset. "
        "Please enter a valid target column name."
    )

if st.checkbox("Show raw dataset", value=False):
    st.dataframe(df.head(10))
    st.caption(f"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")

if target_column in df.columns and st.button("Run pipeline"):
    pipeline = MLPipeline(df, target_column)
    shap_error = None
    with st.spinner("Cleaning data and preparing model..."):
        pipeline.clean_data()
        pipeline.perform_eda()
        pipeline.select_model()
        pipeline.train()
        pipeline.evaluate()
        try:
            pipeline.explain()
        except Exception as exc:
            shap_error = exc

    st.success("Pipeline execution complete.")

    st.subheader("Dataset Summary")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", pipeline.eda_summary["row_count"])
    col2.metric("Features", pipeline.eda_summary["feature_count"])
    col3.metric("Task", pipeline.eda_summary["target_type"].capitalize())

    st.subheader("Exploratory Data Analysis")
    st.plotly_chart(pipeline.plot_missing_values(), width='stretch')
    st.plotly_chart(pipeline.plot_target_distribution(), width='stretch')
    st.plotly_chart(pipeline.plot_correlation(), width='stretch')

    st.subheader("Model Selection & Performance")
    st.write(f"**Selected model:** {pipeline.model_name}")
    st.write(pipeline.metrics)

    if pipeline.task_type == "classification":
        st.info("For classification, ROC AUC is computed when probability estimates are available.")

    st.subheader("SHAP Explainability")
    if shap_error is None:
        st.plotly_chart(pipeline.shap_summary_plot(), width='stretch')
        st.pyplot(pipeline.plot_shap_beeswarm())
    else:
        st.warning(
            "SHAP explainability could not be generated. "
            f"Error: {shap_error}"
        )

    st.subheader("Insights Report")
    try:
        st.markdown(pipeline.create_report())
    except Exception as exc:
        st.error(f"Unable to generate insights report: {exc}")

    if use_agent:
        try:
            with st.spinner("Running Ollama + LangChain agent summary..."):
                agent = LangGraphAgent()
                result = agent.run(objective, df, target_column)
                st.subheader("Agentic Summary")
                st.write(result["llm_summary"])
        except Exception as exc:
            st.error(
                "Agent summary failed. Make sure Ollama is running locally and accessible at http://localhost:11434. "
                f"Error: {exc}"
            )
