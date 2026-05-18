# Agentic AI ML Pipeline

This repository contains a complete ML agent pipeline built with:

- **Agent Framework:** LangGraph-compatible wrapper
- **LLM Framework:** LangChain
- **Local LLM:** Ollama with `llama3`
- **UI:** Streamlit
- **ML:** Scikit-learn
- **Explainability:** SHAP
- **Charts:** Plotly

## What it does

- Loads a dataset from CSV or sample data
- Cleans and preprocesses features
- Performs exploratory data analysis (EDA)
- Selects and trains a best-fit model automatically
- Evaluates results with classification/regression metrics
- Generates SHAP explanations for feature impact
- Builds a human-friendly insights report
- Optionally synthesizes findings with an Ollama-powered LangChain agent

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run streamlit_app.py
```

## Ollama

Start Ollama locally before using the agent summary features:

```bash
ollama serve
```

If you do not have Ollama installed, the pipeline still works for data cleaning, model training, evaluation, and SHAP explainability.
