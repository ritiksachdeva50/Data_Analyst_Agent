import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_squared_error,
    r2_score,
    mean_absolute_error,
)
import shap


def load_sample_dataset(name: str = "breast_cancer") -> pd.DataFrame:
    from sklearn.datasets import load_breast_cancer, fetch_california_housing

    if name == "breast_cancer":
        data = load_breast_cancer(as_frame=True)
        df = data.frame
        df.rename(columns={data.target.name: "target"}, inplace=True)
        return df

    if name == "california_housing":
        data = fetch_california_housing(as_frame=True)
        df = data.frame
        df.rename(columns={data.target.name: "target"}, inplace=True)
        return df

    raise ValueError(f"Unsupported sample dataset: {name}")


class MLPipeline:
    def __init__(
        self,
        df: pd.DataFrame,
        target_column: str,
        task_type: str | None = None,
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        self.df = df.copy()
        self.target_column = target_column
        self.task_type = task_type
        self.test_size = test_size
        self.random_state = random_state

        self.preprocessor: ColumnTransformer | None = None
        self.pipeline: Pipeline | None = None
        self.model_name: str | None = None
        self.model = None

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.metrics: dict = {}
        self.shap_values = None
        self.explainer = None
        self.cleaned = False
        self.eda_summary: dict = {}
        self.feature_columns: list[str] = []

        if self.target_column not in self.df.columns:
            raise ValueError(f"Target column '{self.target_column}' not found in dataframe.")

    def _infer_task_type(self) -> str:
        if self.task_type in {"classification", "regression"}:
            return self.task_type

        y = self.df[self.target_column]
        if y.dtype.kind in "O" or y.dtype.kind in "b":
            return "classification"

        unique_values = y.dropna().unique()
        if len(unique_values) <= 20 or y.dtype.kind in "iu":
            return "classification"

        return "regression"

    def clean_data(self) -> pd.DataFrame:
        self.df = self.df.copy()
        self.df.drop_duplicates(inplace=True)
        self.df.dropna(subset=[self.target_column], inplace=True)

        all_null_cols = [col for col in self.df.columns if self.df[col].isna().all()]
        self.df.drop(columns=all_null_cols, inplace=True)

        constant_cols = [col for col in self.df.columns if self.df[col].nunique(dropna=False) <= 1]
        self.df.drop(columns=constant_cols, inplace=True)

        self.task_type = self._infer_task_type()
        self.feature_columns = [col for col in self.df.columns if col != self.target_column]

        numeric_cols = self.df[self.feature_columns].select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.df[self.feature_columns].select_dtypes(exclude=[np.number]).columns.tolist()

        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                ),
            ]
        )

        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_cols),
                ("cat", categorical_transformer, categorical_cols),
            ],
            remainder="drop",
        )

        self.X = self.df[self.feature_columns]
        self.y = self.df[self.target_column]
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=self.y if self.task_type == "classification" else None,
        )

        self.cleaned = True
        return self.df

    def perform_eda(self) -> dict:
        if not self.cleaned:
            raise RuntimeError("Data must be cleaned before performing EDA.")

        self.eda_summary = {
            "row_count": self.df.shape[0],
            "feature_count": len(self.feature_columns),
            "missing_values": int(self.df.isna().sum().sum()),
            "target_type": self.task_type,
            "target_distribution": self.df[self.target_column].value_counts(normalize=True).to_dict(),
            "numeric_features": self.df[self.feature_columns].select_dtypes(include=[np.number]).columns.tolist(),
            "categorical_features": self.df[self.feature_columns].select_dtypes(exclude=[np.number]).columns.tolist(),
        }
        return self.eda_summary

    def plot_missing_values(self) -> go.Figure:
        missing = (
            self.df[self.feature_columns].isna().sum().reset_index(name="missing_count").query("missing_count > 0")
        )
        if missing.empty:
            return px.bar(title="No missing values detected")
        missing = missing.sort_values("missing_count", ascending=True)
        return px.bar(
            missing,
            x="missing_count",
            y="index",
            orientation="h",
            title="Missing Values by Feature",
            labels={"index": "Feature", "missing_count": "Missing cells"},
        )

    def plot_target_distribution(self) -> go.Figure:
        if self.task_type == "classification":
            distribution = self.df[self.target_column].value_counts().reset_index()
            distribution.columns = ["target", "count"]
            return px.bar(
                distribution,
                x="target",
                y="count",
                title="Target Class Distribution",
                labels={"target": "Target", "count": "Count"},
            )

        return px.histogram(
            self.df,
            x=self.target_column,
            title="Target Value Distribution",
            nbins=30,
        )

    def plot_correlation(self) -> go.Figure:
        numeric_df = self.df[self.feature_columns].select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            return px.scatter(title="Not enough numeric features for correlation heatmap")

        corr = numeric_df.corr()
        return px.imshow(
            corr,
            text_auto=True,
            aspect="auto",
            title="Numeric Feature Correlation Heatmap",
        )

    def select_model(self, candidate: str | None = None) -> tuple[str, object]:
        if not self.cleaned:
            raise RuntimeError("Data must be cleaned before selecting a model.")

        if self.task_type == "classification":
            candidates = [
                ("Logistic Regression", LogisticRegression(max_iter=500, random_state=self.random_state)),
                (
                    "Random Forest Classifier",
                    RandomForestClassifier(n_estimators=150, random_state=self.random_state),
                ),
            ]
            score_metric = "roc_auc"
        else:
            candidates = [
                ("Linear Regression", LinearRegression()),
                (
                    "Random Forest Regressor",
                    RandomForestRegressor(n_estimators=150, random_state=self.random_state),
                ),
            ]
            score_metric = "neg_mean_squared_error"

        if candidate is not None:
            selected = next((m for name, m in candidates if name == candidate), None)
            if selected is None:
                raise ValueError(f"Candidate model '{candidate}' is not supported.")
            self.model_name = candidate
            self.model = selected
        else:
            best_score = -np.inf
            best_name = None
            best_model = None
            for name, model in candidates:
                cv_score = np.mean(
                    cross_val_score(
                        Pipeline(
                            steps=[("preprocessor", self.preprocessor), ("model", model)]),
                        self.X_train,
                        self.y_train,
                        cv=3,
                        scoring=score_metric,
                    )
                )
                if cv_score > best_score:
                    best_score = cv_score
                    best_name = name
                    best_model = model
            self.model_name = best_name
            self.model = best_model

        self.pipeline = Pipeline([("preprocessor", self.preprocessor), ("model", self.model)])
        return self.model_name, self.model

    def train(self) -> Pipeline:
        if self.pipeline is None:
            raise RuntimeError("Model pipeline must be selected before training.")
        self.pipeline.fit(self.X_train, self.y_train)
        return self.pipeline

    def evaluate(self) -> dict:
        if self.pipeline is None:
            raise RuntimeError("Model pipeline must be trained before evaluation.")

        y_pred = self.pipeline.predict(self.X_test)
        metrics = {}

        if self.task_type == "classification":
            metrics["accuracy"] = accuracy_score(self.y_test, y_pred)
            metrics["precision"] = precision_score(self.y_test, y_pred, average="weighted", zero_division=0)
            metrics["recall"] = recall_score(self.y_test, y_pred, average="weighted", zero_division=0)
            metrics["f1_score"] = f1_score(self.y_test, y_pred, average="weighted", zero_division=0)
            if hasattr(self.pipeline, "predict_proba"):
                try:
                    y_prob = self.pipeline.predict_proba(self.X_test)
                    if y_prob.shape[1] > 1:
                        metrics["roc_auc"] = roc_auc_score(self.y_test, y_prob[:, 1], multi_class="ovo")
                except Exception:
                    pass
        else:
            metrics["rmse"] = np.sqrt(mean_squared_error(self.y_test, y_pred))
            metrics["mae"] = mean_absolute_error(self.y_test, y_pred)
            metrics["r2"] = r2_score(self.y_test, y_pred)

        self.metrics = metrics
        return metrics

    def explain(self, background_samples: int = 100):
        if self.pipeline is None:
            raise RuntimeError("Train the pipeline before generating SHAP explanations.")

        background_data = self.X_train.head(min(background_samples, len(self.X_train)))

        if self.task_type == "classification" and hasattr(self.pipeline, "predict_proba"):
            def model_predict(X):
                proba = self.pipeline.predict_proba(X)
                if proba.ndim == 2 and proba.shape[1] > 1:
                    return proba[:, 1]
                return proba.flatten()
        else:
            def model_predict(X):
                return self.pipeline.predict(X)

        try:
            self.explainer = shap.Explainer(model_predict, background_data)
        except Exception:
            masker = shap.maskers.Independent(background_data)
            self.explainer = shap.Explainer(model_predict, masker)

        self.shap_values = self.explainer(self.X_test.head(min(background_samples, len(self.X_test))))
        return self.shap_values

    def shap_feature_importance(self, top_n: int = 15) -> pd.DataFrame:
        if self.shap_values is None:
            raise RuntimeError("SHAP values must be generated before computing feature importance.")

        values = self.shap_values.values
        if values.ndim == 3:
            values = values[:, 1, :]

        importance = np.abs(values).mean(axis=0)
        return (
            pd.DataFrame(
                {
                    "feature": self.feature_columns,
                    "importance": importance,
                }
            )
            .sort_values(by="importance", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )

    def shap_summary_plot(self, top_n: int = 12) -> go.Figure:
        importance = self.shap_feature_importance(top_n=top_n)
        return px.bar(
            importance,
            x="importance",
            y="feature",
            orientation="h",
            title="SHAP Feature Importance",
            labels={"importance": "Mean |SHAP value|", "feature": "Feature"},
        )

    def plot_shap_beeswarm(self, max_display: int = 20):
        if self.shap_values is None:
            raise RuntimeError("SHAP values must be generated before plotting beeswarm.")

        plt.figure(figsize=(10, 6))
        shap.plots.beeswarm(self.shap_values, max_display=max_display, show=False)
        fig = plt.gcf()
        plt.close(fig)
        return fig

    def create_report(self) -> str:
        if not self.metrics:
            raise RuntimeError("Evaluate the pipeline before generating the report.")

        report = [
            "# Agentic AI Pipeline Insights Report",
            "## Dataset Overview",
            f"- Rows: {self.df.shape[0]}"
            f"\n- Features: {len(self.feature_columns)}"
            f"\n- Target: {self.target_column} ({self.task_type})",
            "## Data Cleaning",
            f"- Dropped {len(self.df.columns) - len(self.feature_columns) - 1} low-information or all-null columns.",
            f"- Imputed missing numeric and categorical values.",
            "## Model Selection",
            f"- Selected model: **{self.model_name}**",
            "## Evaluation Metrics",
        ]

        for metric, value in self.metrics.items():
            report.append(f"- {metric}: {value:.4f}")

        if self.shap_values is not None:
            report.append("## SHAP Insights")
            importance = self.shap_feature_importance(top_n=5)
            report.append("Top drivers of model output:")
            for _, row in importance.iterrows():
                report.append(f"- {row['feature']}: importance {row['importance']:.4f}")
        else:
            report.append("## SHAP Insights")
            report.append("- SHAP explanations were not generated for this run.")

        report.append("## Recommendations")
        report.append(
            "- Review the top predictors and validate them with domain knowledge. "
            "- Consider additional feature engineering on categorical groups and temporal patterns."
        )
        if self.task_type == "classification":
            report.append("- If class imbalance exists, experiment with sample weighting or resampling strategies.")

        return "\n".join(report)
