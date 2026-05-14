"""
Laboratory Activity: Development and Integration of a Machine Learning Model

Problem statement:
Predict whether PLV-VTHK Tigers equipment is Functional or High-Risk.

Target variable:
Risk_Category, created from the Remarks column:
- Functional
- High-Risk

This script:
1. Loads the inventory spreadsheet or CSV.
2. Cleans and prepares the dataset.
3. Creates ML-ready features.
4. Evaluates multiple classification models with performance metrics.
5. Applies Stratified K-Fold cross-validation for reliability.
6. Performs hyperparameter tuning.
7. Saves the cleaned dataset, trained model, and metrics.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

try:
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        f1_score,
        make_scorer,
        precision_score,
        recall_score,
    )
    from sklearn.model_selection import (
        ParameterGrid,
        RandomizedSearchCV,
        StratifiedKFold,
        cross_validate,
        train_test_split,
    )
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.tree import DecisionTreeClassifier
except ModuleNotFoundError as error:
    missing_package = error.name
    raise SystemExit(
        f"Missing package: {missing_package}\n"
        "Install the required packages first:\n"
        "python -m pip install pandas numpy scikit-learn openpyxl joblib"
    ) from error


PROJECT_DIR = Path(__file__).resolve().parent
FEATURE_COLUMNS = [
    "Item Description",
    "Kind",
    "Size/s",
    "Quantity",
    "Brand",
    "Location",
    "Month_Number",
    "Year",
    "Item_Age_Months",
    "Has_Serial_Number",
]
TARGET_COLUMN = "Risk_Category"
DEFAULT_INPUTS = [
    PROJECT_DIR / "auto-tigersvthk-records-InventoryDatabase.csv",
    PROJECT_DIR / "auto-tigersvthk-records-InventoryDatabase.xlsx",
    Path(
        r"C:\Users\Jasmine Basarte\eclipse-workspace\Downloads"
        r"\auto-tigersvthk-records-InventoryDatabase.csv"
    ),
    Path(
        r"C:\Users\Jasmine Basarte\eclipse-workspace\Downloads"
        r"\auto-tigersvthk-records-InventoryDatabase.xlsx"
    ),
]


def find_default_input() -> Path:
    """Find the inventory file from common locations."""
    for input_path in DEFAULT_INPUTS:
        if input_path.exists():
            return input_path
    searched_paths = "\n".join(f"- {path}" for path in DEFAULT_INPUTS)
    raise FileNotFoundError(f"No inventory file found. Searched:\n{searched_paths}")


def load_inventory(input_path: Path) -> pd.DataFrame:
    """Load the inventory file and handle the title row in the XLSX export."""
    if input_path.suffix.lower() == ".csv":
        df = pd.read_csv(input_path)
    elif input_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(input_path)

        # The provided Excel file has a title row: "INVENTORY SHEET".
        # Re-read with row 2 as the real header when unnamed columns are found.
        has_title_row = "INVENTORY SHEET" in df.columns or any(
            str(column).startswith("Unnamed") for column in df.columns
        )
        if has_title_row:
            df = pd.read_excel(input_path, header=1)
    else:
        raise ValueError("Input file must be .csv, .xlsx, or .xls")

    df.columns = [str(column).strip() for column in df.columns]
    df = df.dropna(how="all").copy()
    return df


def parse_condition(row: pd.Series) -> pd.Series:
    """Extract serviceable and unserviceable quantities from Remarks."""
    remarks = str(row.get("Remarks", "")).strip().lower()
    quantity = pd.to_numeric(row.get("Quantity", 0), errors="coerce")
    quantity = 0 if pd.isna(quantity) else int(quantity)

    serviceable_qty = 0
    unserviceable_qty = 0

    serviceable_match = re.search(r"\b(\d+)\s*serviceable\b", remarks)
    unserviceable_match = re.search(r"\b(\d+)\s*unserviceable\b", remarks)
    damaged_match = re.search(r"\b(\d+)\s*damaged\b", remarks)

    if remarks == "serviceable":
        serviceable_qty = quantity
    elif remarks == "unserviceable":
        unserviceable_qty = quantity
    else:
        if serviceable_match:
            serviceable_qty = int(serviceable_match.group(1))
        if unserviceable_match:
            unserviceable_qty = int(unserviceable_match.group(1))
        if damaged_match:
            unserviceable_qty += int(damaged_match.group(1))
        elif "damaged" in remarks:
            unserviceable_qty = quantity

    return pd.Series(
        {
            "Serviceable_Qty": serviceable_qty,
            "Unserviceable_Qty": unserviceable_qty,
        }
    )


def create_condition_status(row: pd.Series) -> str:
    """Create the target variable for classification."""
    serviceable_qty = row["Serviceable_Qty"]
    unserviceable_qty = row["Unserviceable_Qty"]

    if serviceable_qty > 0 and unserviceable_qty > 0:
        return "Mixed"
    if unserviceable_qty > 0:
        return "Unserviceable"
    if serviceable_qty > 0:
        return "Serviceable"
    return "Unknown"


def create_risk_category(condition_status: str) -> str:
    """Map detailed condition status to the required project classes."""
    if condition_status == "Unknown":
        return "Unknown"
    if condition_status == "Serviceable":
        return "Functional"
    return "High-Risk"


def clean_inventory(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw inventory data and add ML-ready columns."""
    df = df.copy()

    expected_columns = {
        "Month",
        "Item Description",
        "Kind",
        "Size/s",
        "Quantity",
        "Brand",
        "Serial Number",
        "Location",
        "Remarks",
    }
    missing_columns = expected_columns.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required column(s): {missing}")

    text_columns = [
        "Month",
        "Item Description",
        "Kind",
        "Size/s",
        "Brand",
        "Serial Number",
        "Location",
        "Remarks",
    ]
    df[text_columns] = df[text_columns].replace(r"^\s*$", np.nan, regex=True)

    hierarchy_columns = [
        "Month",
        "Item Description",
        "Kind",
        "Brand",
        "Serial Number",
        "Location",
    ]
    df[hierarchy_columns] = df[hierarchy_columns].ffill()

    df["Item Description"] = (
        df["Item Description"]
        .astype(str)
        .str.strip()
        .replace(
            {
                "Tarpulin": "Tarpaulin",
                "Scoreboard": "Score Board",
            }
        )
    )

    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce").fillna(0).astype(int)
    df["Month"] = pd.to_datetime(df["Month"], errors="coerce")
    df[["Size/s", "Kind"]] = df[["Size/s", "Kind"]].fillna("None")
    df[["Brand", "Serial Number", "Location", "Remarks"]] = df[
        ["Brand", "Serial Number", "Location", "Remarks"]
    ].fillna("None")

    condition_quantities = df.apply(parse_condition, axis=1)
    df = pd.concat([df, condition_quantities], axis=1)
    df["Condition_Status"] = df.apply(create_condition_status, axis=1)
    df["Risk_Category"] = df["Condition_Status"].apply(create_risk_category)

    df["Month_Number"] = df["Month"].dt.month
    df["Year"] = df["Month"].dt.year
    first_seen_month = df.groupby("Item Description")["Month"].transform("min")
    df["Item_Age_Months"] = (
        (df["Month"].dt.year - first_seen_month.dt.year) * 12
        + (df["Month"].dt.month - first_seen_month.dt.month)
        + 1
    )
    df["Has_Serial_Number"] = (
        df["Serial Number"].astype(str).str.strip().str.lower().ne("none").astype(int)
    )

    return df


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing steps for categorical and numerical features."""
    categorical_features = [
        "Item Description",
        "Kind",
        "Size/s",
        "Brand",
        "Location",
    ]
    numeric_features = [
        "Quantity",
        "Month_Number",
        "Year",
        "Item_Age_Months",
        "Has_Serial_Number",
    ]

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    numeric_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_transformer, categorical_features),
            ("numeric", numeric_transformer, numeric_features),
        ]
    )


def build_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Create candidate ML pipelines."""
    return {
        "Decision Tree": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    DecisionTreeClassifier(
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def get_model_parameters() -> dict[str, dict[str, list]]:
    """Define hyperparameter search spaces for each candidate model."""
    return {
        "Decision Tree": {
            "model__criterion": ["gini", "entropy"],
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        },
        "Random Forest": {
            "model__n_estimators": [100, 200, 300, 500],
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10],
            "model__max_features": ["sqrt", "log2", None],
        },
    }


def prepare_ml_data(cleaned_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features and target after removing unknown target rows."""
    ml_df = cleaned_df[cleaned_df[TARGET_COLUMN] != "Unknown"].copy()
    X = ml_df[FEATURE_COLUMNS]
    y = ml_df[TARGET_COLUMN]

    if y.nunique() < 2:
        raise ValueError("The target variable needs at least 2 classes for training.")

    return X, y


def run_eda(cleaned_df: pd.DataFrame, output_dir: Path) -> None:
    """Create simple EDA files for equipment degradation/risk patterns."""
    eda_df = cleaned_df[cleaned_df["Risk_Category"] != "Unknown"].copy()
    eda_df["Is_High_Risk"] = eda_df["Risk_Category"].eq("High-Risk").astype(int)
    eda_df["Month_Label"] = eda_df["Month"].dt.strftime("%Y-%m")

    risk_distribution = (
        eda_df["Risk_Category"]
        .value_counts()
        .rename_axis("risk_category")
        .reset_index(name="count")
    )
    risk_by_item = (
        eda_df.groupby("Item Description")
        .agg(
            total_records=("Risk_Category", "size"),
            high_risk_records=("Is_High_Risk", "sum"),
            damage_rate=("Is_High_Risk", "mean"),
            average_quantity=("Quantity", "mean"),
            average_item_age_months=("Item_Age_Months", "mean"),
        )
        .sort_values("damage_rate", ascending=False)
        .reset_index()
    )
    risk_by_month = (
        eda_df.groupby("Month_Label")
        .agg(
            total_records=("Risk_Category", "size"),
            high_risk_records=("Is_High_Risk", "sum"),
            damage_rate=("Is_High_Risk", "mean"),
        )
        .reset_index()
        .rename(columns={"Month_Label": "month"})
    )

    risk_distribution.to_csv(output_dir / "eda_risk_distribution.csv", index=False)
    risk_by_item.to_csv(output_dir / "eda_risk_by_item.csv", index=False)
    risk_by_month.to_csv(output_dir / "eda_risk_by_month.csv", index=False)

    summary = (
        "Exploratory Data Analysis Summary\n"
        "Goal: identify equipment degradation patterns and high-risk distribution.\n\n"
        "Risk Distribution:\n"
        f"{risk_distribution.to_string(index=False)}\n\n"
        "Top High-Risk Item Categories:\n"
        f"{risk_by_item.head(10).to_string(index=False)}\n\n"
        "Monthly High-Risk Pattern:\n"
        f"{risk_by_month.to_string(index=False)}\n"
    )
    (output_dir / "eda_summary.txt").write_text(summary, encoding="utf-8")


def make_cv(y: pd.Series) -> StratifiedKFold:
    """Create reliable Stratified K-Fold CV without exceeding small class counts."""
    smallest_class_count = int(y.value_counts().min())
    n_splits = min(5, smallest_class_count)
    if n_splits < 2:
        raise ValueError("Cross-validation needs at least 2 samples in every class.")
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)


def run_cross_validation(
    X: pd.DataFrame,
    y: pd.Series,
    output_dir: Path,
) -> pd.DataFrame:
    """Evaluate all models using Stratified K-Fold cross-validation."""
    cv = make_cv(y)
    scoring_metrics = {
        "accuracy": "accuracy",
        "recall_high_risk": make_scorer(
            recall_score,
            pos_label="High-Risk",
            zero_division=0,
        ),
        "precision_weighted": make_scorer(
            precision_score,
            average="weighted",
            zero_division=0,
        ),
        "recall_weighted": make_scorer(
            recall_score,
            average="weighted",
            zero_division=0,
        ),
        "f1_weighted": make_scorer(
            f1_score,
            average="weighted",
            zero_division=0,
        ),
    }

    cv_results = []
    for model_name, model in build_models().items():
        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=scoring_metrics,
            n_jobs=1,
            error_score="raise",
        )
        cv_results.append(
            {
                "model": model_name,
                "cv_accuracy_mean": scores["test_accuracy"].mean(),
                "cv_accuracy_std": scores["test_accuracy"].std(),
                "cv_recall_high_risk_mean": scores["test_recall_high_risk"].mean(),
                "cv_recall_high_risk_std": scores["test_recall_high_risk"].std(),
                "cv_precision_weighted_mean": scores["test_precision_weighted"].mean(),
                "cv_precision_weighted_std": scores["test_precision_weighted"].std(),
                "cv_recall_weighted_mean": scores["test_recall_weighted"].mean(),
                "cv_recall_weighted_std": scores["test_recall_weighted"].std(),
                "cv_f1_weighted_mean": scores["test_f1_weighted"].mean(),
                "cv_f1_weighted_std": scores["test_f1_weighted"].std(),
            }
        )

    cv_results_df = pd.DataFrame(cv_results).sort_values(
        ["cv_recall_high_risk_mean", "cv_f1_weighted_mean"],
        ascending=False,
    )
    cv_results_df.to_csv(output_dir / "cross_validation_results.csv", index=False)

    print("\n=== Cross-Validation Results ===")
    print(cv_results_df.to_string(index=False))

    return cv_results_df


def tune_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
) -> tuple[str, Pipeline, pd.DataFrame, str]:
    """Tune each model, evaluate on test data, and select the best final model."""
    cv = make_cv(y_train)
    parameter_spaces = get_model_parameters()

    tuning_results = []
    best_model_name = ""
    best_model = None
    best_high_risk_recall = -1.0
    best_weighted_f1 = -1.0
    best_report = ""

    for model_name, model in build_models().items():
        param_grid = parameter_spaces[model_name]
        n_iter = min(10, len(list(ParameterGrid(param_grid))))
        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring=make_scorer(
                recall_score,
                pos_label="High-Risk",
                zero_division=0,
            ),
            n_jobs=1,
            random_state=42,
        )
        search.fit(X_train, y_train)

        tuned_model = search.best_estimator_
        predictions = tuned_model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )
        recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )
        high_risk_recall = recall_score(
            y_test,
            predictions,
            pos_label="High-Risk",
            zero_division=0,
        )
        weighted_f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        tuning_results.append(
            {
                "model": model_name,
                "best_cv_recall_high_risk": search.best_score_,
                "test_accuracy": accuracy,
                "test_recall_high_risk": high_risk_recall,
                "test_precision_weighted": precision,
                "test_recall_weighted": recall,
                "test_f1_weighted": weighted_f1,
                "best_parameters": search.best_params_,
            }
        )

        is_better_recall = high_risk_recall > best_high_risk_recall
        is_tied_but_better_f1 = (
            high_risk_recall == best_high_risk_recall
            and weighted_f1 > best_weighted_f1
        )
        if is_better_recall or is_tied_but_better_f1:
            best_high_risk_recall = high_risk_recall
            best_weighted_f1 = weighted_f1
            best_model_name = model_name
            best_model = tuned_model
            best_report = classification_report(
                y_test,
                predictions,
                zero_division=0,
            )

    if best_model is None:
        raise RuntimeError("No model was trained.")

    tuning_results_df = pd.DataFrame(tuning_results).sort_values(
        ["test_recall_high_risk", "test_f1_weighted"],
        ascending=False,
    )
    tuning_results_df.to_csv(output_dir / "model_metrics.csv", index=False)

    print("\n=== Hyperparameter Tuning and Test Results ===")
    print(tuning_results_df.to_string(index=False))
    print(f"\nBest Final Model: {best_model_name}")
    print("\n=== Final Classification Report ===")
    print(best_report)

    return best_model_name, best_model, tuning_results_df, best_report


def save_model_metadata(
    output_dir: Path,
    best_model_name: str,
    metrics_df: pd.DataFrame,
    class_labels: list[str],
    final_reason: str,
) -> None:
    """Save deployment notes about the trained model's input and output format."""
    best_metric_row = metrics_df.iloc[0]
    metadata = {
        "model_file": "inventory_condition_model.joblib",
        "model_type": best_model_name,
        "problem_type": "classification",
        "target_variable": TARGET_COLUMN,
        "possible_outputs": class_labels,
        "required_model_input_columns": FEATURE_COLUMNS,
        "raw_prediction_script_inputs": {
            "item_description": "Text, example: Head Gear",
            "kind": "Text, example: Blue",
            "size": "Text, example: Medium",
            "quantity": "Integer, example: 6",
            "brand": "Text, example: STIX",
            "location": "Text, example: Stock Room 1",
            "month": "Date or month text, example: 2025-07-01",
            "serial_number": "Optional text, example: 82-812",
        },
        "prediction_output_format": {
            "prediction": "Predicted risk category label",
            "class_probabilities": "Probability score per risk category when available",
        },
        "final_model_selection": final_reason,
        "test_metrics": {
            "accuracy": float(best_metric_row["test_accuracy"]),
            "high_risk_recall": float(best_metric_row["test_recall_high_risk"]),
            "weighted_precision": float(best_metric_row["test_precision_weighted"]),
            "weighted_recall": float(best_metric_row["test_recall_weighted"]),
            "weighted_f1": float(best_metric_row["test_f1_weighted"]),
        },
    }
    metadata_path = output_dir / "model_input_output_format.json"
    metadata_path.write_text(json.dumps(metadata, indent=4), encoding="utf-8")


def train_and_evaluate(cleaned_df: pd.DataFrame, output_dir: Path) -> tuple[str, Pipeline]:
    """Run evaluation, cross-validation, tuning, and final model selection."""
    X, y = prepare_ml_data(cleaned_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    cv_results_df = run_cross_validation(X, y, output_dir)
    best_model_name, best_model, metrics_df, report = tune_models(
        X_train,
        y_train,
        X_test,
        y_test,
        output_dir,
    )

    best_metric_row = metrics_df.iloc[0]
    best_cv_row = cv_results_df[cv_results_df["model"] == best_model_name].iloc[0]
    final_reason = (
        f"{best_model_name} was selected because this project prioritizes recall "
        f"for High-Risk equipment. It achieved a tuned test High-Risk recall of "
        f"{best_metric_row['test_recall_high_risk']:.4f} and a weighted F1 score "
        f"of {best_metric_row['test_f1_weighted']:.4f}. Its cross-validation "
        f"High-Risk recall mean was {best_cv_row['cv_recall_high_risk_mean']:.4f}, "
        "which supports reliability across folds."
    )

    report_text = (
        "Problem Statement: Categorize PLV-VTHK Tigers equipment as Functional or High-Risk.\n"
        f"Target Variable: {TARGET_COLUMN}\n"
        "Evaluation Metrics: accuracy, High-Risk recall, weighted precision, weighted recall, weighted F1\n"
        "Cross-Validation: Stratified K-Fold\n"
        "Hyperparameter Tuning: RandomizedSearchCV using High-Risk recall scoring\n"
        f"Best Model: {best_model_name}\n\n"
        "Cross-Validation Results:\n"
        f"{cv_results_df.to_string(index=False)}\n\n"
        "Tuned Model Comparison:\n"
        f"{metrics_df.to_string(index=False)}\n\n"
        "Final Model Justification:\n"
        f"{final_reason}\n\n"
        "Final Classification Report:\n"
        f"{report}\n"
    )
    (output_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")

    joblib.dump(best_model, output_dir / "inventory_condition_model.joblib")
    save_model_metadata(
        output_dir=output_dir,
        best_model_name=best_model_name,
        metrics_df=metrics_df,
        class_labels=sorted(y.unique().tolist()),
        final_reason=final_reason,
    )
    return best_model_name, best_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean inventory data and train a condition classification model."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to the inventory CSV/XLSX file. Uses the known Downloads file if omitted.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "outputs",
        help="Folder where cleaned data, model, and metrics will be saved.",
    )
    args = parser.parse_args()

    input_path = args.input if args.input else find_default_input()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_inventory(input_path)
    cleaned_df = clean_inventory(raw_df)

    cleaned_path = output_dir / "Cleaned_Tigers_Inventory.csv"
    cleaned_df.to_csv(cleaned_path, index=False)
    run_eda(cleaned_df, output_dir)

    best_model_name, _ = train_and_evaluate(cleaned_df, output_dir)

    print(f"Loaded data from: {input_path}")
    print(f"Cleaned dataset saved to: {cleaned_path}")
    print(f"EDA summary saved to: {output_dir / 'eda_summary.txt'}")
    print(f"Best model: {best_model_name}")
    print(f"Model saved to: {output_dir / 'inventory_condition_model.joblib'}")
    print(f"Metrics saved to: {output_dir / 'model_metrics.csv'}")
    print(f"Report saved to: {output_dir / 'classification_report.txt'}")
    print(f"Model input/output format saved to: {output_dir / 'model_input_output_format.json'}")


if __name__ == "__main__":
    main()
