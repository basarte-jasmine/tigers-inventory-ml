"""
System integration script for the trained inventory condition model.

This script loads outputs/inventory_condition_model.joblib, accepts inventory
item input, prepares the exact model features, and displays the prediction.

Single prediction example:
python predict_inventory_condition.py --item-description "Head Gear" --kind Blue --size Medium --quantity 6 --brand STIX --location "Stock Room 1" --month 2025-07-01

Interactive mode:
python predict_inventory_condition.py --interactive

Batch prediction from CSV/XLSX:
python predict_inventory_condition.py --input-file outputs/Cleaned_Tigers_Inventory.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    import joblib
    import pandas as pd
except ModuleNotFoundError as error:
    missing_package = error.name
    raise SystemExit(
        f"Missing package: {missing_package}\n"
        "Install the required packages first:\n"
        "python -m pip install pandas scikit-learn joblib openpyxl"
    ) from error


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIR / "outputs" / "inventory_condition_model.joblib"
DEFAULT_OUTPUT_PATH = PROJECT_DIR / "outputs" / "inventory_predictions.csv"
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
CATEGORICAL_DEFAULTS = {
    "Item Description": "None",
    "Kind": "None",
    "Size/s": "None",
    "Brand": "None",
    "Location": "None",
}


def condition_to_risk_status(condition_status: str) -> str:
    """Convert model condition output into the required risk category."""
    if condition_status == "Functional":
        return "Functional"
    if condition_status == "High-Risk":
        return "High-Risk"
    if condition_status == "Serviceable":
        return "Functional"
    return "High-Risk"


def load_model(model_path: Path):
    """Load the exported trained model."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Run python inventory_ml_model.py first to train and save the model."
        )
    return joblib.load(model_path)


def build_input_frame(
    item_description: str,
    kind: str,
    size: str,
    quantity: int,
    brand: str,
    location: str,
    month: str,
    serial_number: str = "",
    item_age_months: int = 1,
) -> pd.DataFrame:
    """Convert one user input into the exact feature columns expected by the model."""
    month_value = pd.to_datetime(month, errors="coerce")
    if pd.isna(month_value):
        raise ValueError("Invalid month value. Use a date like 2025-07-01.")

    return pd.DataFrame(
        [
            {
                "Item Description": item_description,
                "Kind": kind or "None",
                "Size/s": size or "None",
                "Quantity": int(quantity),
                "Brand": brand,
                "Location": location,
                "Month_Number": int(month_value.month),
                "Year": int(month_value.year),
                "Item_Age_Months": int(item_age_months),
                "Has_Serial_Number": int(bool(serial_number.strip())),
            }
        ],
        columns=FEATURE_COLUMNS,
    )


def read_input_file(input_file: Path) -> pd.DataFrame:
    """Read a CSV/XLSX file for batch prediction."""
    if input_file.suffix.lower() == ".csv":
        return pd.read_csv(input_file)
    if input_file.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(input_file)
    raise ValueError("Input file must be .csv, .xlsx, or .xls")


def prepare_batch_features(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare batch input so data flows correctly into the trained model."""
    prepared_df = df.copy()

    if "Month_Number" not in prepared_df.columns or "Year" not in prepared_df.columns:
        if "Month" not in prepared_df.columns:
            raise ValueError(
                "Batch input needs either Month_Number and Year columns, or a Month column."
            )
        month_values = pd.to_datetime(prepared_df["Month"], errors="coerce")
        prepared_df["Month_Number"] = month_values.dt.month
        prepared_df["Year"] = month_values.dt.year

    if "Has_Serial_Number" not in prepared_df.columns:
        if "Serial Number" in prepared_df.columns:
            prepared_df["Has_Serial_Number"] = (
                prepared_df["Serial Number"]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
                .ne("none")
                .astype(int)
            )
        else:
            prepared_df["Has_Serial_Number"] = 0

    if "Item_Age_Months" not in prepared_df.columns:
        prepared_df["Item_Age_Months"] = 1
    prepared_df["Item_Age_Months"] = pd.to_numeric(
        prepared_df["Item_Age_Months"],
        errors="coerce",
    ).fillna(1)

    for column, default_value in CATEGORICAL_DEFAULTS.items():
        if column not in prepared_df.columns:
            prepared_df[column] = default_value
        prepared_df[column] = prepared_df[column].fillna(default_value)

    if "Quantity" not in prepared_df.columns:
        prepared_df["Quantity"] = 0
    prepared_df["Quantity"] = pd.to_numeric(
        prepared_df["Quantity"],
        errors="coerce",
    ).fillna(0)

    return prepared_df[FEATURE_COLUMNS]


def add_predictions(model, original_df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Attach model prediction output to the input data."""
    result_df = original_df.copy()
    result_df["Predicted_Risk_Category"] = model.predict(features)
    result_df["Final_Risk_Category"] = result_df["Predicted_Risk_Category"].apply(
        condition_to_risk_status
    )

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        for class_name, probability_column in zip(model.classes_, probabilities.T):
            result_df[f"Probability_{class_name}"] = probability_column

    return result_df


def print_single_prediction(model, features: pd.DataFrame) -> None:
    """Display one prediction in the terminal."""
    prediction = model.predict(features)[0]
    risk_category = condition_to_risk_status(prediction)

    print("\n=== Inventory Condition Prediction ===")
    print(f"Model Condition: {prediction}")
    print(f"Risk Category: {risk_category}")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        print("\nClass Probabilities:")
        for class_name, probability in zip(model.classes_, probabilities):
            print(f"{class_name}: {probability:.4f}")


def prompt_for_input() -> pd.DataFrame:
    """Collect inventory item details from the user."""
    print("\n=== Inventory Prediction System ===")
    item_description = input("Item Description: ").strip()
    kind = input("Kind: ").strip() or "None"
    size = input("Size/s: ").strip() or "None"
    quantity = int(input("Quantity: ").strip())
    brand = input("Brand: ").strip()
    location = input("Location: ").strip()
    month = input("Month/date, example 2025-07-01: ").strip()
    serial_number = input("Serial Number, optional: ").strip()

    return build_input_frame(
        item_description=item_description,
        kind=kind,
        size=size,
        quantity=quantity,
        brand=brand,
        location=location,
        month=month,
        serial_number=serial_number,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Access the saved inventory condition model."
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--input-file", type=Path, default=None)
    parser.add_argument("--output-file", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--item-description", default=None)
    parser.add_argument("--kind", default="None")
    parser.add_argument("--size", default="None")
    parser.add_argument("--quantity", type=int, default=None)
    parser.add_argument("--brand", default=None)
    parser.add_argument("--location", default=None)
    parser.add_argument("--month", default=None, help="Example: 2025-07-01")
    parser.add_argument("--serial-number", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_model(args.model_path)

    if args.input_file:
        original_df = read_input_file(args.input_file)
        features = prepare_batch_features(original_df)
        result_df = add_predictions(model, original_df, features)
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        result_df.to_csv(args.output_file, index=False)
        print("\n=== Batch Prediction Complete ===")
        print(f"Input rows: {len(result_df)}")
        print(f"Predictions saved to: {args.output_file}")
        print(result_df[["Final_Risk_Category"]].value_counts().to_string())
        return

    if args.interactive:
        features = prompt_for_input()
        print_single_prediction(model, features)
        return

    required_values = [
        args.item_description,
        args.quantity,
        args.brand,
        args.location,
        args.month,
    ]
    if any(value is None for value in required_values):
        raise SystemExit(
            "Missing input values.\n"
            "Use --interactive, --input-file, or provide --item-description, "
            "--quantity, --brand, --location, and --month."
        )

    features = build_input_frame(
        item_description=args.item_description,
        kind=args.kind,
        size=args.size,
        quantity=args.quantity,
        brand=args.brand,
        location=args.location,
        month=args.month,
        serial_number=args.serial_number,
    )
    print_single_prediction(model, features)


if __name__ == "__main__":
    main()
