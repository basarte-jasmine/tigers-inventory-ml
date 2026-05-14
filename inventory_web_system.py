"""
Simple web system for PLV-VTHK Tigers equipment inventory prediction.

Run:
python inventory_web_system.py

Open:
http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import pandas as pd

from predict_inventory_condition import (
    DEFAULT_MODEL_PATH,
    build_input_frame,
    condition_to_risk_status,
    load_model,
)


MODEL = load_model(DEFAULT_MODEL_PATH)
INVENTORY_DATA_PATH = "outputs/Cleaned_Tigers_Inventory.csv"


def get_dropdown_values(column_name: str, fallback_values: list[str]) -> list[str]:
    """Load dropdown options from the cleaned PLV-VTHK Tigers inventory file."""
    try:
        df = pd.read_csv(INVENTORY_DATA_PATH)
        if column_name == "Month":
            values = pd.to_datetime(df[column_name], errors="coerce").dropna()
            return sorted(values.dt.strftime("%Y-%m-%d").unique().tolist())

        values = (
            df[column_name]
            .dropna()
            .astype(str)
            .str.strip()
            .replace("", pd.NA)
            .dropna()
            .unique()
            .tolist()
        )
        return sorted(values)
    except Exception:
        return fallback_values


def options_html(values: list[str], first_label: str = "Select") -> str:
    """Convert values to HTML select options."""
    options = [f'<option value="">{escape(first_label)}</option>']
    for value in values:
        safe_value = escape(str(value))
        options.append(f'<option value="{safe_value}">{safe_value}</option>')
    return "\n".join(options)


def clean_option_values(values: pd.Series) -> list[str]:
    """Clean dropdown values and use None when an item has no kind or size."""
    cleaned_values = (
        values.fillna("None")
        .astype(str)
        .str.strip()
        .replace({"": "None", "nan": "None", "NaN": "None"})
        .unique()
        .tolist()
    )
    return sorted(cleaned_values)


def get_item_dependencies() -> dict[str, dict[str, list[str]]]:
    """Map each item to only its valid kind and size options."""
    try:
        df = pd.read_csv(INVENTORY_DATA_PATH)
    except Exception:
        return {
            "Head Gear": {
                "kinds": ["Blue", "Red"],
                "sizes": ["Small", "Medium", "Large"],
            },
            "Padded Stick": {
                "kinds": ["Blue", "Red"],
                "sizes": ["None"],
            },
        }

    dependencies = {}
    for item_name, item_rows in df.groupby("Item Description", dropna=True):
        item_name = str(item_name).strip()
        dependencies[item_name] = {
            "kinds": clean_option_values(item_rows["Kind"]),
            "sizes": clean_option_values(item_rows["Size/s"]),
        }
    return dependencies


ITEM_OPTIONS = options_html(
    get_dropdown_values("Item Description", ["Head Gear", "Padded Stick", "Body Vest"]),
    "Select item",
)
KIND_OPTIONS = options_html(
    get_dropdown_values("Kind", ["None", "Blue", "Red"]),
    "Select kind",
)
SIZE_OPTIONS = options_html(
    get_dropdown_values("Size/s", ["None", "Small", "Medium", "Large"]),
    "Select size",
)
BRAND_OPTIONS = options_html(
    get_dropdown_values("Brand", ["STIX"]),
    "Select brand",
)
LOCATION_OPTIONS = options_html(
    get_dropdown_values("Location", ["Stock Room 1"]),
    "Select location",
)
MONTH_OPTIONS = options_html(
    get_dropdown_values("Month", ["2025-07-01"]),
    "Select month/date",
)
ITEM_DEPENDENCIES_JSON = json.dumps(get_item_dependencies())


def page(result_html: str = "") -> bytes:
    """Return the frontend HTML page."""
    html = f"""
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>PLV-VTHK Tigers Inventory System</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{
            margin: 0;
            font-family: Arial, sans-serif;
            background: #f4f6f8;
            color: #1f2933;
        }}
        header {{
            background: #143d59;
            color: white;
            padding: 18px 28px;
        }}
        main {{
            width: min(980px, calc(100% - 32px));
            margin: 24px auto;
            display: grid;
            grid-template-columns: 1.2fr 0.8fr;
            gap: 18px;
        }}
        section {{
            background: white;
            border: 1px solid #d9e2ec;
            border-radius: 8px;
            padding: 20px;
        }}
        h1, h2 {{ margin: 0; }}
        h1 {{ font-size: 24px; }}
        h2 {{ font-size: 18px; margin-bottom: 16px; }}
        .subtitle {{ margin-top: 6px; color: #d9e2ec; }}
        label {{
            display: block;
            font-weight: bold;
            margin-bottom: 6px;
        }}
        input, select {{
            width: 100%;
            padding: 10px;
            border: 1px solid #bcccdc;
            border-radius: 6px;
            font-size: 14px;
        }}
        .grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 14px;
        }}
        .field {{ margin-bottom: 14px; }}
        button {{
            width: 100%;
            border: 0;
            border-radius: 6px;
            padding: 12px;
            background: #f5a623;
            color: #1f2933;
            font-weight: bold;
            cursor: pointer;
        }}
        .result {{
            border-left: 5px solid #f5a623;
            background: #fff8e6;
            padding: 14px;
            border-radius: 6px;
            line-height: 1.6;
        }}
        .badge {{
            display: inline-block;
            padding: 6px 10px;
            border-radius: 999px;
            font-weight: bold;
            margin-top: 6px;
        }}
        .functional {{ background: #d9f7e8; color: #166534; }}
        .risk {{ background: #ffe0e0; color: #991b1b; }}
        @media (max-width: 760px) {{
            main, .grid {{ grid-template-columns: 1fr; }}
        }}
    </style>
    <script>
        const itemDependencies = {ITEM_DEPENDENCIES_JSON};

        function replaceOptions(selectElement, values, firstLabel) {{
            selectElement.innerHTML = "";

            const firstOption = document.createElement("option");
            firstOption.value = "";
            firstOption.textContent = firstLabel;
            selectElement.appendChild(firstOption);

            values.forEach((value) => {{
                const option = document.createElement("option");
                option.value = value === "None" ? "" : value;
                option.textContent = value;
                selectElement.appendChild(option);
            }});
        }}

        function updateKindAndSize() {{
            const itemSelect = document.querySelector("[name='item_description']");
            const kindSelect = document.querySelector("[name='kind']");
            const sizeSelect = document.querySelector("[name='size']");
            const selectedItem = itemSelect.value;
            const dependencies = itemDependencies[selectedItem] || {{ kinds: [], sizes: [] }};

            replaceOptions(kindSelect, dependencies.kinds, "Select kind");
            replaceOptions(sizeSelect, dependencies.sizes, "Select size");
        }}

        window.addEventListener("DOMContentLoaded", () => {{
            const itemSelect = document.querySelector("[name='item_description']");
            itemSelect.addEventListener("change", updateKindAndSize);
            updateKindAndSize();
        }});
    </script>
</head>
<body>
    <header>
        <h1>PLV-VTHK Tigers Equipment Inventory System</h1>
        <div class="subtitle">Categorizes equipment as Functional or High-Risk</div>
    </header>
    <main>
        <section>
            <h2>Equipment Details</h2>
            <form method="post" action="/predict">
                <div class="grid">
                    <div class="field">
                        <label>Item Description</label>
                        <select name="item_description" required>
                            {ITEM_OPTIONS}
                        </select>
                    </div>
                    <div class="field">
                        <label>Kind</label>
                        <select name="kind">
                            <option value="">Select item first</option>
                        </select>
                    </div>
                    <div class="field">
                        <label>Size/s</label>
                        <select name="size">
                            <option value="">Select item first</option>
                        </select>
                    </div>
                    <div class="field">
                        <label>Quantity</label>
                        <input name="quantity" type="number" min="0" placeholder="Example: 6" required>
                    </div>
                    <div class="field">
                        <label>Brand</label>
                        <select name="brand" required>
                            {BRAND_OPTIONS}
                        </select>
                    </div>
                    <div class="field">
                        <label>Location</label>
                        <select name="location" required>
                            {LOCATION_OPTIONS}
                        </select>
                    </div>
                    <div class="field">
                        <label>Month/Date</label>
                        <input name="month" type="date" required>
                    </div>
                    <div class="field">
                        <label>Serial Number</label>
                        <select name="serial_number">
                            <option value="">No serial number</option>
                            <option value="available">Has serial number</option>
                        </select>
                    </div>
                </div>
                <button type="submit">Predict Equipment Status</button>
            </form>
        </section>
        <section>
            <h2>Prediction Output</h2>
            {result_html or '<p>Submit equipment details to display the prediction.</p>'}
        </section>
    </main>
</body>
</html>
"""
    return html.encode("utf-8")


def predict_from_form(form: dict[str, list[str]]) -> str:
    """Prepare user input, run the model, and format the output."""
    features = build_input_frame(
        item_description=form.get("item_description", [""])[0],
        kind=form.get("kind", ["None"])[0],
        size=form.get("size", ["None"])[0],
        quantity=int(form.get("quantity", ["0"])[0]),
        brand=form.get("brand", [""])[0],
        location=form.get("location", [""])[0],
        month=form.get("month", [""])[0],
        serial_number=form.get("serial_number", [""])[0],
    )
    condition = MODEL.predict(features)[0]
    risk_status = condition_to_risk_status(condition)
    badge_class = "functional" if risk_status == "Functional" else "risk"

    probabilities = ""
    if hasattr(MODEL, "predict_proba"):
        probability_parts = []
        for class_name, probability in zip(MODEL.classes_, MODEL.predict_proba(features)[0]):
            probability_parts.append(f"{escape(str(class_name))}: {probability:.4f}")
        probabilities = "<br>".join(probability_parts)

    return f"""
<div class="result">
    <strong>Model Prediction:</strong> {escape(str(condition))}<br>
    <strong>Final Category:</strong><br>
    <span class="badge {badge_class}">{escape(risk_status)}</span>
    <p><strong>Class Probabilities:</strong><br>{probabilities}</p>
</div>
"""


class InventoryHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(page())

    def do_POST(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length).decode("utf-8")
        form = parse_qs(body)

        try:
            result_html = predict_from_form(form)
        except Exception as error:
            result_html = f'<div class="result"><strong>Error:</strong> {escape(str(error))}</div>'

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(page(result_html))

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the inventory web system.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), InventoryHandler)
    print(f"Inventory web system running at http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
