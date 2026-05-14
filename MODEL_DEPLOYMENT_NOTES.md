# Model Saving and Deployment Preparation

## A. Saved/Exported Model

The trained final model is exported after running:

```powershell
python inventory_ml_model.py
```

Saved model file:

```text
outputs/inventory_condition_model.joblib
```

## B. Model Input/Output Format

The model predicts the target variable:

```text
Condition_Status
```

Possible outputs:

```text
Mixed
Serviceable
Unserviceable
```

Required model input columns:

```text
Item Description
Kind
Size/s
Quantity
Brand
Location
Month_Number
Year
Has_Serial_Number
```

For easier documentation, the training script also exports:

```text
outputs/model_input_output_format.json
```

## C. Script for Model Access

Use this prediction script to access the saved model from the terminal:

```powershell
python predict_inventory_condition.py --item-description "Head Gear" --kind Blue --size Medium --quantity 6 --brand STIX --location "Stock Room 1" --month 2025-07-01
```

The script prints:

```text
Prediction
Class probabilities
```

# System Integration

## A. Integrated Model

The integrated web system script is:

```text
inventory_web_system.py
```

It loads the trained model from:

```text
outputs/inventory_condition_model.joblib
```

## B. Data Flow

The system follows this flow:

```text
User input or batch file
Inventory feature preparation
Saved ML model
Predicted condition status
Functional or High-Risk category
Web page prediction display
```

## C. User Input Handling and Output Display

Run the web system:

```powershell
python inventory_web_system.py
```

Open in the browser:

```text
http://127.0.0.1:8000
```

The web form accepts:

```text
Item Description
Kind
Size/s
Quantity
Brand
Location
Month/Date
Serial Number
```

It displays:

```text
Model Condition: Serviceable, Mixed, or Unserviceable
Final Category: Functional or High-Risk
Class Probabilities
```

The terminal prediction script is still available for testing:

```powershell
python predict_inventory_condition.py --item-description "Head Gear" --kind Blue --size Medium --quantity 6 --brand STIX --location "Stock Room 1" --month 2025-07-01
```

Batch predictions can also be generated:

```powershell
python predict_inventory_condition.py --input-file outputs/Cleaned_Tigers_Inventory.csv
```

## D. Functionality Testing

The system can be tested by opening the local web app, entering equipment details,
and checking that:

```text
Model Condition
Functional or High-Risk category
Class probabilities
```

are displayed on the page.
