from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "ann_rank_model.joblib"
app = Flask(__name__)

def load_model():
    if not MODEL_PATH.exists():
        # Train/download on first launch so the project is runnable after setup.
        from train_model import train
        train()
    return joblib.load(MODEL_PATH)

model = load_model()
CATEGORIES = ["Moisturizer", "Cleanser", "Treatment", "Face Mask", "Eye cream", "Sunscreen", "Other"]

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None
    submitted = {}
    if request.method == "POST":
        submitted = request.form.to_dict()
        try:
            category = request.form.get("category", "").strip()
            if not category:
                raise ValueError("Please select a product category.")
            price_text = request.form.get("price", "").strip()
            if not price_text:
                raise ValueError("Please enter a product price.")
            price = float(price_text)
            if price < 0 or price > 10000:
                raise ValueError("Price must be between 0 and 10,000.")
            row = {
                "Label": category,
                "Price": price,
                "Combination": int(request.form.get("Combination") == "on"),
                "Dry": int(request.form.get("Dry") == "on"),
                "Normal": int(request.form.get("Normal") == "on"),
                "Oily": int(request.form.get("Oily") == "on"),
                "Sensitive": int(request.form.get("Sensitive") == "on"),
            }
            if sum(row[k] for k in ["Combination","Dry","Normal","Oily","Sensitive"]) == 0:
                raise ValueError("Select at least one skin type.")
            X = pd.DataFrame([row], columns=model.feature_names_in_)
            prediction = round(float(model.predict(X)[0]), 2)
            prediction = max(0.0, min(5.0, prediction))
        except ValueError as exc:
            error = str(exc)
        except Exception:
            error = "Could not generate a prediction. Check your inputs and try again."
    return render_template("index.html", categories=CATEGORIES, prediction=prediction,
                           error=error, submitted=submitted)

@app.route("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
