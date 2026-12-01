from __future__ import annotations

from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from src.preprocessing import load_customer_csv
from src.service import analyze_dataset, dataset_overview

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Mall_Customers.csv"
MAX_UPLOAD_BYTES = 16 * 1024 * 1024

app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "web" / "templates"),
    static_folder=str(PROJECT_ROOT / "web" / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.json.sort_keys = False


def load_sample_dataset() -> pd.DataFrame:
    if not SAMPLE_DATA_PATH.is_file():
        raise FileNotFoundError(
            f"The bundled sample dataset is missing: {SAMPLE_DATA_PATH}"
        )
    return pd.read_csv(SAMPLE_DATA_PATH)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/sample")
def sample_overview():
    return jsonify(dataset_overview(load_sample_dataset(), "Mall_Customers.csv"))


@app.post("/api/analyze")
def analyze():
    uploaded_file = request.files.get("file")
    if uploaded_file is None or not uploaded_file.filename:
        dataset = load_sample_dataset()
        source_name = "Mall_Customers.csv"
    else:
        try:
            dataset = load_customer_csv(uploaded_file.stream)
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        source_name = Path(uploaded_file.filename.replace("\\", "/")).name

    try:
        result = analyze_dataset(
            dataset=dataset,
            features=request.form.getlist("features"),
            algorithm=request.form.get("algorithm", "kmeans"),
            parameters=request.form,
            source_name=source_name,
        )
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    return jsonify(result)


@app.errorhandler(RequestEntityTooLarge)
def handle_upload_too_large(error):
    return jsonify({"error": "CSV uploads must be smaller than 16 MB."}), error.code


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
