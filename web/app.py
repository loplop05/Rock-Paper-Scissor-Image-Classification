from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory
from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.rps_pipeline import build_model, PREPROCESS, digest
PHASE3_DIR = ROOT / "Phase3"
MODEL_PATH = PHASE3_DIR / "RPS_Final_Model.pt"
REPORT_PATH = ROOT / "docs" / "RPS_Final_Report_Ammar.pdf"
NOTEBOOK_PATH = PHASE3_DIR / "RPS_Phase3_Final_Colab.ipynb"
ZIP_PATH = ROOT / "RPS_Phase3_Complete.zip"
CLASS_NAMES = ["paper", "rock", "scissors"]
IMAGE_SIZE = (64, 64)
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
SAMPLE_DIR = ROOT / "web" / "static" / "samples"


def load_model() -> tuple[nn.Module, dict]:
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    assert checkpoint["classes"] == CLASS_NAMES
    assert tuple(checkpoint["image_size"]) == IMAGE_SIZE
    model = build_model(checkpoint["dropout_rate"], checkpoint["batch_norm"], checkpoint["extra_block"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def load_results() -> tuple[dict, list[dict], list[str], list[dict]]:
    metrics = {}
    per_class = {}
    with (PHASE3_DIR / "Evaluation_Results.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["class"] == "overall":
                metrics[row["metric"]] = float(row["value"])
            elif row["class"] == "macro avg" and row["metric"] == "f1_score":
                metrics["macro_f1"] = float(row["value"])
            elif row["class"] in CLASS_NAMES and row["metric"] in {"precision", "recall", "f1_score"}:
                class_name = row["class"]
                per_class.setdefault(class_name, {"class": class_name})[row["metric"]] = float(row["value"])

    with (PHASE3_DIR / "Confusion_Matrix.csv").open(encoding="utf-8") as file:
        rows = list(csv.reader(file))
    matrix_labels = rows[0][1:]
    matrix = [
        {"actual": row[0], "values": [int(value) for value in row[1:]]}
        for row in rows[1:]
    ]
    return metrics, list(per_class.values()), matrix_labels, matrix


MODEL, CHECKPOINT = load_model()
LOCK = json.loads((PHASE3_DIR / "selection_lock.json").read_text())
TEST_METRICS = json.loads((PHASE3_DIR / "test_metrics.json").read_text())
assert digest(MODEL_PATH) == LOCK["checkpoint_sha256"] == TEST_METRICS["checkpoint_sha256"]
assert CHECKPOINT["manifest_sha256"] == LOCK["manifest_sha256"] == TEST_METRICS["manifest_sha256"]
BASELINE = json.loads((ROOT / "notebooks/results/selection.json").read_text())
MISTAKES = [(CLASSES[i], CLASSES[j], value) for i, row in enumerate(TEST_METRICS["confusion_matrix"])
            for j, value in enumerate(row) if i != j and value > 0]
MISTAKES.sort(key=lambda item: item[2], reverse=True)
METRICS, PER_CLASS, MATRIX_LABELS, MATRIX = load_results()


def load_sample_predictions() -> list[dict]:
    predictions = []
    for expected in CLASS_NAMES:
        image_path = SAMPLE_DIR / f"{expected}.png"
        if not image_path.exists():
            continue
        image = Image.open(image_path).convert("RGB")
        with torch.no_grad():
            probabilities = torch.softmax(MODEL(PREPROCESS(image).unsqueeze(0)), dim=1)[0]
        predicted_index = int(probabilities.argmax())
        predictions.append({
            "expected": expected,
            "predicted": CLASS_NAMES[predicted_index],
            "confidence": round(float(probabilities[predicted_index]), 4),
            "correct": CLASS_NAMES[predicted_index] == expected,
        })
    return predictions


SAMPLE_PREDICTIONS = load_sample_predictions()

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


@app.get("/")
def home():
    return render_template(
        "index.html",
        metrics=METRICS,
        per_class=PER_CLASS,
        matrix_labels=MATRIX_LABELS,
        matrix=MATRIX,
        checkpoint=CHECKPOINT,
        sample_predictions=SAMPLE_PREDICTIONS,
        baseline=BASELINE,
        selection=LOCK,
        mistakes=MISTAKES,
    )


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "model": CHECKPOINT["model_name"], "classes": CLASS_NAMES})


@app.post("/predict")
def predict():
    uploaded_file = request.files.get("image")
    if uploaded_file is None or uploaded_file.filename == "":
        return jsonify({"error": "Please choose an image first."}), 400
    if not (uploaded_file.mimetype or "").startswith("image/"):
        return jsonify({"error": "Only image files are supported."}), 415

    try:
        image = Image.open(uploaded_file.stream).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return jsonify({"error": "The uploaded file is not a valid image."}), 400

    image_tensor = PREPROCESS(image).unsqueeze(0)
    with torch.no_grad():
        probabilities = torch.softmax(MODEL(image_tensor), dim=1)[0]
    confidence, predicted_index = probabilities.max(dim=0)

    return jsonify({
        "class": CLASS_NAMES[predicted_index.item()],
        "confidence": round(confidence.item(), 4),
        "probabilities": {
            name: round(probabilities[index].item(), 4)
            for index, name in enumerate(CLASS_NAMES)
        },
    })


@app.get("/assets/<path:filename>")
def assets(filename: str):
    return send_from_directory(PHASE3_DIR, filename)


@app.get("/report")
def report():
    return send_file(REPORT_PATH, as_attachment=False)


@app.get("/notebook")
def notebook():
    return send_file(NOTEBOOK_PATH, as_attachment=True)


@app.get("/download")
def download():
    return send_file(ZIP_PATH, as_attachment=True)


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify({"error": "The image must be smaller than 8 MB."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
