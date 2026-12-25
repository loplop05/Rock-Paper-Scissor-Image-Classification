"""Focused integrity and Flask inference checks; never fits a model."""
from pathlib import Path
import io
import json
import sys

import nbformat
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.rps_pipeline import read_manifest, prepare_data, digest, CLASSES


def near_duplicate_review():
    rows = read_manifest()
    arrays = []
    for row in rows:
        with Image.open(ROOT / row["path"]) as image:
            arrays.append(np.asarray(image.convert("RGB").resize((32, 32)), dtype=np.float32).ravel() / 255)
    arrays = np.stack(arrays)
    nearest = []
    for i, row in enumerate(rows):
        if row["split"] == "train":
            continue
        reference = [j for j, other in enumerate(rows) if other["split"] == "train" or
                     (row["split"] == "test" and other["split"] == "validation")]
        distance = np.abs(arrays[reference] - arrays[i]).mean(1)
        j = reference[int(distance.argmin())]
        nearest.append({"query": row["path"], "reference": rows[j]["path"], "split": row["split"],
                        "mean_absolute_rgb_difference_32": float(distance.min())})
    nearest.sort(key=lambda row: row["mean_absolute_rgb_difference_32"])
    report = {"method": "Nearest 32x32 RGB mean absolute difference across splits; review aid, not proof of independence.",
              "flag_threshold": 0.005, "flagged_pairs": sum(r["mean_absolute_rgb_difference_32"] < 0.005 for r in nearest),
              "nearest_pairs": nearest[:12]}
    (ROOT / "dataset/near_duplicate_review.json").write_text(json.dumps(report, indent=2))
    print("Near-duplicate flags (MAE < 0.005):", report["flagged_pairs"], "minimum:", nearest[0])
    assert report["flagged_pairs"] == 0, "Review suspicious cross-split images before accepting results"


def main():
    prepare_data()  # Repeated regeneration must produce exactly the same persisted manifest.
    near_duplicate_review()
    if "--audit-only" in sys.argv:
        return
    for file in [ROOT / "notebooks/RPS_Phase2_Colab.ipynb", ROOT / "Phase3/RPS_Phase3_Final_Colab.ipynb"]:
        notebook = nbformat.read(file, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(file), "exec")
                assert cell.execution_count is not None
                assert not any(o.output_type == "error" for o in cell.outputs)
    lock = json.loads((ROOT / "Phase3/selection_lock.json").read_text())
    metrics = json.loads((ROOT / "Phase3/test_metrics.json").read_text())
    assert lock["checkpoint_sha256"] == digest(ROOT / "Phase3/RPS_Final_Model.pt") == metrics["checkpoint_sha256"]
    assert lock["manifest_sha256"] == metrics["manifest_sha256"] == digest(ROOT / "dataset/split_manifest.csv")
    truth, prediction = np.array(metrics["truth"]), np.array(metrics["prediction"])
    matrix = np.array(metrics["confusion_matrix"])
    assert np.array_equal(matrix.sum(1), [30, 30, 30])
    assert matrix.trace() == (truth == prediction).sum()
    assert metrics["accuracy"] == float(np.mean(truth == prediction))
    from web.app import app, PREPROCESS, MODEL, CHECKPOINT
    import torch
    client = app.test_client()
    for endpoint in ["/", "/api/health", "/report", "/notebook", "/download"]:
        response = client.get(endpoint)
        assert response.status_code == 200, (endpoint, response.status_code)
        response.close()
    assert client.post("/predict").status_code == 400
    assert client.post("/predict", data={"image": (io.BytesIO(b"bad"), "x.txt", "text/plain")}).status_code == 415
    assert client.post("/predict", data={"image": (io.BytesIO(b"bad"), "x.png", "image/png")}).status_code == 400
    assert client.post("/predict", data={"image": (io.BytesIO(b"x" * (8 * 1024 * 1024)), "x.png", "image/png")}).status_code == 413
    for label in CLASSES:
        row = next(r for r in read_manifest() if r["split"] == "train" and r["class"] == label)
        path = ROOT / row["path"]
        with Image.open(path) as image:
            tensor = PREPROCESS(image.convert("RGB")).unsqueeze(0)
        with torch.inference_mode():
            direct = MODEL(tensor).softmax(1)[0].tolist()
        response = client.post("/predict", data={"image": (io.BytesIO(path.read_bytes()), "gesture.png", "image/png")})
        assert response.status_code == 200
        actual = response.get_json()
        assert np.allclose([actual["probabilities"][name] for name in CLASSES], direct, atol=0.000051)
        assert actual["class"] == CLASSES[int(np.argmax(direct))]
    print("PASS: deterministic manifest, notebook syntax/outputs, metric arithmetic, checkpoint binding, Flask routes, upload errors and inference parity")


if __name__ == "__main__":
    main()
