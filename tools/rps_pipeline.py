"""Small, shared PyTorch pipeline. Notebooks embed this source for standalone Colab use."""
# SECTION: Setup
from pathlib import Path
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import json
import platform
import random
from urllib.request import urlretrieve
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path.cwd()
CLASSES = ["paper", "rock", "scissors"]  # Alphabetical ImageFolder mapping, fixed everywhere.
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PREPROCESS = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])
DATA = ROOT / "phase3_runtime_data"
MANIFEST = ROOT / "dataset" / "split_manifest.csv"
PHASE2 = ROOT / "notebooks" / "results"
PHASE3 = ROOT / "Phase3"


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)  # Tiny batches are faster without excessive CPU threads.


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_manifest():
    with MANIFEST.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


# SECTION: Dataset source, sequence grouping and integrity
def prepare_data():
    """Use the approved sources; never assign test sequences to training/validation."""
    DATA.mkdir(exist_ok=True)
    for directory, archive in [("rps", "rps.zip"), ("rps-test-set", "rps-test-set.zip")]:
        if not (DATA / directory).exists():
            target = DATA / archive
            if not target.exists():
                urlretrieve("https://storage.googleapis.com/download.tensorflow.org/data/" + archive, target)
            with ZipFile(target) as zipped:
                zipped.extractall(DATA)
    generator = random.Random(SEED)
    rows = []
    for label in CLASSES:
        train_groups = defaultdict(list)
        test_groups = defaultdict(list)
        for directory, groups in [("rps", train_groups), ("rps-test-set", test_groups)]:
            for path in sorted((DATA / directory / label).glob("*.png")):
                groups[path.stem.rsplit("-", 1)[0]].append(path)
        # Identical sequence prefixes in different official archives are conservatively related.
        available = sorted(set(train_groups) - set(test_groups))
        generator.shuffle(available)
        assert len(available) >= 3, (label, available)
        validation_group = available[0]
        partitions = {
            "train": [p for group in available[1:] for p in train_groups[group]],
            "validation": train_groups[validation_group],
            "test": [p for group in sorted(test_groups) for p in test_groups[group]],
        }
        for split, count in [("train", 140), ("validation", 30), ("test", 30)]:
            paths = partitions[split].copy()
            generator.shuffle(paths)
            assert len(paths) >= count
            for path in paths[:count]:
                with Image.open(path) as image:
                    rgb = image.convert("RGB")
                    pixels = hashlib.sha256(rgb.tobytes()).hexdigest()
                    resized = hashlib.sha256(np.asarray(rgb.resize((64, 64), Image.Resampling.BILINEAR)).tobytes()).hexdigest()
                rows.append({"split": split, "class": label, "label": str(CLASSES.index(label)),
                             "path": path.relative_to(ROOT).as_posix(),
                             "sequence": path.stem.rsplit("-", 1)[0], "sha256": digest(path),
                             "pixel_sha256": pixels, "resized_sha256": resized})
    # Fail closed: regenerate from sources and compare rather than silently changing a saved split.
    if MANIFEST.exists():
        assert rows == read_manifest(), "Saved manifest differs from seed-42 source selection. Investigate first."
    else:
        write_csv(MANIFEST, rows)
    for field in ["path", "sha256", "pixel_sha256", "resized_sha256"]:
        assert len({row[field] for row in rows}) == 600, f"Duplicate {field} in subset"
    groups = {split: {r["sequence"] for r in rows if r["split"] == split}
              for split in ["train", "validation", "test"]}
    assert not (groups["train"] & groups["validation"] or groups["train"] & groups["test"]
                or groups["validation"] & groups["test"]), "Sequence leakage"
    counts = dict(Counter(f"{r['split']}/{r['class']}" for r in rows))
    assert sorted(counts.values()) == [30] * 6 + [140] * 3
    audit = {"seed": SEED, "counts": counts, "groups": {k: sorted(v) for k, v in groups.items()},
             "manifest_sha256": digest(MANIFEST), "exact_file_and_pixel_duplicates": 0,
             "cross_split_sequence_overlap": 0,
             "limitation": "Filename sequence isolation is not proof of subject isolation or absence of all visual near-duplicates. Synthetic hands may share assets. Labels inherit source folders; contact sheets allow manual review."}
    write_json(ROOT / "dataset" / "audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)
    return audit


# SECTION: Load and inspect only train and validation during Phase 2
class GestureDataset(Dataset):
    def __init__(self, split, augmented=False):
        self.rows = [r for r in read_manifest() if r["split"] == split]
        self.images = []
        for row in self.rows:
            path = ROOT / row["path"]
            assert digest(path) == row["sha256"], f"Changed image: {path}"
            with Image.open(path) as image:
                self.images.append(PREPROCESS(image.convert("RGB")))
        self.augmentation = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1), fill=1.0),
        ]) if augmented else None
        assert len(self.rows) == {"train": 420, "validation": 90, "test": 90}[split]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image = self.images[index]
        if self.augmentation is not None:
            image = self.augmentation(image)
        return image, int(self.rows[index]["label"])


def inspect_preprocessing():
    dataset = GestureDataset("train")
    fig, axes = plt.subplots(3, 4, figsize=(9, 7))
    for label in range(3):
        indices = [i for i, row in enumerate(dataset.rows) if int(row["label"]) == label][:4]
        for column, index in enumerate(indices):
            image, target = dataset[index]
            assert image.shape == (3, 64, 64) and 0 <= image.min() <= image.max() <= 1
            axes[label, column].imshow(image.permute(1, 2, 0))
            axes[label, column].set_title(dataset.rows[index]["path"].split("/")[-1], fontsize=8)
            axes[label, column].axis("off")
    fig.suptitle("Training examples: source-folder labels paper, rock, scissors")
    fig.tight_layout()
    PHASE2.mkdir(parents=True, exist_ok=True)
    fig.savefig(PHASE2 / "training_examples.png", dpi=150)
    plt.close(fig)
    print("Class mapping:", dict(zip(CLASSES, range(3))), "RGB / 64x64 / [0,1] checked")


# SECTION: Simple CNN from scratch
def build_model(dropout_rate=0.0, batch_norm=False, extra_block=False):
    layers = []
    channels = [3, 16, 32, 64] if extra_block else [3, 16, 32]
    for incoming, outgoing in zip(channels[:-1], channels[1:]):
        layers.append(nn.Conv2d(incoming, outgoing, kernel_size=3, padding=1))
        if batch_norm:
            layers.append(nn.BatchNorm2d(outgoing))
        layers.extend([nn.ReLU(), nn.MaxPool2d(2)])
    side = 8 if extra_block else 16
    layers.extend([nn.Flatten(), nn.Linear(channels[-1] * side * side, 32), nn.ReLU()])
    if dropout_rate > 0:
        layers.append(nn.Dropout(dropout_rate))
    layers.append(nn.Linear(32, 3))  # Raw logits: CrossEntropyLoss applies log-softmax internally.
    return nn.Sequential(*layers)


# SECTION: Metrics, training loop and validation-only checkpoint selection
def evaluate(model, loader):
    model.eval()
    total_loss, truth, prediction, probabilities = 0.0, [], [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(DEVICE))
            total_loss += nn.functional.cross_entropy(logits, labels.to(DEVICE), reduction="sum").item()
            truth.extend(labels.tolist())
            prediction.extend(logits.argmax(1).cpu().tolist())
            probabilities.extend(logits.softmax(1).cpu().tolist())
    report = classification_report(truth, prediction, labels=[0, 1, 2], target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    return {"loss": total_loss / len(truth), "accuracy": float(np.mean(np.array(truth) == prediction)),
            "macro_f1": report["macro avg"]["f1-score"], "report": report,
            "confusion_matrix": confusion_matrix(truth, prediction, labels=[0, 1, 2]).tolist(),
            "truth": truth, "prediction": prediction, "probabilities": probabilities}


def selection_key(metrics):
    # Macro-F1 rewards all classes; minimum recall breaks ties before overall accuracy/loss.
    return (metrics["macro_f1"], min(metrics["report"][c]["recall"] for c in CLASSES),
            metrics["accuracy"], -metrics["loss"])


def train_candidate(config, output):
    seed_everything()  # Each candidate gets the same initial seed and loader shuffle seed.
    training = GestureDataset("train", augmented=config.get("augmentation", False))
    validation = GestureDataset("validation")
    loader = DataLoader(training, batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED), num_workers=0)
    val_loader = DataLoader(validation, batch_size=32, shuffle=False, num_workers=0)
    model = build_model(config.get("dropout", 0), config.get("batch_norm", False),
                        config.get("extra_block", False)).to(DEVICE)
    optimizer = (torch.optim.SGD(model.parameters(), lr=config["lr"], momentum=0.9)
                 if config["optimizer"] == "SGD" else torch.optim.Adam(model.parameters(), lr=config["lr"]))
    history, best, best_state, best_epoch = [], None, None, 0
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        loss_total, correct = 0.0, 0
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
        metrics = evaluate(model, val_loader)
        history.append({"epoch": epoch, "train_loss": loss_total / len(training),
                        "train_accuracy": correct / len(training), "validation_loss": metrics["loss"],
                        "validation_accuracy": metrics["accuracy"], "validation_macro_f1": metrics["macro_f1"]})
        if best is None or selection_key(metrics) > selection_key(best):
            best, best_state, best_epoch = metrics, copy.deepcopy(model.state_dict()), epoch
        print(f"{config['name']} epoch {epoch}: train loss={history[-1]['train_loss']:.4f}, "
              f"val loss={metrics['loss']:.4f}, accuracy={metrics['accuracy']:.2%}, F1={metrics['macro_f1']:.4f}", flush=True)
        if epoch >= 10 and epoch - best_epoch >= 8:
            break
    model.load_state_dict(best_state)
    assert evaluate(model, val_loader)["confusion_matrix"] == best["confusion_matrix"]
    record = {"config": config, "best_epoch": best_epoch, "epochs_executed": len(history),
              "validation": best, "history": history, "manifest_sha256": digest(MANIFEST)}
    write_json(output / f"{config['name']}.json", record)
    checkpoint = {"model_state_dict": {k: v.cpu() for k, v in best_state.items()}, "classes": CLASSES,
                  "image_size": [64, 64], "seed": SEED, "model_name": config["name"],
                  "optimizer": config["optimizer"], "learning_rate": config["lr"],
                  "momentum": 0.9 if config["optimizer"] == "SGD" else None, "batch_size": 32,
                  "best_epoch": best_epoch, "dropout_rate": config.get("dropout", 0),
                  "batch_norm": config.get("batch_norm", False), "extra_block": config.get("extra_block", False),
                  "manifest_sha256": digest(MANIFEST), "selection_rule": "validation macro F1, minimum recall, accuracy, loss"}
    output.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output / f"{config['name']}.pt")
    return record


# SECTION: Figures and validation experiment summaries
def plot_results(records, selected, directory):
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for record in records:
        h = record["history"]
        axes[0].plot([r["epoch"] for r in h], [r["validation_macro_f1"] for r in h], label=record["config"]["name"])
    axes[0].set(xlabel="Epoch", ylabel="Validation macro F1", ylim=(0, 1.03))
    axes[0].legend(fontsize=7)
    history = selected["history"]
    axes[1].plot([r["epoch"] for r in history], [r["train_loss"] for r in history], label="Train")
    axes[1].plot([r["epoch"] for r in history], [r["validation_loss"] for r in history], label="Validation")
    axes[1].axvline(selected["best_epoch"], color="gray", linestyle="--", label="Saved epoch")
    axes[1].set(xlabel="Epoch", ylabel="Cross-entropy loss", title=selected["config"]["name"])
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(directory / "training_validation_curves.png", dpi=150)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.bar([r["config"]["name"] for r in records], [r["validation"]["accuracy"] for r in records])
    axis.axhline(1 / 3, color="red", linestyle="--", label="33.33% chance")
    axis.set(ylabel="Validation accuracy", ylim=(0, 1.05))
    axis.tick_params(axis="x", labelrotation=15)
    axis.legend()
    fig.tight_layout()
    fig.savefig(directory / "validation_comparison.png", dpi=150)
    plt.close(fig)


def save_matrix(metrics, directory, prefix=""):
    directory.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(5, 4))
    matrix = metrics["confusion_matrix"]
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=30)
    for i in range(3):
        for j in range(3):
            axis.text(j, i, str(matrix[i][j]), ha="center", va="center")
    axis.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
             xlabel="Predicted", ylabel="Actual", title=prefix.replace("_", " ") + " confusion matrix")
    fig.tight_layout()
    fig.savefig(directory / (prefix + "confusion_matrix.png"), dpi=150)
    plt.close(fig)


def run_phase2():
    prepare_data()
    inspect_preprocessing()
    configs = [{"name": "sgd_baseline", "optimizer": "SGD", "lr": 0.01, "max_epochs": 30},
               {"name": "adam_baseline", "optimizer": "Adam", "lr": 0.001, "max_epochs": 30}]
    # Both configurations and the stopping rule are fixed before any experiment.
    records = [train_candidate(c, PHASE2 / "experiments") for c in configs]
    selected = max(records, key=lambda r: selection_key(r["validation"]))
    write_json(PHASE2 / "selection.json", selected)
    (PHASE2 / "rps_baseline.pt").write_bytes((PHASE2 / "experiments" / (selected["config"]["name"] + ".pt")).read_bytes())
    plot_results(records, selected, PHASE2)
    save_matrix(selected["validation"], PHASE2, "validation_")
    print("Phase 2 selected:", selected["config"], selected["validation"]["report"], flush=True)
    return selected


# SECTION: Phase 3 candidates and locked validation selection (no test access)
def run_phase3_selection():
    baseline = json.loads((PHASE2 / "selection.json").read_text())
    assert baseline["manifest_sha256"] == digest(MANIFEST)
    base = baseline["config"]
    configs = [dict(base, name="aug_dropout", augmentation=True, dropout=0.3),
               dict(base, name="aug_dropout_bn", augmentation=True, dropout=0.3, batch_norm=True),
               dict(base, name="aug_dropout_bn_conv3", augmentation=True, dropout=0.3, batch_norm=True, extra_block=True)]
    records = [baseline] + [train_candidate(c, PHASE3 / "experiments") for c in configs]
    selected = max(records, key=lambda r: selection_key(r["validation"]))
    source = (PHASE2 if selected is baseline else PHASE3) / "experiments" / (selected["config"]["name"] + ".pt")
    target = PHASE3 / "RPS_Final_Model.pt"
    target.write_bytes(source.read_bytes())
    lock = {"model": selected["config"]["name"], "checkpoint_sha256": digest(target),
            "manifest_sha256": digest(MANIFEST), "validation": selected["validation"],
            "best_epoch": selected["best_epoch"], "config": selected["config"],
            "prior_test_exposure": True,
            "limitation": "Earlier development reported 67/90 test accuracy. This revised test subset is not claimed completely untouched. No current candidate was ranked using test metrics."}
    write_json(PHASE3 / "selection_lock.json", lock)
    plot_results(records, selected, PHASE3 / "figures")
    write_csv(PHASE3 / "validation_comparison.csv", [
        {"model": r["config"]["name"], "best_epoch": r["best_epoch"],
         "accuracy": r["validation"]["accuracy"], "macro_f1": r["validation"]["macro_f1"],
         "minimum_recall": min(r["validation"]["report"][c]["recall"] for c in CLASSES)} for r in records])
    write_csv(PHASE3 / "Training_History.csv", [dict(model=r["config"]["name"], **h) for r in records for h in r["history"]])
    print("LOCKED before test:", lock["model"], lock["checkpoint_sha256"], flush=True)
    return lock


# SECTION: Final test evaluation after the model and split are locked
def final_test():
    lock = json.loads((PHASE3 / "selection_lock.json").read_text())
    target = PHASE3 / "RPS_Final_Model.pt"
    assert lock["checkpoint_sha256"] == digest(target) and lock["manifest_sha256"] == digest(MANIFEST)
    checkpoint = torch.load(target, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["dropout_rate"], checkpoint["batch_norm"], checkpoint["extra_block"]).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    # Re-running the final notebook reproduces the existing result, never trains another candidate here.
    dataset = GestureDataset("test")
    metrics = evaluate(model, DataLoader(dataset, batch_size=32, shuffle=False))
    write_json(PHASE3 / "test_metrics.json", dict(metrics, checkpoint_sha256=digest(target), manifest_sha256=digest(MANIFEST)))
    rows = [{"class": "overall", "metric": "test_accuracy", "value": metrics["accuracy"]},
            {"class": "overall", "metric": "test_loss", "value": metrics["loss"]},
            {"class": "overall", "metric": "correct_predictions", "value": sum(a == b for a, b in zip(metrics["truth"], metrics["prediction"]))},
            {"class": "overall", "metric": "incorrect_predictions", "value": sum(a != b for a, b in zip(metrics["truth"], metrics["prediction"]))}]
    for label in CLASSES + ["macro avg", "weighted avg"]:
        for metric, value in metrics["report"][label].items():
            rows.append({"class": label, "metric": metric.replace("-", "_"), "value": value})
    write_csv(PHASE3 / "Evaluation_Results.csv", rows)
    write_csv(PHASE3 / "Confusion_Matrix.csv", [dict(actual=c, **dict(zip(CLASSES, row))) for c, row in zip(CLASSES, metrics["confusion_matrix"])])
    predictions = []
    for row, truth, prediction, probabilities in zip(dataset.rows, metrics["truth"], metrics["prediction"], metrics["probabilities"]):
        predictions.append({"path": row["path"], "actual": CLASSES[truth], "predicted": CLASSES[prediction],
                            "confidence": max(probabilities), "correct": truth == prediction})
    write_csv(PHASE3 / "Test_Predictions.csv", predictions)
    save_matrix(metrics, PHASE3 / "figures")
    errors = [r for r in predictions if not r["correct"]]
    pairs = Counter((r["actual"], r["predicted"]) for r in errors)
    error_text = "# Error analysis\n\n" + lock["limitation"] + "\n\n"
    error_text += f"Errors: {len(errors)}/90. Confusion directions: {pairs.most_common()}.\n\n"
    error_text += "Confidence is uncalibrated softmax, not a guarantee. Possible causes (hypotheses): unseen poses, CGI asset differences, silhouette similarity, small 64x64 finger details. Real-photo performance has not been measured.\n\n"
    error_text += "| File | Actual | Predicted | Softmax |\n|---|---|---|---|\n"
    error_text += "\n".join(f"| {r['path']} | {r['actual']} | {r['predicted']} | {r['confidence']:.4f} |" for r in errors)
    (PHASE3 / "Error_Analysis.md").write_text(error_text, encoding="utf-8")
    if errors:
        fig, axes = plt.subplots(2, 3, figsize=(10, 6))
        for axis, row in zip(axes.flat, errors[:6]):
            with Image.open(ROOT / row["path"]) as image:
                axis.imshow(image.convert("RGB"))
            axis.set_title(f"{row['actual']} -> {row['predicted']} ({row['confidence']:.2f})")
        for axis in axes.flat:
            axis.axis("off")
        fig.tight_layout()
        fig.savefig(PHASE3 / "figures" / "error_examples.png", dpi=150)
        plt.close(fig)
    (PHASE3 / "Model_Architecture.txt").write_text(str(model), encoding="utf-8")
    print("FINAL test (no further tuning):", metrics["accuracy"], metrics["report"], flush=True)
    return metrics
