from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml.model import SymptomNaiveBayesClassifier
from ml.preprocessing import normalize_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KAGGLE_DIR = PROJECT_ROOT / "data" / "kaggle"
DEFAULT_DATASET_PATH = DEFAULT_KAGGLE_DIR / "dataset.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "ml" / "artifacts" / "model.json"
DEFAULT_EVAL_PATH = PROJECT_ROOT / "ml" / "artifacts" / "evaluation.json"
DEFAULT_CONDITIONS_PATH = PROJECT_ROOT / "ml" / "artifacts" / "conditions.json"

_DISEASE_NAME_ALIASES = {
    "Dimorphic hemorrhoids(piles)": "Dimorphic hemmorhoids(piles)",
}

_URGENCY_KEYWORDS = ("hospital", "emergency", "doctor", "check up", "medication", "consult")


def load_kaggle_condition_metadata(kaggle_dir: Path = DEFAULT_KAGGLE_DIR) -> dict[str, dict[str, Any]]:
    descriptions: dict[str, str] = {}
    desc_path = kaggle_dir / "symptom_Description.csv"
    if desc_path.exists():
        with desc_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                name = row["Disease"].strip()
                canonical = _DISEASE_NAME_ALIASES.get(name, name)
                descriptions[canonical] = row["Description"].strip()

    precautions_map: dict[str, list[str]] = {}
    prec_path = kaggle_dir / "symptom_precaution.csv"
    if prec_path.exists():
        with prec_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                name = row["Disease"].strip()
                canonical = _DISEASE_NAME_ALIASES.get(name, name)
                items = [
                    row[f"Precaution_{i}"].strip()
                    for i in range(1, 5)
                    if row.get(f"Precaution_{i}") and row[f"Precaution_{i}"].strip()
                ]
                precautions_map[canonical] = items

    all_names = sorted(set(descriptions.keys()) | set(precautions_map.keys()))
    metadata: dict[str, dict[str, Any]] = {}
    for name in all_names:
        precautions = precautions_map.get(name, [])
        joined_prec = "; ".join(precautions)
        lower_prec = joined_prec.lower()
        urgency = (
            "Prompt Medical Advice Recommended"
            if any(k in lower_prec for k in ("hospital", "consult", "medication", "doctor"))
            else "Self-Care / Routine"
        )
        metadata[name] = {
            "name": name,
            "category": "Kaggle Clinical Condition",
            "urgency": urgency,
            "description": descriptions.get(name, ""),
            "guidance": f"Recommended precautions: {joined_prec}." if joined_prec else "",
        }
    return metadata


def load_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
) -> tuple[list[list[str]], list[str], dict[str, dict[str, Any]]]:
    dataset_path = Path(dataset_path)
    if dataset_path.suffix.lower() == ".json":
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        samples = [list(item["symptoms"]) for item in data["samples"]]
        labels = [str(item["condition"]) for item in data["samples"]]
        condition_meta = {item["name"]: item for item in data["conditions"]}
        return samples, labels, condition_meta

    samples: list[list[str]] = []
    labels: list[str] = []
    with dataset_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            disease = row["Disease"].strip()
            row_symptoms = [
                normalize_text(val)
                for key, val in row.items()
                if key != "Disease" and val and normalize_text(val)
            ]
            if disease and row_symptoms:
                samples.append(row_symptoms)
                labels.append(disease)

    condition_meta = load_kaggle_condition_metadata(dataset_path.parent)
    return samples, labels, condition_meta


def deduplicate_samples(
    samples: list[list[str]],
    labels: list[str],
) -> tuple[list[list[str]], list[str]]:
    seen: set[tuple[str, tuple[str, ...]]] = set()
    unique_samples: list[list[str]] = []
    unique_labels: list[str] = []
    for sample, label in zip(samples, labels):
        key = (label, tuple(sorted(sample)))
        if key not in seen:
            seen.add(key)
            unique_samples.append(sample)
            unique_labels.append(label)
    return unique_samples, unique_labels


def stratified_split(
    samples: list[list[str]],
    labels: list[str],
    test_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[list[list[str]], list[list[str]], list[str], list[str]]:
    rng = random.Random(seed)
    by_class: dict[str, list[list[str]]] = defaultdict(list)
    for sample, label in zip(samples, labels):
        by_class[label].append(sample)

    X_train, X_test, y_train, y_test = [], [], [], []
    for label in sorted(by_class.keys()):
        cls_samples = list(by_class[label])
        rng.shuffle(cls_samples)
        n_test = max(1, round(len(cls_samples) * test_ratio))
        test_slice = cls_samples[:n_test]
        train_slice = cls_samples[n_test:]
        for item in train_slice:
            X_train.append(item)
            y_train.append(label)
        for item in test_slice:
            X_test.append(item)
            y_test.append(label)

    return X_train, X_test, y_train, y_test


def compute_classification_metrics(
    y_true: list[str],
    y_pred: list[str],
    y_top3: list[list[str]],
    classes: list[str],
) -> dict[str, Any]:
    total = len(y_true)
    top1_correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    top3_correct = sum(1 for yt, topk in zip(y_true, y_top3) if yt in topk)

    per_class: dict[str, dict[str, float | int]] = {}
    precisions, recalls, f1s = [], [], []

    for cls_name in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls_name and yp == cls_name)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls_name and yp == cls_name)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls_name and yp != cls_name)
        support = sum(1 for yt in y_true if yt == cls_name)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        per_class[cls_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "support": support,
        }

    return {
        "test_samples": total,
        "top1_accuracy": round(top1_correct / total, 4) if total else 0.0,
        "top3_accuracy": round(top3_correct / total, 4) if total else 0.0,
        "macro_precision": round(sum(precisions) / len(classes), 4),
        "macro_recall": round(sum(recalls) / len(classes), 4),
        "macro_f1": round(sum(f1s) / len(classes), 4),
        "per_class": per_class,
    }


def train_and_evaluate(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    eval_path: Path = DEFAULT_EVAL_PATH,
    conditions_path: Path = DEFAULT_CONDITIONS_PATH,
    alpha: float = 1.0,
    temperature: float = 2.6,
) -> dict[str, Any]:
    samples, labels, condition_meta = load_dataset(dataset_path)
    unique_samples, unique_labels = deduplicate_samples(samples, labels)
    X_train, X_test, y_train, y_test = stratified_split(
        unique_samples, unique_labels, test_ratio=0.25, seed=42
    )

    eval_model = SymptomNaiveBayesClassifier(alpha=alpha, temperature=temperature)
    eval_model.fit(X_train, y_train)

    y_pred = eval_model.predict_batch(X_test)
    y_top3 = eval_model.predict_top_k_labels(X_test, k=3)
    metrics = compute_classification_metrics(y_test, y_pred, y_top3, eval_model.classes)

    # Refit production artifact on all dataset samples after deduplicated validation.
    prod_model = SymptomNaiveBayesClassifier(alpha=alpha, temperature=temperature)
    prod_model.fit(samples, labels)
    prod_model.save(model_path)

    conditions_path.parent.mkdir(parents=True, exist_ok=True)
    conditions_path.write_text(json.dumps(condition_meta, indent=2), encoding="utf-8")

    report = {
        "dataset_source": "Kaggle: itachi9604/disease-symptom-description-dataset",
        "model_type": "Multinomial Naive Bayes (IDF-weighted, Laplace smoothing)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "hyperparameters": {
            "alpha": alpha,
            "temperature": temperature,
            "split_strategy": "deduplicated_stratified_75_25_seed_42",
        },
        "dataset_summary": {
            "total_samples": len(samples),
            "unique_profiles": len(unique_samples),
            "train_unique_profiles": len(X_train),
            "test_unique_profiles": len(X_test),
            "num_conditions": len(prod_model.classes),
            "vocabulary_size": len(prod_model.vectorizer.vocabulary),
        },
        "validation_metrics": metrics,
    }

    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = train_and_evaluate()
    ds = summary["dataset_summary"]
    vm = summary["validation_metrics"]
    print("=== HealthTrack AI Kaggle Model Training & Evaluation ===")
    print(f"Dataset        : {summary['dataset_source']}")
    print(f"Total Samples  : {ds['total_samples']} ({ds['unique_profiles']} unique profiles)")
    print(f"Eval Split     : {ds['train_unique_profiles']} train / {ds['test_unique_profiles']} test unique profiles")
    print(f"Conditions     : {ds['num_conditions']} | Vocabulary: {ds['vocabulary_size']} symptoms")
    print(f"Top-1 Accuracy : {vm['top1_accuracy'] * 100:.1f}%")
    print(f"Top-3 Accuracy : {vm['top3_accuracy'] * 100:.1f}%")
    print(f"Macro F1-Score : {vm['macro_f1'] * 100:.1f}%")
    print(f"Saved model to : {DEFAULT_MODEL_PATH}")
    print(f"Saved report to: {DEFAULT_EVAL_PATH}")
