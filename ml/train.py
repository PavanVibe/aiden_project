"""Training and evaluation pipeline for the HealthTrack AI symptom classifier."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml.model import SymptomNaiveBayesClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "symptoms_dataset.json"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "ml" / "artifacts" / "model.json"
DEFAULT_EVAL_PATH = PROJECT_ROOT / "ml" / "artifacts" / "evaluation.json"


def load_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> tuple[list[list[str]], list[str], dict[str, dict[str, Any]]]:
    """Load labeled symptom samples and condition metadata from JSON."""
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    samples = [list(item["symptoms"]) for item in data["samples"]]
    labels = [str(item["condition"]) for item in data["samples"]]
    condition_meta = {item["name"]: item for item in data["conditions"]}
    return samples, labels, condition_meta


def stratified_split(
    samples: list[list[str]],
    labels: list[str],
    test_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[list[list[str]], list[list[str]], list[str], list[str]]:
    """Split samples into stratified train and test sets preserving class balance."""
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
    """Compute top-1 accuracy, top-3 accuracy, macro F1, and per-class scores."""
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
    alpha: float = 1.0,
    temperature: float = 2.6,
) -> dict[str, Any]:
    """Run stratified evaluation, fit final model on full dataset, and save artifacts."""
    samples, labels, _ = load_dataset(dataset_path)
    X_train, X_test, y_train, y_test = stratified_split(samples, labels, test_ratio=0.25, seed=42)

    eval_model = SymptomNaiveBayesClassifier(alpha=alpha, temperature=temperature)
    eval_model.fit(X_train, y_train)

    y_pred = eval_model.predict_batch(X_test)
    y_top3 = eval_model.predict_top_k_labels(X_test, k=3)
    metrics = compute_classification_metrics(y_test, y_pred, y_top3, eval_model.classes)

    # Refit production artifact on all mock samples after recording held-out validation metrics
    prod_model = SymptomNaiveBayesClassifier(alpha=alpha, temperature=temperature)
    prod_model.fit(samples, labels)
    prod_model.save(model_path)

    report = {
        "model_type": "Multinomial Naive Bayes (IDF-weighted, Laplace smoothing)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "hyperparameters": {
            "alpha": alpha,
            "temperature": temperature,
            "split_strategy": "stratified_75_25_seed_42",
        },
        "dataset_summary": {
            "total_samples": len(samples),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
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
    print("=== HealthTrack AI Model Training & Evaluation ===")
    print(f"Samples: {ds['total_samples']} total ({ds['train_samples']} train / {ds['test_samples']} test)")
    print(f"Conditions: {ds['num_conditions']} | Vocabulary: {ds['vocabulary_size']} symptoms")
    print(f"Top-1 Accuracy : {vm['top1_accuracy'] * 100:.1f}%")
    print(f"Top-3 Accuracy : {vm['top3_accuracy'] * 100:.1f}%")
    print(f"Macro F1-Score : {vm['macro_f1'] * 100:.1f}%")
    print(f"Saved model to : {DEFAULT_MODEL_PATH}")
    print(f"Saved report to: {DEFAULT_EVAL_PATH}")
