"""Multinomial Naive Bayes symptom classifier implemented with NumPy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ml.preprocessing import SymptomVectorizer, extract_symptoms


class PredictionUnavailableError(RuntimeError):
    """Raised when the model cannot produce a reliable condition prediction."""

    def __init__(self, message: str = "Unable to predict conditions at this time"):
        super().__init__(message)


class SymptomNaiveBayesClassifier:
    """
    Multinomial Naive Bayes classifier for mapping patient symptoms to conditions.

    Uses IDF-weighted symptom vectors with Laplace smoothing and temperature-scaled
    posterior probabilities so differential diagnoses retain informative confidence scores.
    """

    def __init__(self, alpha: float = 1.0, temperature: float = 2.6):
        if alpha <= 0:
            raise ValueError("Laplace smoothing parameter alpha must be positive.")
        if temperature <= 0:
            raise ValueError("Calibration temperature must be positive.")

        self.alpha = float(alpha)
        self.temperature = float(temperature)
        self.vectorizer = SymptomVectorizer()
        self.classes: list[str] = []
        self.class_log_prior: np.ndarray = np.array([])
        self.feature_log_prob: np.ndarray = np.array([])
        self.class_symptom_sets: dict[str, list[str]] = {}
        self.is_fitted: bool = False

    def fit(self, samples: list[list[str]], labels: list[str]) -> "SymptomNaiveBayesClassifier":
        """Fit the Naive Bayes model on lists of symptom tokens and condition labels."""
        if not samples or len(samples) != len(labels):
            raise ValueError("Training samples and labels must be non-empty and equal length.")

        X = self.vectorizer.fit(samples).transform(samples)
        unique_classes = sorted(set(labels))
        if len(unique_classes) < 3:
            raise ValueError("At least 3 distinct health conditions are required for training.")

        self.classes = unique_classes
        n_classes = len(unique_classes)
        n_features = X.shape[1]

        class_counts = np.zeros(n_classes, dtype=np.float64)
        feature_counts = np.zeros((n_classes, n_features), dtype=np.float64)
        symptom_sets: dict[str, set[str]] = {cls_name: set() for cls_name in unique_classes}

        class_to_idx = {cls_name: idx for idx, cls_name in enumerate(unique_classes)}
        for row_idx, label in enumerate(labels):
            cls_idx = class_to_idx[label]
            class_counts[cls_idx] += 1.0
            feature_counts[cls_idx] += X[row_idx]
            for sym in samples[row_idx]:
                symptom_sets[label].add(sym.lower().strip())

        self.class_log_prior = np.log(class_counts / len(labels))

        smoothed_fc = feature_counts + self.alpha
        smoothed_totals = smoothed_fc.sum(axis=1, keepdims=True)
        self.feature_log_prob = np.log(smoothed_fc / smoothed_totals)
        self.class_symptom_sets = {
            cls_name: sorted(syms) for cls_name, syms in symptom_sets.items()
        }
        self.is_fitted = True
        return self

    def _compute_log_posteriors(self, feature_vector: np.ndarray) -> np.ndarray:
        """Compute joint log-likelihoods for a single (V,) feature vector."""
        if not self.is_fitted:
            raise PredictionUnavailableError()
        return self.class_log_prior + (self.feature_log_prob @ feature_vector)

    def predict_proba_vector(self, symptom_tokens: list[str]) -> np.ndarray:
        """Return calibrated probability vector over self.classes for canonical tokens."""
        if not self.is_fitted:
            raise PredictionUnavailableError()

        X = self.vectorizer.transform([symptom_tokens])
        if float(X.sum()) <= 0.0:
            raise PredictionUnavailableError()

        log_posteriors = self._compute_log_posteriors(X[0])
        scaled = log_posteriors / self.temperature
        # Subtract max for numerical stability before exponentiating
        shifted = scaled - np.max(scaled)
        probs = np.exp(shifted)
        total = float(np.sum(probs))
        if not np.isfinite(total) or total <= 0.0:
            raise PredictionUnavailableError()
        return probs / total

    def predict(
        self,
        raw_input: str | Iterable[str],
        top_k: int = 5,
    ) -> dict[str, Any]:
        """
        Predict top candidate health conditions and confidence scores from user input.

        Raises:
            PredictionUnavailableError: If the model is unfitted, no known symptoms
            can be extracted from the input, or prediction fails numerically.
        """
        if not self.is_fitted or not self.classes:
            raise PredictionUnavailableError()

        matched_symptoms, unrecognized = extract_symptoms(
            raw_input, self.vectorizer.vocabulary
        )
        if not matched_symptoms:
            raise PredictionUnavailableError()

        probs = self.predict_proba_vector(matched_symptoms)
        if np.any(np.isnan(probs)) or len(probs) < 3:
            raise PredictionUnavailableError()

        k = max(3, min(top_k, len(self.classes)))
        ranked_indices = np.argsort(probs)[::-1][:k]

        predictions: list[dict[str, Any]] = []
        matched_set = set(matched_symptoms)
        for idx in ranked_indices:
            condition = self.classes[int(idx)]
            score = float(probs[int(idx)])
            condition_known_syms = set(self.class_symptom_sets.get(condition, []))
            overlapping = [sym for sym in matched_symptoms if sym in condition_known_syms]
            predictions.append(
                {
                    "condition": condition,
                    "confidence": round(score, 4),
                    "confidence_percent": round(score * 100.0, 1),
                    "matching_symptoms": overlapping if overlapping else list(matched_set)[:1],
                }
            )

        return {
            "matched_symptoms": matched_symptoms,
            "unrecognized_inputs": unrecognized,
            "predictions": predictions,
        }

    def predict_batch(self, samples: list[list[str]]) -> list[str]:
        """Return top-1 predicted class label for each canonical symptom list."""
        if not self.is_fitted:
            raise PredictionUnavailableError()
        results: list[str] = []
        for sample in samples:
            probs = self.predict_proba_vector(sample)
            results.append(self.classes[int(np.argmax(probs))])
        return results

    def predict_top_k_labels(self, samples: list[list[str]], k: int = 3) -> list[list[str]]:
        """Return top-k predicted class labels for each canonical symptom list."""
        if not self.is_fitted:
            raise PredictionUnavailableError()
        results: list[list[str]] = []
        for sample in samples:
            probs = self.predict_proba_vector(sample)
            top_indices = np.argsort(probs)[::-1][:k]
            results.append([self.classes[int(idx)] for idx in top_indices])
        return results

    def save(self, filepath: str | Path) -> Path:
        """Persist trained model weights and metadata as JSON."""
        if not self.is_fitted:
            raise ValueError("Cannot save an unfitted model.")
        target = Path(filepath)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": "SymptomNaiveBayesClassifier",
            "alpha": self.alpha,
            "temperature": self.temperature,
            "classes": self.classes,
            "class_log_prior": self.class_log_prior.tolist(),
            "feature_log_prob": self.feature_log_prob.tolist(),
            "class_symptom_sets": self.class_symptom_sets,
            "vectorizer": self.vectorizer.to_dict(),
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, filepath: str | Path) -> "SymptomNaiveBayesClassifier":
        """Load a previously saved classifier from a JSON artifact."""
        source = Path(filepath)
        if not source.exists():
            raise FileNotFoundError(f"Model artifact not found at {source}")
        payload = json.loads(source.read_text(encoding="utf-8"))
        model = cls(
            alpha=float(payload["alpha"]),
            temperature=float(payload["temperature"]),
        )
        model.classes = list(payload["classes"])
        model.class_log_prior = np.array(payload["class_log_prior"], dtype=np.float64)
        model.feature_log_prob = np.array(payload["feature_log_prob"], dtype=np.float64)
        model.class_symptom_sets = {
            k: list(v) for k, v in payload.get("class_symptom_sets", {}).items()
        }
        model.vectorizer = SymptomVectorizer.from_dict(payload["vectorizer"])
        model.is_fitted = True
        return model
