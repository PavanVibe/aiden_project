"""Unit tests for symptom preprocessing, ML classifier, and evaluation pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml.model import PredictionUnavailableError, SymptomNaiveBayesClassifier
from ml.preprocessing import extract_symptoms
from ml.train import DEFAULT_DATASET_PATH, load_dataset, train_and_evaluate


class TestMLPipeline(unittest.TestCase):
    """Tests for symptom normalization, Naive Bayes training, and inference."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.samples, cls.labels, _ = load_dataset(DEFAULT_DATASET_PATH)
        cls.classifier = SymptomNaiveBayesClassifier()
        cls.classifier.fit(cls.samples, cls.labels)

    def test_extract_symptoms_handles_synonyms_and_natural_language(self) -> None:
        vocab = self.classifier.vectorizer.vocabulary
        matched, unrecognized = extract_symptoms(
            "I have high temperature, throwing up, and stuffy nose",
            vocab,
        )
        self.assertIn("fever", matched)
        self.assertIn("vomiting", matched)
        self.assertIn("nasal congestion", matched)
        self.assertEqual(unrecognized, [])

    def test_extract_symptoms_returns_empty_for_unrecognized_input(self) -> None:
        vocab = self.classifier.vectorizer.vocabulary
        matched, unrecognized = extract_symptoms("asdfghjkl qwerty123", vocab)
        self.assertEqual(matched, [])
        self.assertEqual(unrecognized, ["asdfghjkl qwerty123"])

    def test_predict_returns_at_least_three_conditions_with_confidences(self) -> None:
        result = self.classifier.predict("fever, dry cough, fatigue", top_k=5)
        predictions = result["predictions"]
        self.assertGreaterEqual(len(predictions), 3)

        confidences = [item["confidence"] for item in predictions]
        self.assertEqual(confidences, sorted(confidences, reverse=True))
        for item in predictions:
            self.assertGreater(item["confidence"], 0.0)
            self.assertLessEqual(item["confidence"], 1.0)
            self.assertGreater(len(item["matching_symptoms"]), 0)

    def test_predict_raises_when_unfitted_or_unrecognized(self) -> None:
        unfitted = SymptomNaiveBayesClassifier()
        with self.assertRaises(PredictionUnavailableError) as ctx:
            unfitted.predict("fever")
        self.assertEqual(str(ctx.exception), "Unable to predict conditions at this time")

        with self.assertRaises(PredictionUnavailableError) as ctx2:
            self.classifier.predict("nonsense_token_xyz")
        self.assertEqual(str(ctx2.exception), "Unable to predict conditions at this time")

    def test_model_save_and_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_file = Path(tmp_dir) / "model.json"
            self.classifier.save(model_file)
            reloaded = SymptomNaiveBayesClassifier.load(model_file)

            orig = self.classifier.predict("burning urination, frequent urination", top_k=3)
            loaded = reloaded.predict("burning urination, frequent urination", top_k=3)
            self.assertEqual(orig["predictions"], loaded["predictions"])

    def test_train_and_evaluate_achieves_high_top3_accuracy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            report = train_and_evaluate(
                dataset_path=DEFAULT_DATASET_PATH,
                model_path=tmp_path / "model.json",
                eval_path=tmp_path / "evaluation.json",
            )
            metrics = report["validation_metrics"]
            self.assertGreaterEqual(metrics["top1_accuracy"], 0.85)
            self.assertGreaterEqual(metrics["top3_accuracy"], 0.95)
            self.assertTrue((tmp_path / "model.json").exists())
            self.assertTrue((tmp_path / "evaluation.json").exists())


if __name__ == "__main__":
    unittest.main()
