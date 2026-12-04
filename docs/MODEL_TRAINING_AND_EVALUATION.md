# Model Training & Evaluation Documentation

This document details the dataset, preprocessing pipeline, classifier architecture, evaluation methodology, error analysis, and limitations for the **HealthTrack AI** symptom prediction model.

---

## 1. Dataset Overview

- **Source:** Kaggle — [`itachi9604/disease-symptom-description-dataset`](https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset), downloaded via [`ml/download_kaggle.py`](../ml/download_kaggle.py) into `data/kaggle/`.
- **Files Used:**
  - `dataset.csv`: `4,920` labeled symptom combinations across `41` clinical conditions (`120` rows per condition) and `131` distinct normalized symptoms.
  - `symptom_Description.csv`: Clinical descriptions for conditions (with `Dimorphic hemorrhoids(piles)` aliased to match `Dimorphic hemmorhoids(piles)` in `dataset.csv`).
  - `symptom_precaution.csv`: Up to four recommended precautions per condition, mapped to patient pre-visit guidance and urgency labels.
  - `Symptom-severity.csv`: Reference symptom severity weights (`133` entries).

---

## 2. Preprocessing & Feature Engineering (`ml/preprocessing.py`)

1. **Token Normalization (`normalize_text`):**
   - Replaces underscores with spaces (`skin_rash` → `skin rash`), collapses whitespace, lowercases, and strips non-alphanumeric noise.
2. **Synonym & Natural-Language Resolution (`extract_symptoms`):**
   - Maps everyday patient phrasing (`SYMPTOM_SYNONYMS`, e.g., `"high temperature"` → `"high fever"`, `"sore throat"` → `"throat irritation"`, `"burning urination"` → `"burning micturition"`, `"shortness of breath"` → `"breathlessness"`) into the 131-symptom vocabulary.
   - Scans longest-match-first so multi-word phrases (such as `"burning micturition"` or `"blurred and distorted vision"`) match before shorter single words.
   - If zero vocabulary symptoms can be extracted from the input, raises `PredictionUnavailableError("Unable to predict conditions at this time")`.
3. **Smooth IDF Weighting (`SymptomVectorizer`):**
   - Learns vocabulary $V$ and computes smooth Inverse Document Frequency weights:
     $$\text{IDF}(t) = \ln\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$
   - Specific symptoms (e.g., `burning micturition`, `rusty sputum`) receive higher discriminative weight than high-frequency symptoms (e.g., `fatigue`, `headache`).

---

## 3. Model Architecture & Calibration (`ml/model.py`)

- **Classifier:** `SymptomNaiveBayesClassifier` — pure-NumPy **Multinomial Naive Bayes** with Laplace smoothing ($\alpha = 1.0$).
- **Posterior Scoring & Probability Calibration:**
  - Joint log-posteriors are computed as $\log P(c) + \sum_t x_t \log P(t \mid c)$.
  - Temperature-scaled softmax ($T = 2.6$, subtracting $\max$ for numerical stability) converts log-posteriors into calibrated probabilities across all 41 conditions.
  - Because $T > 0$ is strictly monotonic, temperature scaling preserves Top-1 and Top-3 class rankings while preventing extreme probability collapse so differential conditions display readable confidence percentages.
- **Artifact Serialization:** Saved as human-inspectable JSON ([`ml/artifacts/model.json`](../ml/artifacts/model.json)) instead of binary `pickle`.

---

## 4. Evaluation Methodology & Leakage Prevention (`ml/train.py`)

In `dataset.csv`, the `4,920` rows are expanded from **`304` unique `(condition, symptom_set)` profiles**. Splitting the raw `4,920` rows directly would place identical profiles in both training and test splits, artificially inflating accuracy.

To measure true generalization:
1. `deduplicate_samples` reduces the dataset to the **`304` unique profiles**.
2. `stratified_split(..., test_ratio=0.25, seed=42)` splits those unique profiles into **`230` training profiles** and **`74` held-out test profiles**, preserving condition balance.
3. Metrics are computed on the `74` unseen profiles and saved to [`ml/artifacts/evaluation.json`](../ml/artifacts/evaluation.json).
4. After validation metrics are recorded, the production artifact (`ml/artifacts/model.json`) is refitted on all `4,920` samples.

### Validation Results

| Metric | Value |
| :--- | :--- |
| Held-Out Unique Test Profiles | `74` (across `41` conditions) |
| **Top-1 Accuracy** | **98.7%** (`0.9865`) |
| **Top-3 Accuracy** | **100.0%** (`1.0000`) |
| **Macro Precision** | **99.2%** (`0.9919`) |
| **Macro Recall** | **98.8%** (`0.9878`) |
| **Macro F1-Score** | **98.7%** (`0.9870`) |

### Error Analysis

- **39 of 41** conditions achieved a **`1.0000` F1-score** on the held-out test split.
- The single Top-1 misclassification (`73 / 74` correct) occurred between **`Chronic cholestasis`** (`precision: 1.0`, `recall: 0.5`, `f1: 0.6667`, `support: 2`) and **`Hepatitis D`** (`precision: 0.6667`, `recall: 1.0`, `f1: 0.8000`, `support: 2`), both of which share overlapping hepatobiliary symptoms (`itching`, `yellowish skin`, `yellowing of eyes`, `nausea`, `loss of appetite`).
- `Chronic cholestasis` remained inside the Top-3 ranked outputs, resulting in **100.0% Top-3 Accuracy**.

---

## 5. Reproducibility & Limitations

To re-download the Kaggle dataset and retrain/re-evaluate from scratch:

```bash
python -m ml.download_kaggle
python -m ml.train
```

**Limitations:**
- The Kaggle dataset is a structured/synthetic teaching dataset (`41` conditions) and does not replace real-world clinical triage or diagnostic testing.
- Naive Bayes assumes conditional independence among symptoms given a disease; correlated symptom pairs are weighted independently.
- Inputs containing no recognizable symptoms from the 131-term vocabulary (or an unavailable model artifact) intentionally fail safely with `"Unable to predict conditions at this time"`.
