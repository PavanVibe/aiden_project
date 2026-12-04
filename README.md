# HealthTrack AI — Symptom Assessment Web Application

**HealthTrack AI** is a prototype patient-facing web application built with **FastAPI**, **NumPy**, and responsive HTML/CSS/JavaScript. It allows patients to enter their symptoms before a healthcare appointment and receive ranked potential health conditions with confidence scores, pre-visit guidance, and options to save or export their results.

> **Medical Disclaimer:** HealthTrack AI is an educational prototype trained on a synthetic mock dataset. It does **not** provide medical diagnoses. Always consult a qualified healthcare provider for clinical evaluation and treatment.

---

## Features

- **Symptom Input Form (`/`):**
  - Free-text symptom entry (comma-separated or natural language phrases like `"high temperature and throwing up"`).
  - Interactive quick-pick common symptom chips synchronized with the input field.
  - Optional duration and severity context fields.
  - Client-side and server-side validation gates ([`backend/validators.py`](backend/validators.py)) enforcing non-empty symptoms (`Please enter at least one symptom`), alphabetic symptom text, safe character/length limits, age range (`0-120`), email format, and allowed duration/severity selections.
- **Machine Learning Condition Prediction (`ml/`):**
  - Pure-NumPy **Multinomial Naive Bayes** classifier with smooth Inverse Document Frequency (IDF) symptom weighting, Laplace smoothing (`alpha = 1.0`), and temperature-scaled probability calibration (`temperature = 2.6`).
  - Trained on the public Kaggle **Disease Symptom Description Dataset** ([`itachi9604/disease-symptom-description-dataset`](https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset), saved under `data/kaggle/`) covering **41 health conditions** and **4,920 labeled symptom records** across a **131-symptom vocabulary**.
  - Synonym normalization ([`ml/preprocessing.py`](ml/preprocessing.py)) maps everyday patient wording (e.g., `"stuffy nose"`, `"tired"`, `"hurts to pee"`) to canonical symptom terms.
- **Results Display, Save Workflow & Database Table (`/results`, `/saved`, `/database`):**
  - Displays the **top 5 potential conditions** (always at least 3) with confidence scores, progress bars, matched symptoms, and pre-visit care guidance.
  - Persists all user data, symptoms, and predictions in a **SQLite database table** (`user_symptom_records` in `data/healthtrack.db` via [`backend/database.py`](backend/database.py)).
  - **Database Table UI (`/database`):** Searchable table displaying every stored submission with patient details, symptoms, predictions, saved status, row deletion, and CSV export (`/api/records/export.csv`).
  - **Daily Wellness & Symptom Tracker (`/tracker`):** Records daily food habits (diet quality, meals summary, water intake), physical activity (level, active minutes, activity type, sleep hours), and daily symptoms, feeds each entry to the Kaggle-trained ML model, stores history in `daily_health_logs`, and visualizes wellness/activity/symptom progress charts.
  - **Save Results** marks an assessment as saved in the database with optional personal notes for a doctor's visit.
  - **Download Report (`.txt`)** or **Print Summary** for sharing at an appointment.
- **Graceful Error Handling:**
  - If the user submits empty input, the app displays `Please enter at least one symptom`.
  - If the model cannot make a prediction (e.g., unrecognized/nonsensical input or unavailable model artifact), the app gracefully displays `Unable to predict conditions at this time`.

---

## Project Structure

```text
aiden_project/
├── backend/
│   ├── database.py          # SQLite database schema & repository (user_symptom_records)
│   ├── main.py              # FastAPI app factory and HTML/JSON routes
│   ├── schemas.py           # Pydantic request/response schemas
│   ├── services.py          # Prediction service, validation, DB & export logic
│   └── validators.py        # Shared input validation gates (symptoms, age, email, name, notes)
├── frontend/
│   ├── static/
│   │   ├── css/styles.css   # Accessible clinical-modern stylesheet
│   │   └── js/app.js        # Form validation, chip sync, save/delete actions
│   └── templates/
│       ├── base.html        # Shared layout and disclaimer footer
│       ├── database.html    # Searchable SQLite records table view
│       ├── index.html       # Symptom input form page
│       ├── results.html     # Ranked conditions & save/export page
│       ├── saved.html       # Saved assessments history page
│       └── tracker.html     # Daily food, activity, symptoms & progress tracker page
├── ml/
│   ├── download_kaggle.py   # Downloads & extracts the Kaggle dataset
│   ├── preprocessing.py     # Text normalization, synonym matching, IDF vectorizer
│   ├── model.py             # SymptomNaiveBayesClassifier & JSON serialization
│   ├── train.py             # Deduplicated stratified evaluation & training script
│   └── artifacts/
│       ├── conditions.json  # Kaggle condition descriptions and precautions
│       ├── model.json       # Trained Naive Bayes weights & vocabulary
│       └── evaluation.json  # Held-out validation metrics report
├── data/
│   ├── kaggle/              # Downloaded Kaggle CSVs (dataset.csv, descriptions, precautions)
│   └── symptoms_dataset.json # Initial prototype dataset
├── tests/
│   ├── test_ml.py           # ML pipeline unit tests
│   ├── test_app.py          # FastAPI endpoint & validation integration tests
│   └── test_validators.py   # Input validation gate unit tests
├── requirements.txt
└── run.py                   # Server launch entrypoint
```

---

## How to Run the Application

### 1. Install Dependencies

Python 3.10+ is recommended. Install required packages:

```bash
pip install -r requirements.txt
```

### 2. (Optional) Download & Retrain on the Kaggle Dataset

The Kaggle CSVs and pre-trained model artifacts are included in `data/kaggle/` and `ml/artifacts/`. To re-download from Kaggle and retrain:

```bash
python -m ml.download_kaggle
python -m ml.train
```

### 3. Start the Web Server

```bash
python run.py
```

Or run `uvicorn` directly:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open your browser to **http://127.0.0.1:8000**.

---

## Model Training & Evaluation Overview

1. **Dataset (`data/kaggle/dataset.csv`, `symptom_Description.csv`, `symptom_precaution.csv`):**
   - Downloaded from Kaggle (`itachi9604/disease-symptom-description-dataset`).
   - **41 conditions**, **4,920 labeled symptom records** (**304 unique symptom profiles**), and **131 canonical symptoms**.
2. **Preprocessing & Vectorization (`ml/preprocessing.py`):**
   - Underscores and whitespace are normalized (`normalize_text`), and everyday patient terms (`SYMPTOM_SYNONYMS`, e.g., `fever` -> `high fever`, `burning urination` -> `burning micturition`) are mapped longest-match-first.
   - Extracted symptom lists are transformed using smooth IDF weighting so specific symptoms carry higher discriminative weight than broad symptoms (`fatigue`).
3. **Classifier (`ml/model.py`):**
   - `SymptomNaiveBayesClassifier` computes class log-priors and Laplace-smoothed log-likelihoods (`alpha = 1.0`), then applies temperature-scaled softmax (`temperature = 2.6`) to generate calibrated confidence scores across conditions.
   - If zero known symptoms are extracted or the model is unavailable, `PredictionUnavailableError("Unable to predict conditions at this time")` is raised.
4. **Validation Metrics (`ml/artifacts/evaluation.json`):**
   - Evaluated on deduplicated unique symptom profiles using a deterministic **75/25 stratified split** (`seed = 42`: 230 train / 74 test unique profiles, preventing train/test duplicate leakage):
     - **Top-1 Accuracy:** `98.7%` (`0.9865`)
     - **Top-3 Accuracy:** `100.0%` (`1.0000`)
     - **Macro Precision:** `99.2%` (`0.9919`)
     - **Macro Recall:** `98.8%` (`0.9878`)
     - **Macro F1-Score:** `98.7%` (`0.9870`)
   - After recording held-out validation metrics, the production artifact (`ml/artifacts/model.json`) is fitted on all 4,920 Kaggle samples.

---

## Examples of Input and Output

### Example 1: Valid Symptom Submission

**UI Input:**
- Symptoms: `fever, dry cough, fatigue`
- Duration: `1-3 days`
- Severity: `Moderate`

**API Request (`POST /api/predict`):**

```json
{
  "symptoms": "fever, dry cough, fatigue",
  "duration": "1-3 days",
  "severity": "Moderate"
}
```

**API Response (`200 OK`, truncated for brevity):**

```json
{
  "prediction_id": "a1b2c3d4e5f6",
  "matched_symptoms": ["high fever", "cough", "fatigue"],
  "predictions": [
    {
      "condition": "Bronchial Asthma",
      "confidence": 0.7464,
      "confidence_percent": 74.6,
      "matching_symptoms": ["high fever", "cough", "fatigue"],
      "urgency": "Prompt Medical Advice Recommended"
    },
    {
      "condition": "Pneumonia",
      "confidence": 0.1593,
      "confidence_percent": 15.9,
      "matching_symptoms": ["high fever", "cough", "fatigue"],
      "urgency": "Prompt Medical Advice Recommended"
    },
    {
      "condition": "Tuberculosis",
      "confidence": 0.0615,
      "confidence_percent": 6.1,
      "matching_symptoms": ["high fever", "cough", "fatigue"],
      "urgency": "Prompt Medical Advice Recommended"
    }
  ]
}
```

### Example 2: Empty Input Validation

**Input:** `""` (empty form submission)

**Response (`400 Bad Request`):**

```json
{
  "error": "Please enter at least one symptom",
  "detail": "Please enter at least one symptom"
}
```

### Example 3: Unrecognized Symptoms / Prediction Unavailable

**Input:** `"qwertyuiop zxcvbnm"`

**Response (`422 Unprocessable Content`):**

```json
{
  "error": "Unable to predict conditions at this time",
  "detail": "Unable to predict conditions at this time"
}
```

---

## Running Automated Tests

Run the unit and integration test suite with:

```bash
python -m unittest discover -s tests -v
```
