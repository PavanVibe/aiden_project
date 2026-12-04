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
  - Trained on a mock dataset ([`data/symptoms_dataset.json`](data/symptoms_dataset.json)) covering **14 common primary-care conditions** and **168 labeled symptom samples** across a **65-symptom vocabulary**.
  - Synonym normalization ([`ml/preprocessing.py`](ml/preprocessing.py)) maps everyday patient wording (e.g., `"stuffy nose"`, `"tired"`, `"hurts to pee"`) to canonical symptom terms.
- **Results Display, Save Workflow & Database Table (`/results`, `/saved`, `/database`):**
  - Displays the **top 5 potential conditions** (always at least 3) with confidence scores, progress bars, matched symptoms, and pre-visit care guidance.
  - Persists all user data, symptoms, and predictions in a **SQLite database table** (`user_symptom_records` in `data/healthtrack.db` via [`backend/database.py`](backend/database.py)).
  - **Database Table UI (`/database`):** Searchable table displaying every stored submission with patient details, symptoms, predictions, saved status, row deletion, and CSV export (`/api/records/export.csv`).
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
│       └── saved.html       # Saved assessments history page
├── ml/
│   ├── preprocessing.py     # Text normalization, synonym matching, IDF vectorizer
│   ├── model.py             # SymptomNaiveBayesClassifier & JSON serialization
│   ├── train.py             # Stratified train/test evaluation & training script
│   └── artifacts/
│       ├── model.json       # Trained Naive Bayes weights & vocabulary
│       └── evaluation.json  # Held-out validation metrics report
├── data/
│   └── symptoms_dataset.json # Synthetic symptom-to-condition dataset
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

### 2. (Optional) Retrain and Evaluate the Model

A pre-trained model artifact is already included in `ml/artifacts/model.json`. To retrain from `data/symptoms_dataset.json` and regenerate evaluation metrics:

```bash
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

1. **Dataset (`data/symptoms_dataset.json`):**
   - 14 primary-care conditions (*Common Cold, Influenza (Flu), COVID-19, Seasonal Allergies, Migraine, Tension Headache, Acute Bronchitis, Strep Throat, Sinusitis, Gastroenteritis, Acid Reflux (GERD), Urinary Tract Infection (UTI), Asthma Flare-up, Dehydration*).
   - 168 labeled symptom combinations (12 samples per condition) with realistic symptom overlap.
2. **Preprocessing & Vectorization (`ml/preprocessing.py`):**
   - Free-text inputs are lowercased, split, and scanned longest-match-first against canonical terms and clinical synonyms (`SYMPTOM_SYNONYMS`).
   - Extracted symptom lists are transformed using smooth IDF weighting so specific symptoms (e.g., `burning urination`, `loss of smell`) carry higher discriminative weight than broad symptoms (`fatigue`).
3. **Classifier (`ml/model.py`):**
   - `SymptomNaiveBayesClassifier` computes class log-priors and Laplace-smoothed log-likelihoods (`alpha = 1.0`), then applies temperature-scaled softmax (`temperature = 2.6`) to generate calibrated confidence scores across conditions.
   - If zero known symptoms are extracted or the model is unavailable, `PredictionUnavailableError("Unable to predict conditions at this time")` is raised.
4. **Validation Metrics (`ml/artifacts/evaluation.json`):**
   - Evaluated using a deterministic **75/25 stratified split** (`seed = 42`: 126 training samples / 42 test samples):
     - **Top-1 Accuracy:** `97.6%` (`0.9762`)
     - **Top-3 Accuracy:** `100.0%` (`1.0000`)
     - **Macro Precision:** `98.2%` (`0.9821`)
     - **Macro Recall:** `97.6%` (`0.9762`)
     - **Macro F1-Score:** `97.5%` (`0.9755`)
   - After recording held-out validation metrics, the production artifact (`ml/artifacts/model.json`) is fitted on all 168 mock samples.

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
  "matched_symptoms": ["fever", "dry cough", "fatigue"],
  "predictions": [
    {
      "condition": "COVID-19",
      "confidence": 0.4534,
      "confidence_percent": 45.3,
      "matching_symptoms": ["fever", "dry cough", "fatigue"],
      "urgency": "Testing & Routine / Prompt Care if Severe"
    },
    {
      "condition": "Influenza (Flu)",
      "confidence": 0.4317,
      "confidence_percent": 43.2,
      "matching_symptoms": ["fever", "dry cough", "fatigue"],
      "urgency": "Routine / Prompt Care for High-Risk"
    },
    {
      "condition": "Acute Bronchitis",
      "confidence": 0.0258,
      "confidence_percent": 2.6,
      "matching_symptoms": ["fatigue"],
      "urgency": "Routine / Prompt if Breathing Issues"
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
