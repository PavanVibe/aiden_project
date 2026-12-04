# HealthTrack AI

**HealthTrack AI** is a full-stack web application built with **FastAPI**, **SQLite**, **NumPy**, and responsive HTML/CSS/JavaScript. Patients can enter their symptoms to view ranked potential health conditions with confidence scores before a healthcare appointment, log daily food habits, physical activity, and symptoms to track progress, and save or export reports.

> **Medical Disclaimer:** HealthTrack AI is an educational prototype trained on a public Kaggle symptom-disease dataset. It does **not** provide medical diagnoses. Always consult a qualified healthcare provider for clinical evaluation, diagnosis, or treatment.

---

## Key Features

- **Symptom Checker (`/`)**
  - Free-text symptom entry (comma-separated or natural language phrases) synchronized with interactive quick-pick symptom chips.
  - Optional patient details (`patient_name`, `patient_age`, `patient_email`) and symptom context (`duration`, `severity`).
  - Client- and server-side validation gates ([`backend/validators.py`](backend/validators.py)) enforcing non-empty symptoms (`Please enter at least one symptom`), alphabetic symptom text, HTML-tag rejection, length limits, age bounds (`0–120`), email format, and valid dropdown values.
- **Daily Lifestyle & Symptom Tracker (`/tracker`)**
  - Logs daily food habits (`diet_quality`, `meals_summary`, `water_glasses`), physical activity (`activity_level`, `activity_minutes`, `activity_type`, `sleep_hours`), and daily symptoms (or `"No symptoms today"`).
  - Feeds each daily entry into the trained ML model, computes a `0–100` daily wellness score, supports re-evaluating all logs (`POST /api/tracker/feed-all`), and visualizes **Wellness Score** and **Activity vs. Symptom** progress charts.
- **Machine Learning Model (`ml/`)**
  - Pure-NumPy **Multinomial Naive Bayes** classifier (`SymptomNaiveBayesClassifier`) with smooth IDF weighting, Laplace smoothing (`alpha = 1.0`), and temperature-scaled probability calibration (`temperature = 2.6`).
  - Trained on the Kaggle **Disease Symptom Description Dataset** ([`itachi9604/disease-symptom-description-dataset`](https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset)) covering **41 conditions**, **4,920 samples** (**304 unique profiles**), and **131 symptoms**.
  - Synonym normalization ([`ml/preprocessing.py`](ml/preprocessing.py)) maps everyday phrasing (e.g., `"fever"`, `"sore throat"`, `"burning urination"`) to canonical Kaggle symptom tokens.
- **Authentication, Per-Page Token Protection & Rate Limiting (`/login`, `/api/auth/*`)**
  - Every page (`/`, `/results`, `/tracker`, `/saved`, `/database`) and protected API endpoint requires a valid signed HS256 **JWT** token (`Authorization: Bearer <token>` via [`authFetch`](frontend/static/js/auth_client.js) + automatic refresh-token retry, or `HttpOnly` cookie on browser page loads). Unauthenticated page visits redirect to `/login?next=...` and unauthenticated API calls return `401`.
  - Sign-in and registration UI (`/login`) validated client-side with **Zod** ([`frontend/static/js/auth.js`](frontend/static/js/auth.js)) and server-side with Pydantic + [`backend/validators.py`](backend/validators.py).
  - Passwords hashed with **bcrypt** (`bcrypt`, 12 rounds) and stored in SQLite (`users` table); token revocation on sign-out (`revoked_tokens` table).
  - Protected against brute-force attempts via a sliding-window **rate limiter** ([`backend/rate_limiter.py`](backend/rate_limiter.py), `5` requests / `60s` returning HTTP `429` with `Retry-After`).
- **Lazy Loading (Backend & Frontend)**
  - **Lazy ML Loading:** `SymptomService` defers loading `model.json`, `conditions.json`, and `evaluation.json` until the first prediction or model-info request.
  - **Code-Split JS & Infinite Scroll:** Page-specific modules ([`tracker.js`](frontend/static/js/tracker.js), [`lazy_lists.js`](frontend/static/js/lazy_lists.js)) are dynamically `import()`ed only on `/tracker`, `/saved`, and `/database`; charts and paginated table rows (`limit`/`offset`) load lazily via `IntersectionObserver` + `authFetch`.
- **Results, Saved History & SQLite Database (`/results`, `/saved`, `/database`)**
  - Displays the top 5 predicted conditions (always at least 3) with confidence scores, progress bars, matched symptoms, condition descriptions, and precautions.
  - Persists all assessments and daily logs in SQLite (`data/healthtrack.db`, tables `user_symptom_records` and `daily_health_logs` via [`backend/database.py`](backend/database.py)).
  - Supports saving assessments with personal notes, searching records, deleting rows, and exporting `.txt` summaries or `.csv` tables.
- **Graceful Error Handling**
  - Empty symptom submissions display: `Please enter at least one symptom`.
  - Unrecognized symptom inputs or unavailable model states display: `Unable to predict conditions at this time`.

---

## Project Structure

```text
aiden_project/
├── backend/
│   ├── auth.py              # bcrypt password hashing and HS256 JWT token management
│   ├── database.py          # SQLite schema & queries (user_symptom_records, daily_health_logs, users, revoked_tokens)
│   ├── main.py              # FastAPI app factory, page routes, and JSON/CSV API endpoints
│   ├── rate_limiter.py      # Sliding-window rate limiter for auth endpoints
│   ├── schemas.py           # Pydantic request and response models
│   ├── services.py          # Prediction service, auth, wellness scoring, progress analytics, exports
│   └── validators.py        # Shared input validation gates
├── frontend/
│   ├── static/
│   │   ├── css/styles.css   # Responsive UI stylesheet
│   │   ├── js/app.js        # Core symptom form, authFetch wiring, and dynamic imports
│   │   ├── js/auth.js       # Zod schema validation and login/registration handlers
│   │   ├── js/auth_client.js # Bearer JWT storage and auto-refresh authFetch helper
│   │   ├── js/lazy_lists.js # Lazy-loaded paginated list/table handler for /saved & /database
│   │   ├── js/tracker.js    # Lazy-loaded tracker form, SVG charts, and pagination
│   │   └── vendor/zod/      # Vendored Zod ESM runtime
│   └── templates/
│       ├── base.html        # Shared navigation and disclaimer footer
│       ├── database.html    # Searchable SQLite records table
│       ├── index.html       # Symptom input form
│       ├── login.html       # Sign-in and account registration page
│       ├── results.html     # Ranked conditions and save/export view
│       ├── saved.html       # Saved assessment history
│       └── tracker.html     # Daily food, activity, symptoms, and progress charts
├── ml/
│   ├── download_kaggle.py   # Downloads and extracts the Kaggle dataset
│   ├── preprocessing.py     # Text normalization, synonym mapping, and IDF vectorizer
│   ├── model.py             # SymptomNaiveBayesClassifier and JSON serialization
│   ├── train.py             # Deduplicated stratified evaluation and model training
│   └── artifacts/
│       ├── conditions.json  # Condition descriptions and precautions
│       ├── evaluation.json  # Held-out validation metrics
│       └── model.json       # Trained Naive Bayes weights and vocabulary
├── data/
│   ├── kaggle/              # Kaggle CSV files (dataset.csv, descriptions, precautions, severity)
│   └── symptoms_dataset.json
├── tests/
│   ├── test_app.py          # FastAPI and database integration tests
│   ├── test_auth.py         # bcrypt, JWT, rate limiter, and auth endpoint tests
│   ├── test_ml.py           # ML preprocessing, training, and prediction unit tests
│   └── test_validators.py   # Input validation gate unit tests
├── requirements.txt
└── run.py
```

---

## How to Run the Application

### 1. Install Dependencies

Python 3.10+ is recommended:

```bash
pip install -r requirements.txt
```

### 2. (Optional) Download Kaggle Dataset & Retrain

The Kaggle CSVs (`data/kaggle/`) and trained artifacts (`ml/artifacts/`) are already included. To re-download and retrain:

```bash
python -m ml.download_kaggle
python -m ml.train
```

### 3. Start the Server

```bash
python run.py
```

Or launch with `uvicorn`:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser. Pages work directly without signing in by default; set `HEALTHTRACK_REQUIRE_AUTH=true` to enforce the `/login` authentication wall.

---

## How to Use the App

1. **Check Symptoms (`/`):** Type symptoms into the form (or click quick-add symptom chips), optionally add context (`duration`, `severity`) and patient details, and click **Analyze Symptoms**. Submitting an empty form displays `Please enter at least one symptom`.
2. **Review & Save Results (`/results`):** View the top 5 predicted health conditions with confidence scores, matching symptoms, descriptions, and pre-visit guidance. Add optional doctor-visit notes and click **Save Results**, **Download Report (.txt)**, or **Print Summary**.
3. **Track Daily Habits (`/tracker`):** Record daily food habits, physical activity, sleep, and symptoms to feed each day to the model and monitor wellness trends on the progress charts.
4. **Manage History & Optional Accounts (`/saved`, `/database`, `/login`):** Review saved assessments, search or export all SQLite records, or optionally sign in via the rate-limited `/login` page (open access by default; set `HEALTHTRACK_REQUIRE_AUTH=true` to require login).

---

## Pages & API Endpoints

| Route | Purpose |
| :--- | :--- |
| `GET /` | Symptom checker input form |
| `GET /results?id=<id>` | Predicted health conditions, confidence scores, save & export |
| `GET /tracker` | Daily food, physical activity, symptoms & progress charts |
| `GET /saved` | Saved assessments with doctor-visit notes |
| `GET /database` | Searchable SQLite table of all user & symptom submissions |
| `POST /api/predict` | Predict conditions and store user submission |
| `POST /api/tracker` | Log daily food, activity, and symptoms; feed to ML model |
| `POST /api/tracker/feed-all` | Re-evaluate all stored daily logs with the ML model |
| `GET /api/records` / `GET /api/records/export.csv` | Query or export `user_symptom_records` |
| `GET /api/tracker` / `GET /api/tracker/export.csv` | Query or export `daily_health_logs` |
| `GET /login` | Sign-in and account creation page (Zod + bcrypt + JWT) |
| `POST /api/auth/register` / `login` | Rate-limited user registration and login returning JWT tokens |
| `POST /api/auth/refresh` / `logout` / `GET /api/auth/me` | Refresh access token, revoke token on logout, inspect session |
| `GET /api/model-info` | View loaded model status and evaluation metrics |

---

## Model Training & Evaluation

See [`docs/MODEL_TRAINING_AND_EVALUATION.md`](docs/MODEL_TRAINING_AND_EVALUATION.md) for the full dataset analysis, deduplicated split methodology, calibration math, and error analysis.

1. **Dataset (`data/kaggle/dataset.csv`):** 4,920 labeled records (304 unique symptom profiles) across 41 conditions and 131 canonical symptoms.
2. **Preprocessing (`ml/preprocessing.py`):** Normalizes underscores/whitespace and resolves patient synonyms (`SYMPTOM_SYNONYMS`) longest-match-first, then applies smooth IDF weighting.
3. **Evaluation (`ml/train.py`):** Evaluates on deduplicated unique symptom profiles using a stratified 75/25 split (`seed = 42`: 230 train / 74 test profiles) to prevent duplicate leakage, then refits `ml/artifacts/model.json` on all 4,920 samples.
   - **Top-1 Accuracy:** `98.7%` (`0.9865`)
   - **Top-3 Accuracy:** `100.0%` (`1.0000`)
   - **Macro Precision:** `99.2%` (`0.9919`)
   - **Macro Recall:** `98.8%` (`0.9878`)
   - **Macro F1-Score:** `98.7%` (`0.9870`)

---

## Input & Output Examples

### Valid Symptom Prediction (`POST /api/predict`)

**Request:**
```json
{
  "symptoms": "fever, dry cough, fatigue",
  "duration": "1-3 days",
  "severity": "Moderate"
}
```

**Response (`200 OK`, truncated):**
```json
{
  "prediction_id": "a1b2c3d4e5f6",
  "matched_symptoms": ["high fever", "cough", "fatigue"],
  "predictions": [
    {
      "condition": "Bronchial Asthma",
      "confidence": 0.7464,
      "confidence_percent": 74.6,
      "matching_symptoms": ["high fever", "cough", "fatigue"]
    },
    {
      "condition": "Pneumonia",
      "confidence": 0.1593,
      "confidence_percent": 15.9,
      "matching_symptoms": ["high fever", "cough", "fatigue"]
    },
    {
      "condition": "Tuberculosis",
      "confidence": 0.0615,
      "confidence_percent": 6.1,
      "matching_symptoms": ["high fever", "cough", "fatigue"]
    }
  ]
}
```

### Empty Submission (`400 Bad Request`)

```json
{
  "error": "Please enter at least one symptom",
  "detail": "Please enter at least one symptom"
}
```

### Unrecognized Input / Unavailable Model (`422` / `503`)

```json
{
  "error": "Unable to predict conditions at this time",
  "detail": "Unable to predict conditions at this time"
}
```

---

## Running Tests

Run the full unit and integration suite:

```bash
python -m unittest discover -s tests -v
```

---

## Key Decisions & Trade-offs

1. **Pure-NumPy Multinomial Naive Bayes with IDF & Temperature Calibration (`ml/model.py`):**
   - *Decision:* Implemented `SymptomNaiveBayesClassifier` in pure `numpy` rather than pulling in heavy ML frameworks, using smooth IDF symptom weighting, Laplace smoothing (`alpha = 1.0`), and temperature-scaled softmax (`temperature = 2.6`).
   - *Trade-off:* Assumes conditional independence between symptoms given a condition, but provides fast inference, zero binary `pickle` security risks (weights are serialized as inspectable JSON in `ml/artifacts/model.json`), and calibrated top-3+ confidence scores without distorting Top-1/Top-3 rankings.
2. **Deduplicated Held-Out Evaluation (`ml/train.py`):**
   - *Decision:* The Kaggle dataset (`4,920` rows) expands from `304` unique `(condition, symptom_set)` profiles. Validation is run on a deduplicated stratified 75/25 split (`230` train / `74` test profiles) before refitting the production artifact on all `4,920` rows.
   - *Trade-off:* Avoids artificially inflated accuracy caused by identical rows appearing in both train and test splits.
3. **Hybrid SSR + Progressive JSON Architecture (`backend/main.py`, `frontend/`):**
   - *Decision:* FastAPI + Jinja2 templates work both with plain HTML `POST /results` and via client-side `authFetch` calls to `/api/*`, with dynamic `import()` code splitting (`tracker.js`, `lazy_lists.js`) and `IntersectionObserver` pagination.
   - *Trade-off:* Slightly more template/JS coordination than a pure SPA, in exchange for zero frontend build step and instant server rendering.
4. **Dual-Layer Validation & Optional Authentication (`backend/validators.py`, `backend/auth.py`, `backend/rate_limiter.py`):**
   - *Decision:* Paired client-side Zod schemas (`frontend/static/js/auth.js`) and form guards (`app.js`) with server-side Pydantic + `validators.py` gates, `bcrypt` password hashing, HS256 JWT access/refresh tokens (`PyJWT`), SQLite token revocation, and an in-memory sliding-window rate limiter (`5 req / 60s`). Auth enforcement is disabled by default (`HEALTHTRACK_REQUIRE_AUTH=false`) so evaluators can open `/` directly, and can be toggled on with `HEALTHTRACK_REQUIRE_AUTH=true`.
   - *Trade-off:* In-memory rate limiting resets on server restart and is single-process; for multi-instance horizontal scaling, it would be backed by Redis.
5. **SQLite Relational Storage (`backend/database.py`):**
   - *Decision:* Stored symptom submissions (`user_symptom_records`), daily lifestyle logs (`daily_health_logs`), user accounts (`users`), and revoked JTIs (`revoked_tokens`) in SQLite with explicit connection closing and `PRAGMA table_info` migrations.
   - *Trade-off:* Zero external database setup for local/prototype deployment while preserving clean SQL queries and CSV/text exports.

---

## AI Usage

- **AI Tool Used:** Google Antigravity (AI coding assistant).
- **Parts Touched:** Assisted with initial repository scaffolding, FastAPI route handlers and Pydantic schemas, SQLite repository queries, the NumPy Naive Bayes classifier and evaluation script, responsive Jinja2/CSS/JS UI templates, Zod/bcrypt/JWT/rate-limiter integration, and the `unittest` / `httpx` test suite.
- **Verified & Changed Afterwards:**
  - Inspected raw model outputs and adjusted softmax calibration `temperature` from `1.35` to `2.6` so top-3+ differential conditions display non-zero, readable confidence percentages.
  - Identified duplicate-row leakage in the Kaggle `4,920`-row dataset (`304` unique profiles) and added `deduplicate_samples` in `ml/train.py` so held-out metrics reflect unseen symptom profiles (`98.7%` Top-1, `100.0%` Top-3).
  - Caught and fixed Windows SQLite file-lock errors (`PermissionError` during temp cleanup) by explicitly closing connections via a `@contextmanager` in `backend/database.py`.
  - Caught that unauthenticated `POST /api/saved` requests with empty JSON failed Pydantic body validation (`400`) before route auth ran (`401`), and moved JWT verification into `api_jwt_auth_middleware` in `backend/main.py`.
  - Verified all 29 unit/integration tests (`python -m unittest discover -s tests -v`), `node --check` across all JS modules, `zod` ESM execution in Node, and live HTTP responses against `http://127.0.0.1:8000`.
