# 🎓 AI Student Dropout Risk Predictor

![CI](https://github.com/httpstalha/ai-student-dropout-risk-predictor/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

An **early-warning system** that predicts which students are at risk of
dropping out — *before* they leave — from signals every school, college and
university in Pakistan already collects: attendance, grades and grade trend,
fee-payment delays, commute distance, part-time work hours, LMS engagement,
failed subjects and repeated terms. For each student it returns a dropout
probability, a risk band (**low / medium / high / critical**), the top
contributing factors in plain language, and concrete recommended
interventions (counsellor meeting, fee instalment plan, tutoring, attendance
monitoring) so staff can act while there is still time.

> ⚠️ **Synthetic data only.** This project is trained and evaluated on a
> fully synthetic cohort generated in code — no real student records are
> used anywhere. It is a working blueprint for an early-warning system, not
> a tool to deploy on real students without retraining on real, consented
> institutional data and human review. See [Limitations & ethics](#limitations--ethics).

## Table of contents

- [The problem](#the-problem)
- [Features](#features)
- [How it works](#how-it-works)
- [Quickstart](#quickstart)
- [API usage](#api-usage)
- [CLI usage](#cli-usage)
- [Model & evaluation results](#model--evaluation-results)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [Limitations & ethics](#limitations--ethics)
- [Author](#author)

## The problem

Student dropout is one of the most expensive silent failures in Pakistani
education. A student rarely leaves without warning: attendance slips,
assignments stop arriving, fees are paid later and later, grades trend down,
part-time work hours creep up. But in most institutions nobody sees these
signals together — attendance lives in one register, fees in the accounts
office, grades with teachers — so the first time anyone notices is when the
student simply does not come back. By then the seat, the fee revenue and,
most importantly, the student's education are already lost.

This project combines those scattered signals into one explainable risk
score per student, early enough for a counsellor to intervene: a fee
instalment plan for a student under financial stress, tutoring for one who
is failing subjects, timetable flexibility for one working long hours.

## Features

| Feature | Description |
|---|---|
| 🎯 Dropout probability | Calibrated probability (0–1) that a student leaves before completing the programme |
| 🚦 Risk bands | Low / medium / high / critical bands with configurable thresholds for triage |
| 🔍 Explainable factors | Top contributing signals per student (occlusion-based, model-agnostic), explained against typical-student values |
| 🛟 Recommended interventions | Each factor maps to a concrete action: instalment plan, tutoring, attendance monitoring, counsellor meeting, transport/hostel review… |
| 🤖 Model comparison | Logistic regression vs random forest trained and compared on a hold-out set; best ROC-AUC serves automatically |
| 🌐 REST API | FastAPI service: `/health`, `/model/info`, `/predict`, `/predict/batch` with Pydantic validation |
| 🖥️ Counsellor UI | Streamlit form for scoring one student interactively |
| ⌨️ CLI | Score one student from JSON, a built-in demo profile, or a whole CSV cohort |
| 🧪 Synthetic data engine | Seeded generator (3,000 students) with realistic correlations — engagement, financial-stress and ability latent traits |
| 📊 Offline evaluation | `eval/run_eval.py` trains on one cohort and evaluates on a fresh-seed cohort, writing `eval/results.json` |
| 🐳 Docker ready | `Dockerfile` + `docker-compose.yml` for API and UI services |
| ✅ Tested | 55 pytest tests across data, features, model, predictor, API and CLI |

## How it works

```mermaid
flowchart LR
    A["Student signals<br/>attendance, GPA, fees,<br/>commute, LMS, work hours"] --> B["Feature engineering<br/>one-hot + numeric matrix"]
    B --> C["Serving model<br/>logistic regression vs<br/>random forest, best AUC wins"]
    C --> D["Dropout probability<br/>+ risk band"]
    B --> E["Occlusion explanations<br/>swap each signal for<br/>typical value, measure drop"]
    E --> F["Top contributing factors"]
    D --> G["Recommended interventions<br/>counsellor, instalments,<br/>tutoring, monitoring"]
    F --> G
```

**Signals used (17):** age, study level (school/college/university),
institution type (public/private), attendance %, current GPA, GPA trend over
the last two terms, failed subjects, repeated terms, fee-payment delay
(days), scholarship, commute distance (km), part-time work hours/week, LMS
logins/week, assignments submitted %, extracurricular involvement, hostel
resident, and a counsellor-rated family-support score (1–5).

**Explanations** use a model-agnostic occlusion method: each signal is
replaced one at a time with the typical (median/mode) value from the
training cohort, and the drop in predicted log-odds is that signal's
contribution to this student's risk. Log-odds keep contributions meaningful
even when the probability saturates near 0 or 1.

## Quickstart

```bash
git clone https://github.com/httpstalha/ai-student-dropout-risk-predictor.git
cd ai-student-dropout-risk-predictor

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run the tests (55 tests)
python -m pytest -q

# Run the offline evaluation
python eval/run_eval.py

# Start the API  →  http://localhost:8000/docs
PYTHONPATH=src uvicorn dropout_predictor.api:app --reload

# Or the counsellor UI  →  http://localhost:8501
streamlit run app.py
```

With Docker:

```bash
docker compose up --build
# API → http://localhost:8000/docs   UI → http://localhost:8501
```

No configuration is required to run: the model trains itself on the
synthetic cohort on first use (a few seconds) and is cached in memory.
Settings can be overridden via environment variables — see
[Configuration](#configuration) and `.env.example`.

## API usage

### Score one student — `POST /predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 21, "study_level": "university", "institution_type": "private",
    "attendance_pct": 48, "current_gpa": 1.7, "gpa_trend": -0.6,
    "failed_subjects": 3, "repeated_terms": 1, "fee_delay_days": 75,
    "scholarship": false, "commute_km": 32, "part_time_hours_week": 28,
    "lms_logins_week": 2, "assignments_submitted_pct": 40,
    "extracurricular": false, "hostel_resident": false,
    "family_support_score": 2
  }'
```

Response (real output from this codebase):

```json
{
  "dropout_probability": 0.996,
  "risk_band": "critical",
  "model_used": "logistic_regression",
  "top_factors": [
    {
      "feature": "part_time_hours_week",
      "label": "Part-time work (hours/week)",
      "value": 28.0,
      "impact": 1.0645,
      "explanation": "Part-time work (hours/week) is 28, compared with a typical value of 0.25"
    },
    {
      "feature": "attendance_pct",
      "label": "Attendance (%)",
      "value": 48.0,
      "impact": 0.9399,
      "explanation": "Attendance (%) is 48, compared with a typical value of 77.6"
    },
    {
      "feature": "failed_subjects",
      "label": "Failed subjects",
      "value": 3,
      "impact": 0.8039,
      "explanation": "Failed subjects is 3, compared with a typical value of 1"
    },
    {
      "feature": "assignments_submitted_pct",
      "label": "Assignments submitted (%)",
      "value": 40.0,
      "impact": 0.7978,
      "explanation": "Assignments submitted (%) is 40, compared with a typical value of 71"
    }
  ],
  "recommended_interventions": [
    "Book a counsellor meeting within one week — this student is at immediate risk of leaving.",
    "Notify the class teacher / programme coordinator so support is coordinated.",
    "Discuss timetable flexibility so part-time work does not clash with classes.",
    "Put the student on weekly attendance monitoring and check in after any missed week.",
    "Enrol the student in tutoring for failed subjects and plan re-sit preparation.",
    "Agree an assignment catch-up plan with deadline reminders from a mentor."
  ]
}
```

A healthy profile (95% attendance, GPA 3.7, scholarship, no fee delay)
scores `0.005` → band `low`, with no risk factors and routine monitoring as
the only recommendation.

### Other endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Service status and version |
| `GET /model/info` | Serving model, both candidates' hold-out metrics, training size, band thresholds |
| `POST /predict/batch` | Score up to 1,000 students in one call; returns predictions in request order plus band counts |

Interactive docs are available at `/docs` (Swagger UI) when the API runs.

## CLI usage

```bash
export PYTHONPATH=src

# Model info and metrics
python -m dropout_predictor.cli info

# Built-in demo profiles
python -m dropout_predictor.cli predict --demo high
python -m dropout_predictor.cli predict --demo low

# One student from a JSON file
python -m dropout_predictor.cli predict --input student.json

# A whole cohort from CSV → scored CSV with probability, band, top factor
python -m dropout_predictor.cli batch --input students.csv --output scored.csv

# Regenerate the synthetic sample dataset
python scripts/generate_data.py --rows 200
```

## Model & evaluation results

Two candidate models are trained on a 3,000-student synthetic cohort
(seed 42, dropout rate 20.7%) and evaluated by `eval/run_eval.py` on a
**separate** 5,000-student cohort generated with a different seed (2026,
dropout rate 20.2%), so the numbers measure generalisation to unseen
students:

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic regression** (serving) | **0.896** | 0.519 | **0.810** | **0.633** |
| Random forest | 0.881 | **0.667** | 0.512 | 0.579 |

Confusion matrices at the 0.5 threshold (5,000 eval students):

| Model | True negatives | False positives | False negatives | True positives |
|---|---|---|---|---|
| Logistic regression | 3,231 | 758 | 192 | 819 |
| Random forest | 3,730 | 259 | 493 | 518 |

The serving model is whichever candidate wins on ROC-AUC (logistic
regression here). Both models are trained with balanced class weights,
which deliberately favours **recall** over precision: in an early-warning
system, missing a student who goes on to drop out (false negative) is far
more costly than a counsellor checking in on a student who would have
stayed anyway (false positive). The logistic model catches **81%** of
eventual dropouts in the eval cohort. Institutions can tune the trade-off
via the risk-band thresholds and `MODEL_TYPE` (see Configuration).

> These metrics describe performance on synthetic data with known
> generating structure. Real-world performance depends entirely on the
> quality and representativeness of real institutional data used for
> retraining.

## Project structure

```
ai-student-dropout-risk-predictor/
├── app.py                          # Streamlit counsellor UI
├── data/
│   └── students_sample.csv         # 200-row synthetic sample (seed 42)
├── eval/
│   ├── run_eval.py                 # Offline evaluation on a fresh-seed cohort
│   └── results.json                # Latest evaluation metrics
├── scripts/
│   └── generate_data.py            # Regenerate synthetic datasets
├── src/dropout_predictor/
│   ├── __init__.py
│   ├── config.py                   # Environment-based settings
│   ├── schemas.py                  # Pydantic request/response models
│   ├── data.py                     # Synthetic cohort generator
│   ├── features.py                 # Fixed numeric feature matrix
│   ├── model.py                    # LR vs RF training, bundle persistence
│   ├── predictor.py                # Probability, band, factors, interventions
│   ├── api.py                      # FastAPI service
│   └── cli.py                      # Command-line interface
├── tests/                          # 55 tests (data/features/model/predictor/api/cli)
├── .github/workflows/ci.yml        # CI: install, pytest, offline eval
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Configuration

All settings are optional environment variables with working defaults
(see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `MODEL_TYPE` | `auto` | `auto` (best ROC-AUC serves), `logistic_regression`, or `random_forest` |
| `RANDOM_SEED` | `42` | Seed for synthetic data generation and training |
| `N_TRAIN_SAMPLES` | `3000` | Size of the synthetic training cohort |
| `MEDIUM_THRESHOLD` | `0.15` | Probability at/above which risk is medium |
| `HIGH_THRESHOLD` | `0.35` | Probability at/above which risk is high |
| `CRITICAL_THRESHOLD` | `0.60` | Probability at/above which risk is critical |
| `API_HOST` / `API_PORT` | `0.0.0.0` / `8000` | API bind settings for Docker/uvicorn |

## Limitations & ethics

- **Synthetic data.** The cohort is simulated from assumed relationships
  (engagement, financial stress, ability). Real dropout drivers differ by
  institution, region and programme; retrain and validate on real,
  consented data before any operational use.
- **Support, never punishment.** A risk score must only trigger offers of
  help — counselling, instalments, tutoring. Using it to deny admission,
  withdraw aid, or label students would be both unethical and
  counterproductive.
- **Human in the loop.** Scores prioritise counsellor attention; they do
  not replace judgement. A "critical" flag means "talk to this student
  this week", not "this student will drop out".
- **Fairness.** Signals like commute distance, part-time work and fee
  delays correlate with poverty. Interventions must reduce those burdens,
  not penalise students for them. Audit outcomes by subgroup before and
  during any real deployment.
- **Privacy.** Real student data is sensitive. Any production version needs
  consent, access control, retention limits and compliance with applicable
  data-protection rules.
- **No sensitive attributes.** Gender, religion, ethnicity and similar
  attributes are deliberately not used as features.

## Author

**Muhammad Talha Mazhar** — building AI & automation projects with Python.
GitHub: [@httpstalha](https://github.com/httpstalha)

Part of a daily series of end-to-end AI/ML projects solving real market
problems. Licensed under the [MIT License](LICENSE).
