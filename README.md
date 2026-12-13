# FraudShield

Real-time bank fraud detection: transactions flow through Kafka, are scored by an XGBoost model, stored in PostgreSQL and monitored on a live Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Kafka](https://img.shields.io/badge/Apache%20Kafka-KRaft-231F20?logo=apachekafka&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-EB5E28)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

![Live dashboard](docs/screenshots/dashboard.png)

## Problem and solution

Card fraud is rare (about 2 % of transactions here), looks a lot like normal spending and has to be caught while the payment is happening. A rule list is hard to maintain, and accuracy means nothing on such imbalanced data.

FraudShield scores each transaction as it arrives, using the client's own habits as context. Suspicious ones become alerts, each with the reasons behind the decision, for an analyst to confirm or reject.

## Features

- Synthetic transaction stream with six realistic fraud patterns
- Real-time scoring through Kafka, with offsets committed only once results are stored and published
- Explainable decisions: the three features that weighed the most (SHAP values)
- Alert workflow: open, confirmed, false positive
- REST API for predictions, transactions, alerts and statistics
- Live dashboard: volume, detected frauds, blocked amount, latency, live precision and recall
- The whole stack starts with one command; the model is trained on first start

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Streaming | Apache Kafka (KRaft mode, no Zookeeper) |
| Machine learning | XGBoost, scikit-learn, pandas |
| API | FastAPI |
| Database | PostgreSQL 16, SQLAlchemy |
| Dashboard | Streamlit, Altair |
| Tests | pytest |
| Deployment | Docker Compose |

## Architecture

```mermaid
flowchart LR
    G[Generator] -->|publishes| T1([transactions])
    subgraph Kafka
        T1
        T2([scored-transactions])
        T3([fraud-alerts])
    end
    T1 -->|consumes| S[Scorer<br/>XGBoost]
    S -->|publishes| T2
    S -->|publishes| T3
    S -->|stores| DB[(PostgreSQL)]
    API[FastAPI] <-->|reads and updates| DB
    UI[Streamlit dashboard] -->|HTTP| API
```

`scored-transactions` and `fraud-alerts` are the integration points for downstream consumers.

## Machine learning

### Data and fraud patterns

The data is entirely synthetic; no external dataset is downloaded. The training set holds 100,000 transactions from 100 clients over about 90 days, 2.13 % of them fraudulent.

| Pattern | What happens |
|---|---|
| High amount | 8 to 30 times the client's average |
| Unusual country | Foreign country, 1.5 to 5 times the average |
| Burst | 4 to 8 small payments (1 to 10) a few seconds apart |
| Night | Made between 1 and 4 a.m., 2 to 6 times the average |
| New device | Unknown device, 2 to 6 times the average |
| Risky category | Electronics, gambling, crypto, gift cards or money transfer, 3 to 8 times the average |

Genuine transactions include some noise (foreign trips, new devices, large purchases), so that no single signal gives fraud away.

### Features

| Group | Features |
|---|---|
| Amount | `amount`, `log_amount`, `amount_ratio` (to the client's average) |
| Time | `hour`, `is_night`, `day_of_week` |
| Context | `foreign_country`, `new_device`, `category_code`, `risky_category` |
| Velocity | `tx_count_10m`, `tx_count_1h` |

Training and live scoring share the same code (`ml/features.py`): history features only look at what the client did before the transaction.

### Class imbalance and threshold

- Stratified split: 64 % train, 16 % validation, 20 % test
- XGBoost uses `scale_pos_weight` and early stopping on PR AUC; the logistic regression baseline uses balanced class weights
- Each model's decision threshold maximises F1 on the validation set (0.969 for XGBoost), not the default 0.5

### Results on the test set (20,000 transactions, 427 frauds)

| Model | Precision | Recall | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|
| **XGBoost** | **0.860** | **0.862** | **0.861** | **0.999** | **0.934** |
| Logistic regression | 0.682 | 0.752 | 0.715 | 0.992 | 0.747 |

These figures come from one training run. Retraining elsewhere can move them by a few points, which is why the Model tab screenshot below differs slightly.

| Precision-recall | ROC |
|---|---|
| ![Precision-recall curve](docs/ml/precision_recall_curve.png) | ![ROC curve](docs/ml/roc_curve.png) |

![Confusion matrices](docs/ml/confusion_matrix.png)

![Feature importance](docs/ml/feature_importance.png)

### Offline versus live

The live stream is much denser than the training history: at 5 transactions per second, each of the 100 clients pays every 20 seconds on average. The velocity features then reach values rarely seen in training, which causes extra false positives. Expect a live precision well below the test figure (50 to 55 % in the screenshot above and similar runs).

## Getting started

### Prerequisites

- Docker with Docker Compose
- Git
- Python 3.11 or later, only to run the tests or train outside Docker

### Run

```bash
git clone https://github.com/amineczx/fraudshield.git
cd fraudshield
cp .env.example .env
docker compose up -d --build
```

The first start trains the model, so allow a few minutes before the API is healthy.

| Service | URL or port |
|---|---|
| Dashboard | http://localhost:8502 |
| API | http://localhost:8083 |
| API documentation | http://localhost:8083/docs |
| Kafka | localhost:9094 |
| PostgreSQL | localhost:5434 |

Ports, database credentials and the generator rate are set in `.env`. The default credentials are for local use only.

```bash
docker compose down        # stop
docker compose down -v     # stop and delete the data and the model
```

### Retrain the model

```bash
docker compose exec api python -m ml.train
docker compose restart api scorer
```

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Database and Kafka status |
| POST | `/predict` | Score one transaction |
| GET | `/model/info` | Model version, threshold and metrics |
| GET | `/transactions` | Paginated and filtered transactions |
| GET | `/alerts` | Paginated and filtered alerts |
| PATCH | `/alerts/{alert_id}` | Set `OPEN`, `CONFIRMED` or `FALSE_POSITIVE` |
| GET | `/stats/summary` | Global indicators |
| GET | `/stats/timeseries` | Volume and frauds per minute |
| GET | `/stats/countries` | Transactions and frauds per country |

```bash
# Score a suspicious transaction
curl -X POST http://localhost:8083/predict \
  -H "Content-Type: application/json" \
  -d '{"client_id":"C0007","amount":4800,"category":"crypto","country":"RU","device":"unknown-9f3a2c11","timestamp":"2026-12-13T02:14:00Z"}'

# Latest open alerts with a high score
curl "http://localhost:8083/alerts?status=OPEN&min_score=0.99&page_size=5"

# Confirm alert 1
curl -X PATCH http://localhost:8083/alerts/1 \
  -H "Content-Type: application/json" \
  -d '{"status":"CONFIRMED"}'

# Indicators
curl http://localhost:8083/stats/summary
```

## Tests

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest
```

To rebuild the model and the charts of `docs/ml/` locally:

```bash
python -m ml.train
python -m ml.evaluate
```

## Screenshots

### Alerts with scores and reasons

![Alerts](docs/screenshots/alerts.png)

### Model tab

![Model tab](docs/screenshots/model.png)

### API documentation

![Swagger](docs/screenshots/api-swagger.png)

### Prediction on a fraudulent transaction

![Prediction](docs/screenshots/api-predict.png)

## Project structure

```
fraudshield/
├── app/          FastAPI service, database models
├── generator/    Synthetic clients and transactions
├── ml/           Features, training, evaluation
├── scorer/       Kafka consumer that scores in real time
├── dashboard/    Streamlit dashboard
├── tests/        pytest suite
├── docs/         Charts and screenshots
└── docker-compose.yml
```

## Possible improvements

- Train on history that matches the live rate, or make velocity features relative to each client's usual pace.
- Keep client history in a shared store (such as Redis) to run several scorers.
- Feed analyst decisions back into retraining and monitor model drift.

## Author

Mohamed Amine Bahadi - [github.com/amineczx](https://github.com/amineczx)

## License

Released under the [MIT License](LICENSE).
