# SentimentAPI – Fine-tuned BERT Classifier

## Project Overview

A production-ready **REST API** that exposes a fine-tuned BERT model for sentiment analysis. The model will be trained (fine-tuned) on the SST-2 / IMDB dataset to classify text as **Positive**, **Negative**, or **Neutral**. The API will be served via **FastAPI**, containerized with **Docker**, and include a small **Streamlit** demo UI.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Model | `bert-base-uncased` fine-tuned via HuggingFace Transformers |
| Training | PyTorch + HuggingFace `Trainer` API |
| Dataset | SST-2 (binary) or IMDB (binary), extendable to 3-class |
| API Server | FastAPI + Uvicorn |
| Serialization | `model.save_pretrained()` → loaded at API startup |
| Demo UI | Streamlit |
| Containerization | Docker + docker-compose |
| Testing | Pytest + httpx |
| Config | Pydantic Settings + `.env` |

---

## Project Requirements

### Functional Requirements
- Accept raw text input (single or batch) via REST endpoint
- Return sentiment label + confidence score
- Support multi-label output (Positive / Negative / Neutral)
- Provide a `/health` endpoint for liveness checks
- Provide a `/docs` Swagger UI (FastAPI auto-generated)

### Non-Functional Requirements
- Response time < 200 ms for single short texts (CPU)
- Model loaded once at startup (not per-request)
- Clean error handling with proper HTTP status codes
- Configurable via environment variables
- Fully Dockerized for easy deployment

---

## Step-by-Step Project Analysis

### Phase 1 — Project Scaffold & Environment
> Set up directories, virtual environment, and all dependencies.

```
SentimentAPI/
├── data/                   # raw + processed datasets
├── notebooks/              # exploratory analysis (optional)
├── src/
│   ├── train/
│   │   ├── train.py        # fine-tuning script
│   │   ├── dataset.py      # dataset loading + tokenization
│   │   └── config.py       # training hyperparameters
│   ├── api/
│   │   ├── main.py         # FastAPI app entry point
│   │   ├── router.py       # /predict, /batch, /health routes
│   │   ├── schema.py       # Pydantic request/response models
│   │   └── model_loader.py # loads saved model at startup
│   └── utils/
│       └── preprocessing.py
├── saved_model/            # fine-tuned model weights (gitignored)
├── tests/
│   ├── test_api.py
│   └── test_model.py
├── app_demo.py             # Streamlit demo UI
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

### Phase 2 — Data Preparation
- Load **SST-2** from HuggingFace `datasets` library
- Tokenize with `BertTokenizerFast` (max_length=128, padding, truncation)
- Split into train / validation / test sets
- Optionally extend with IMDB for richer negative examples

---

### Phase 3 — Model Fine-Tuning
- Load `bert-base-uncased` with `BertForSequenceClassification(num_labels=2)`
- Configure training with `TrainingArguments`:
  - epochs: 3
  - batch size: 16
  - learning rate: 2e-5
  - warmup steps, weight decay
- Use HuggingFace `Trainer` for training loop
- Evaluate with accuracy + F1 on validation set
- Save model with `model.save_pretrained("./saved_model")` and tokenizer too

---

### Phase 4 — FastAPI Inference API
- Load saved model + tokenizer at app startup (lifespan event)
- Expose endpoints:
  - `GET /health` → `{"status": "ok", "model": "bert-sentiment-v1"}`
  - `POST /predict` → `{"text": "..."} → {"label": "POSITIVE", "score": 0.98}`
  - `POST /batch` → `{"texts": [...]} → [{"label":..., "score":...}, ...]`
- Use `torch.no_grad()` for inference
- Softmax over logits to get probabilities

---

### Phase 5 — Streamlit Demo UI
- Text input box
- Submit → calls the FastAPI `/predict` endpoint
- Display sentiment badge (color-coded) + confidence bar
- Batch mode: paste multiple lines

---

### Phase 6 — Dockerization
- `Dockerfile`: Python 3.11-slim base, copy src, install deps, run uvicorn
- `docker-compose.yml`: API service + optional Streamlit service

---

### Phase 7 — Testing
- Unit tests for preprocessing and tokenization
- Integration tests for API endpoints using `httpx.AsyncClient`
- Accuracy assertion on test split

---

## Open Questions

> [!IMPORTANT]
> **Q1: Dataset choice** — Should we use SST-2 (2-class: Positive/Negative) or extend to 3-class (Positive / Negative / Neutral)? SST-2 is faster to train and well-benchmarked.

> [!IMPORTANT]
> **Q2: Training compute** — Do you have a GPU available, or should we optimize for CPU-only training (smaller batch, fewer epochs)? Alternatively, we can use Google Colab for the training phase and only deploy the saved model.

> [!IMPORTANT]
> **Q3: Deployment target** — Local only, or do you want to deploy the API to a cloud service (e.g., Railway, Render, HuggingFace Spaces)?

> [!NOTE]
> **Q4: Pre-trained shortcut** — We can skip fine-tuning entirely and use `nlptown/bert-base-multilingual-uncased-sentiment` (already fine-tuned on reviews) from HuggingFace Hub to get the API running immediately, then optionally fine-tune later.

---

## Verification Plan

### Automated Tests
```bash
pytest tests/ -v
```

### Manual Verification
1. Run API locally: `uvicorn src.api.main:app --reload`
2. Open `http://localhost:8000/docs` and test via Swagger UI
3. Run Streamlit demo: `streamlit run app_demo.py`
4. Build Docker image: `docker-compose up --build`
