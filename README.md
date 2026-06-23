# SentimentAPI – Fine-tuned BERT Classifier

> A production-ready REST API for 3-class sentiment analysis (**POSITIVE / NEUTRAL / NEGATIVE**) powered by a fine-tuned BERT model, served via FastAPI.

---

## 🗂️ Project Structure

```
SentimentAPI/
├── src/
│   ├── api/
│   │   ├── main.py          # FastAPI app entry point
│   │   ├── router.py        # Route handlers
│   │   ├── schema.py        # Pydantic request/response models
│   │   └── model_loader.py  # Model loading & inference
│   ├── train/
│   │   ├── train.py         # Fine-tuning script (GPU)
│   │   ├── dataset.py       # Dataset loading & tokenization
│   │   └── config.py        # Training hyperparameters
│   └── utils/
│       └── preprocessing.py # Text cleaning utilities
├── tests/
│   ├── test_api.py          # API integration tests
│   └── test_model.py        # Model unit tests
├── saved_model/             # Fine-tuned model (gitignored)
├── app_demo.py              # Streamlit demo UI
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## ⚡ Quick Start (Pre-trained Shortcut)

No GPU needed — uses `nlptown/bert-base-multilingual-uncased-sentiment` mapped to 3 classes.

```bash
# 1. Clone & setup environment
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 2. Copy environment config
copy .env.example .env

# 3. Start the API
uvicorn src.api.main:app --reload

# 4. Open in browser
# Swagger UI: http://localhost:8000/docs
# Health:     http://localhost:8000/health

# 5. Run the Streamlit demo (separate terminal)
streamlit run app_demo.py
```

---

## 🔬 Fine-tune on Your GPU

```bash
# Train bert-base-uncased on tweet_eval/sentiment (3 classes)
# Requires CUDA GPU with 4GB+ VRAM
python -m src.train.train

# After training completes (~20 min), hot-reload without restarting:
curl -X POST http://localhost:8000/model/reload
```

Training config (override via `.env`):
| Parameter | Default |
|---|---|
| Base model | bert-base-uncased |
| Dataset | tweet_eval/sentiment |
| Epochs | 5 |
| Batch size | 32 |
| Learning rate | 2e-5 |
| Mixed precision | fp16 |

---

## 🌐 API Reference

### `GET /health`
```json
{
  "status": "ok",
  "model_name": "nlptown/bert-base-multilingual-uncased-sentiment",
  "device": "cuda",
  "is_fine_tuned": false,
  "version": "1.0.0"
}
```

### `POST /predict`
```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "I absolutely loved this product!"}'
```
```json
{
  "label": "POSITIVE",
  "score": 0.9821,
  "all_scores": {
    "NEGATIVE": 0.0089,
    "NEUTRAL": 0.0090,
    "POSITIVE": 0.9821
  },
  "text_preview": "I absolutely loved this product!"
}
```

### `POST /predict/batch`
```bash
curl -X POST http://localhost:8000/predict/batch \
     -H "Content-Type: application/json" \
     -d '{"texts": ["Great!", "Terrible.", "It is okay."]}'
```

### `POST /model/reload`
Hot-swaps the model after fine-tuning (no server restart needed).

---

## 🧪 Testing

```bash
pytest tests/ -v
```

---

## 🐳 Docker

```bash
# Build and start all services
docker-compose up --build

# API:  http://localhost:8000/docs
# Demo: http://localhost:8501
```

---

## 🗺️ Model Strategy

```
saved_model/ exists?
    YES → Load fine-tuned bert-base-uncased (3-class direct output)
    NO  → Load nlptown/bert-base-multilingual-uncased-sentiment
          Map 5-star → 3 classes:
            1★ + 2★ → NEGATIVE
            3★      → NEUTRAL
            4★ + 5★ → POSITIVE
```

After fine-tuning, call `POST /model/reload` to switch to the custom model instantly.

---

## 📊 Expected Performance (Fine-tuned)

| Metric | Expected |
|---|---|
| Accuracy | ~72–75% (tweet_eval test set) |
| Macro F1 | ~70–73% |
| Inference (GPU) | < 20ms / text |
| Inference (CPU) | < 200ms / text |
# Sentiment-analysis
