# Secure-Pay Sentinel (SPS)

Agentic multi-modal framework for detecting UPI payment fraud and deepfake / forged identity images.

An **Investigator Agent** coordinates specialist ML models (text and vision), checks past fraud history stored in Supabase, and returns a forensic report through a FastAPI backend and a web dashboard.

## Features

- **UPI case investigation:** scores a transaction remark for scam/phishing language and checks the UPI ID against known fraud history.
- **Identity / deepfake check:** classifies an uploaded image as real or fake.
- **Fraud memory:** Supabase (PostgreSQL + pgvector) stores past cases for lookup.
- **Dashboard:** a single-page web UI served by the backend at `/`.

## Tech Stack

| Layer | Tools |
|-------|-------|
| Backend | FastAPI, Uvicorn, Pydantic |
| Text model | PyTorch, HuggingFace Transformers (DistilBERT), NLTK |
| Vision model | PyTorch, torchvision (ResNet50), OpenCV |
| Anomaly model | scikit-learn, SMOTE (UPI payments) |
| Database | Supabase (PostgreSQL + pgvector) |
| Frontend | HTML templates (Jinja2), JavaScript |

## Project Structure

```text
AI_Fraud_Detect/
├── backend/
│   ├── main.py                 # FastAPI app and routes
│   ├── agent/investigator.py   # Investigator Agent (orchestrates the models)
│   ├── db/
│   │   ├── supabase_client.py  # Supabase access layer
│   │   └── supabase_schema.sql # Database schema
│   └── requirements.txt        # Backend-only dependencies
├── ml_models/
│   ├── text_model/             # DistilBERT text fraud classifier + UPI anomaly script
│   ├── vision_model/           # ResNet50 real/fake image classifier
│   ├── fusion/                 # Combines model outputs
│   └── api.py                  # Standalone API for the models
├── templates/index.html        # Dashboard
├── static/                     # CSS / JS / images
├── frontend/                   # Frontend notes
├── task/                       # Implementation plan
├── requirements.txt            # Full project dependencies
└── .env                        # Secrets (not committed)
```

## Getting Started

### Prerequisites

- Python 3.10+
- A [Supabase](https://supabase.com) project (optional for model-only use)
- A CUDA GPU is recommended for training, but not needed for inference

### Setup

```bash
git clone <repo-url>
cd AI_Fraud_Detect

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Environment variables

Create a `.env` file in the project root:

```env
SUPABASE_URL=your-supabase-project-url
SUPABASE_KEY=your-supabase-key
```

Run `backend/db/supabase_schema.sql` in the Supabase SQL editor to create the tables.

### Model weights

Trained weights are loaded from `ml_models/text_model/saved_model/` and `ml_models/vision_model/saved_models/`. To train them yourself:

```bash
python ml_models/text_model/train.py
python ml_models/vision_model/train.py   # expects Dataset/Train and Dataset/Validation
```

### Run the server

From the project root:

```bash
uvicorn backend.main:app --reload
```

- Dashboard: http://127.0.0.1:8000/
- Interactive API docs: http://127.0.0.1:8000/docs

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Dashboard |
| POST | `/investigate/upi` | Investigate a UPI case. Body: `upi_id`, `remark`, `amount`, optional `sender_id` |
| POST | `/investigate/identity` | Upload an image (`file`) for deepfake check. Optional query `related_upi` |
| GET | `/intelligence/history/{upi_id}` | Fraud history for a UPI ID |

Example:

```bash
curl -X POST http://127.0.0.1:8000/investigate/upi \
  -H "Content-Type: application/json" \
  -d '{"upi_id": "scammer@upi", "remark": "Claim your prize, pay fee now", "amount": 4999}'
```

## Models

See [`ml_models/README.md`](ml_models/README.md) for details on the text and vision models, training, and sample results.

## Contributing

1. Create a branch: `git checkout -b feature/your-feature`
2. Commit your changes and open a pull request.

## License

Add a license of your choice (e.g. MIT) before publishing.
