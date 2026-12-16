# Arabic Article Summarizer API (Backend)

Backend API for the Arabic Text Summarisation project. Built with **Node.js + Express**.
It receives an Arabic article, forwards it to the Python/FastAPI model service, and
returns the summary. If the model service is not available, it returns the original
text as a **mock** summary so the frontend can keep working.

## Roles
- **Backend API (this repo):** Youssef — branch `feature/api`
- **Model / Inference:** Mohamed Zaki — provides the Python/FastAPI service at `MODEL_SERVICE_URL`
- **Frontend:** Walid

## Requirements
- Node.js 18+ (tested on v22)

## Setup
```bash
npm install
cp .env.example .env   # on Windows: copy .env.example .env
```

## Run
```bash
npm start
```
Then open:
- Swagger docs: http://127.0.0.1:3000/docs
- Health check: http://127.0.0.1:3000/health

Stop the server with `Ctrl + C`.

## Endpoints
| Method | Path             | Description                         |
|--------|------------------|-------------------------------------|
| GET    | `/health`        | Service status                      |
| POST   | `/api/summarize` | Summarise an Arabic article         |
| GET    | `/docs`          | Swagger UI (interactive API docs)   |
| GET    | `/openapi.json`  | Raw OpenAPI spec                    |

### POST /api/summarize
Request body:
```json
{ "text": "النص العربي هنا", "maxLength": 130, "minLength": 30 }
```
Response:
```json
{
  "summary": "...",
  "source": "model",
  "inputChars": 210,
  "summaryChars": 58
}
```
- `source: "model"` → real summary from Zaki's service.
- `source: "mock"`  → model unavailable; original text returned (fallback).

## Environment variables (.env)
| Variable            | Default                  | Meaning                                   |
|---------------------|--------------------------|-------------------------------------------|
| `PORT`              | `3000`                   | Port the API listens on                   |
| `MODEL_SERVICE_URL` | `http://127.0.0.1:8000`  | URL of the Python model service           |
| `MODEL_TIMEOUT_MS`  | `5000`                   | Timeout when calling the model service    |
| `USE_MOCK_FALLBACK` | `true`                   | Return original text if the model is down |

## Testing a real summary (optional mock model)
To see `source: "model"` without Zaki's real model, run the included mock:
```bash
cd mock-model-service
pip install fastapi uvicorn
uvicorn app:app --host 127.0.0.1 --port 8000
```
Keep it running, then call `/api/summarize` again.

## Run the tests
```bash
npm test
```

## Data pipeline (Python)
Dataset engineering & preprocessing: **Mohamed Ali** — branch `feature/data-preprocessing`.
Files, row counts, the main data finding and the commands to rebuild every data file: [`docs/data.md`](docs/data.md).
Analysis notebook: `feature_data_preprocessing.ipynb`. Code: `src/data_prep.py`, `scripts/prepare_data.py`, `scripts/prepare_dpo.py`.
