[Project home](../README.md)

# Application API

The Express backend receives an Arabic article and forwards it to the model service.

```text
Client -> POST /api/summarize -> Node.js / Express
                              -> POST /summarize -> Python model service
                              <- Summary          <-
```

The model service contract accepts `text` and optional `max_length` and `min_length`, and returns a JSON object containing a `summary` string. Connect a real model service through `MODEL_SERVICE_URL` when it is available.

### Setup and run

Requires Node.js 18 or newer. Run these commands from the repository root.

```bash
npm install
```

Copy `.env.example` to `.env` if it does not already exist:

```bash
cp -n .env.example .env
```

Windows PowerShell alternative:

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

```bash
npm start
```

The backend runs on http://127.0.0.1:3000 by default.

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | API process status |
| POST | `/api/summarize` | Submit an article for summarization |
| GET | `/docs` | Interactive Swagger documentation |
| GET | `/openapi.json` | OpenAPI specification |

Example JSON body for `POST /api/summarize`:

```json
{
  "text": "أعلنت الجامعة عن إطلاق برنامج تدريبي جديد للطلاب في مجال الذكاء الاصطناعي.",
  "maxLength": 130,
  "minLength": 30
}
```

Only `text` is required. It must be nonempty and no longer than 20,000 characters. The length options are optional integers forwarded to the model service.

The response includes `summary`, `source`, `inputChars` and `summaryChars`. `source: "model"` indicates that the configured upstream returned a summary; it does not guarantee that a trained model generated it. If the upstream fails and fallback is enabled, `source: "mock"` returns the original article with a note. An unavailable model returns HTTP 502 when fallback is disabled.

### Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `3000` | API port |
| `MODEL_SERVICE_URL` | `http://127.0.0.1:8000` | Python model service URL |
| `MODEL_TIMEOUT_MS` | `5000` | Request timeout in milliseconds |
| `USE_MOCK_FALLBACK` | `true` | Return original text if upstream service fails |

### Test the API integration

The included FastAPI mock returns the first two sentences of an article. It is for integration testing, not a trained summarizer. Run it in a separate terminal with Python 3.10 or newer:

```bash
cd mock-model-service
python -m pip install fastapi uvicorn
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

With both services running, submit an article using Swagger at http://127.0.0.1:3000/docs. The backend will report `source: "model"` because it received a response from the mock upstream service.

To run the backend tests, stop the mock service first (the fallback test expects the upstream service to be unavailable), make sure fallback is enabled and install the Node.js dependencies:

```bash
npm test
```
