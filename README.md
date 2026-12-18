# Arabic Article Summarization

An Arabic NLP project for generating concise, source-grounded summaries of news articles. The project combines XL-Sum data preparation, decoder-only language model fine-tuning, preference optimization, evaluation, and a REST API for application integration.

The goal is to improve Arabic summarization while reducing unsupported information, rather than optimizing reference overlap alone.

## Project overview

```text
XL-Sum Arabic
  -> Data cleaning, leakage checks and faithfulness filtering
  -> Supervised fine-tuning (SFT) with QLoRA
  -> Direct preference optimization (DPO)
  -> Inference and evaluation on a fixed test set
  -> Model service integration through the REST API
```

- **Data:** cleaned articles, conversational training examples and preference pairs.
- **Training:** Qwen2.5-1.5B and Qwen2.5-3B Instruct models trained on Kaggle using QLoRA.
- **Evaluation:** Arabic-aware ROUGE, summary length, validation loss and unsupported-number flags.
- **Application:** Node.js/Express API that calls a separate Python model service. A lightweight FastAPI mock is included for integration testing; the trained-model serving application and frontend are not included in this repository.

## Dataset and preprocessing

The project uses the Arabic subset of **XL-Sum**. The preparation pipeline removes URLs, boilerplate and excess whitespace, checks training duplicates and leakage, and filters training/validation examples using a numerical and lexical faithfulness heuristic. This filter is not a complete factual correctness check.

| Prepared dataset | Rows | Purpose |
| --- | ---: | --- |
| `train_sft.jsonl` | 18,262 | SFT training |
| `validation_sft.jsonl` | 2,467 | Validation and model evaluation |
| `test_500_sft.jsonl` | 500 | Fixed held-out inference test |
| `test_500.jsonl` | 500 | Raw test articles and references |
| `dpo_pairs_lead.jsonl` | 5,000 | Available preference pairs (1,000 used in the recorded DPO run) |

SFT examples contain `id`, `prompt`, `completion` and `truncated`. DPO examples contain `id`, `prompt`, `chosen` and `rejected`; the recorded DPO run uses lead-sentence preferences built from the rejected training pool.

The dataset files are kept outside Git. See [Data pipeline](docs/data.md) for detailed data preparation and [Data preprocessing notebook](notebooks/feature_data_preprocessing.ipynb) for the original analysis. The actual training and evaluation settings are recorded in the experiment notebooks below.

To rebuild the datasets from the repository root (Python 3.12 recommended):

```bash
python -m pip install pandas transformers huggingface-hub
python scripts/prepare_data.py --data-dir "/path/to/data"
python scripts/prepare_dpo.py --data-dir "/path/to/data"
```

Replace the data directory with your own path. Internet access is needed to download the original data and tokenizer if they are not cached.

## Model training

The experiments increase model capacity before expanding the training data and applying preference optimization.

| Experiment | Base model | Training data | Method |
| --- | --- | --- | --- |
| SFT 1.5B | Qwen2.5-1.5B-Instruct | 8,000 examples | QLoRA |
| SFT 3B | Qwen2.5-3B-Instruct | Same 8,000 examples | QLoRA |
| Full SFT 3B | Qwen2.5-3B-Instruct | 18,262 examples in total | Continue the 3B SFT adapter on the remaining 10,262 rows |
| DPO 3B | Full SFT 3B | 1,000 preference pairs | DPO with a frozen SFT reference adapter |

SFT uses 4-bit NF4 quantization, LoRA on attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`), and loss on assistant completion tokens. The recorded SFT stages train for one epoch each with learning rate `2e-5`, seed `42` and maximum sequence length `2304`. DPO uses one epoch, learning rate `5e-6` and `beta=0.1`.

### Notebooks

| Notebook | Purpose |
| --- | --- |
| [01 - SFT 1.5B](notebooks/01_sft_1.5b_8k.ipynb) | Establish a smaller-model baseline |
| [02 - SFT 3B](notebooks/02_sft_3b_8k.ipynb) | Compare model capacity on the same subset |
| [03 - Full SFT 3B](notebooks/03_sft_3b_full.ipynb) | Continue training on the remaining rows |
| [04 - DPO](notebooks/04_dpo_1k.ipynb) | Optimize preferred summaries and compare against Full SFT |
| [05 - SFT 8K inference](notebooks/05_inference_sft_8k.ipynb) | Historical 8K adapter test |
| [06 - Full SFT inference](notebooks/06_inference_sft_full.ipynb) | Evaluate Base and Full SFT on 500 test articles |
| [07 - DPO inference](notebooks/07_inference_dpo.ipynb) | Evaluate DPO on the same test set and reuse saved Base predictions |
| [Final comparison](notebooks/final_comparison.ipynb) | Consolidated training and evaluation results with visualizations |

For training, use Kaggle with internet access and two T4 GPUs. Attach the required JSONL files and, for continued training or DPO, the corresponding SFT adapter. Each notebook includes installation commands, input requirements and output instructions. The inference notebooks use one T4 GPU.

## Evaluation and results

The final inference comparison uses the same 500 test articles, IDs, references, strict Arabic prompt and greedy decoding (`max_new_tokens=128`). Full SFT and DPO use the same FP16 base checkpoint for this test. The 100-article SFT validation sample and 2,467-article DPO validation run are reported separately from the test set.

### SFT validation

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Full validation loss |
| --- | ---: | ---: | ---: | ---: |
| 1.5B SFT (8K) | 24.97 | 9.85 | 21.02 | 1.4959 |
| 3B SFT (8K) | 28.97 | 13.22 | 24.48 | 1.3258 |
| 3B Full SFT | 28.38 | 12.70 | 24.51 | 1.3044 |

ROUGE is mean F1 multiplied by 100 on the shared 100 validation articles; loss is measured on the full validation set.

### Final test results (500 articles)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Mean words | Number flags | Flagged summaries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base 3B | 16.47 | 4.34 | 12.64 | 41.93 | 20 | 4.0% |
| Full SFT 3B | **25.74** | **10.37** | **22.18** | 17.90 | 29 | 5.8% |
| DPO 3B | 25.04 | 10.20 | 21.65 | 18.51 | 24 | 4.8% |

Full SFT achieves the highest test ROUGE. DPO retains most of that overlap while reducing summaries containing unsupported number tokens from 29 to 24 (17.2% relative to Full SFT). The paired DPO validation run also reduces the number-flag rate from 3.16% to 1.86% (78 to 46 out of 2,467). The DPO validation and final test use different prompts and precision, so their raw scores should not be ranked against each other.

An unsupported-number flag is a limited factuality proxy, not an overall hallucination rate. The test reduction is not conclusive at the 95% confidence level, and the manual review of factual errors and main-event coverage is not yet complete. The experiments show a trade-off rather than establishing a definitive checkpoint for deployment.

### View or rerun the comparison

The [final comparison notebook](notebooks/final_comparison.ipynb) contains charts for loss, ROUGE, numerical flags, summary length, complete vs truncated articles, paired changes and confidence intervals. It reads saved result CSVs and requires no model downloads or GPU.

```bash
python -m pip install jupyter pandas numpy matplotlib
jupyter notebook notebooks/final_comparison.ipynb
```

Open the notebook and run all cells. The core comparison works with the saved results; the optional DPO training log and completed human-review files can be added later. The historical 8K inference run is not required by the final detailed test comparison.

## Repository structure

```text
notebooks/           Data analysis, training, inference and comparison
output/              Saved experiment CSVs and figures
  01_sft_1.5b_8k/
  02_sft_3b_8k/
  03_sft_3b_full/
  04_dpo_1k/
  06_inference_sft_full/
  07_inference_dpo/
  adapters/          Local adapter ZIP archives (excluded from Git)
scripts/             Dataset and DPO pair preparation commands
src/                 Python data helpers and Node.js API implementation
mock-model-service/  FastAPI mock for API integration testing
test/                Backend API tests
docs/                Data pipeline documentation
```

The original JSONL datasets and trained adapter archives are not committed. Keep the required dataset files and adapters with your Kaggle inputs or local experiment storage.

## Application API

The Express backend receives an Arabic article and forwards it to the model service.

```text
Client -> POST /api/summarize -> Node.js / Express
                              -> POST /summarize -> Python model service
                              <- Summary          <-
```

The model service contract accepts `text` and optional `max_length` and `min_length`, and returns a JSON object containing a `summary` string. Connect a real model service through `MODEL_SERVICE_URL` when it is available.

### Setup and run

Requires Node.js 18 or newer. From the repository root:

```bash
npm install
```

Copy `.env.example` to `.env` if it does not already exist:

```bash
cp .env.example .env
```

Windows PowerShell alternative:

```powershell
Copy-Item .env.example .env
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

## Project contributions

- Data engineering and preprocessing: Mohamed Ali
- Model training, experiment evaluation and comparison: Mohamed Ragab
- Model service and inference integration: Mohamed Zaki
- Backend API: Youssef
- Frontend: Walid

