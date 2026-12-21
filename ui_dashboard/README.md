# Dashboard and model service

One local server connects every part of the project:

| URL | What it is |
| --- | --- |
| `http://127.0.0.1:8000/ui` | Gradio dashboard |
| `POST http://127.0.0.1:8000/summarize` | Model service used by the Express backend |
| `GET http://127.0.0.1:8000/health` | Health and model status |
| `GET http://127.0.0.1:8000/systems` | Which systems can answer |

```text
Browser -> Gradio (/ui) -------------------------------+
                                                       +-> Qwen2.5-3B + LoRA adapters (sft / dpo)
Client -> Express :3000 /api/summarize -> POST :8000/summarize
```

## Dashboard tabs

1. **Summarise**: paste an article and compare Lead-1, Zero-shot (Base), Final SFT and DPO. Each output gets the notebook 08 checks, plus ROUGE if a reference is given. It can also send the request through the Express backend.
2. **test_500 explorer**: the saved predictions from notebooks 06 and 07 for the 500 test articles, with filters such as "number not in article" and "high overlap".
3. **Results**: final scores, quality checks, complete vs truncated, SFT runs, B1 human evaluation, B2 copy-adjusted comparison and saved figures.
4. **Data**: cleaning steps, delivered files and EDA findings.
5. **Status**: model, adapter and backend status.

Tabs 2–4 read the committed CSVs in `output/` and need no GPU or model download.

## Run

From the repository root (Python 3.11+):

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; use source .venv/bin/activate elsewhere
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r ui_dashboard/requirements.txt
python -m ui_dashboard.service
```

Then open http://127.0.0.1:8000/ui.

To connect the Express backend, set these in `.env` and run `npm start`:

```bash
MODEL_SERVICE_URL=http://127.0.0.1:8000
MODEL_TIMEOUT_MS=300000   # the 3B model needs more than 5 s on CPU
```

## Live models

The live models need a GPU to be practical. On a laptop CPU or a small server one summary takes a minute or more, so for a demo without a GPU use the saved results (tabs 2–4) and Lead-1; the model service then answers with Lead-1 and `fallback: true`.

The adapters are not in Git. Download them from the Kaggle runs (or the team Drive folder `models_adapters`) and place the folder or ZIP in `output/adapters/` (already ignored by Git):

```text
output/adapters/exp3_3b_final_adapter/    or exp3_3b_final_adapter.zip   (Final SFT, notebook 03)
output/adapters/dpo_adapter/              or dpo_adapter.zip             (DPO, notebook 04)
```

The first request downloads `Qwen/Qwen2.5-3B-Instruct` (about 6 GB) at the revision used in notebooks 06 and 07, then loads both adapters on one copy of the base model. Zero-shot works without adapters. Lead-1 needs no model.

Generation follows notebooks 06 and 07: clean the text, cut the article at 1,024 Qwen tokens, greedy decoding, 128 new tokens, and the strict prompt by default. The training prompt from `train_sft.jsonl` can be selected in the dashboard.

| Variable | Default | Meaning |
| --- | --- | --- |
| `BASE_MODEL` | `Qwen/Qwen2.5-3B-Instruct` | Hub id, or a local folder with the downloaded model |
| `SFT_ADAPTER` / `DPO_ADAPTER` | `output/adapters/...` | Adapter folder or ZIP |
| `ENABLE_MODELS` | `true` | `false` serves Lead-1 and the saved results only |
| `MODEL_DTYPE` | `auto` | `float16` on GPU, `bfloat16` on CPU |
| `DEFAULT_SYSTEM` | `sft` | System used by `POST /summarize` when none is given |
| `FALLBACK_TO_LEAD` | `true` | Answer with Lead-1 if the model is unavailable |
| `DASHBOARD_PORT` | `8000` | Server port |
| `BACKEND_URL` | `http://127.0.0.1:3000` | Express backend checked by the dashboard |
