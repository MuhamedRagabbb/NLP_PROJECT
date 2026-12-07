# Arabic News Summarisation with a Decoder-only LLM

Generate a short, faithful, fluent Arabic summary of a news article.
Model: `Qwen/Qwen2.5-1.5B-Instruct`, fine-tuned with SFT + QLoRA on **XL-Sum Arabic**.

## Team and branches

| Part | Owner | Branch |
|---|---|---|
| Data engineering & preprocessing | Mohamed Ali | `feature/data-preprocessing` |
| Training (SFT / QLoRA) | Mohamed Ragab | `feature/training` |
| Inference & evaluation | Mohamed Zaki | `feature/inference-eval` |
| Baselines | Ahmed Tarek | `feature/baselines` |
| Backend API | Youssef | `feature/api` |
| Frontend | Walid | `feature/frontend` |

Workflow: each part is developed on its own branch → Pull Request into `Dev` → `Dev` is merged into `main` when everything works.

## Repository structure

```
src/data_prep.py          shared data functions (cleaning, truncation, prompt building)
scripts/prepare_data.py   builds all data files from the raw download
feature_data_preprocessing.ipynb   EDA, findings and preprocessing decisions
```

## Data

Source: [XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum) Arabic (BBC Arabic), licence CC BY-NC-SA 4.0.
Official splits: 37,519 / 4,689 / 4,689. After cleaning, train = **37,079** (val/test unchanged).

The prepared files are **not stored in this repo** (too large for GitHub). They live in the shared Drive folder `Qwen_FineTuning/data/`:

| File | Rows | Used for |
|---|---:|---|
| `train_sft.jsonl` | 37,079 | training |
| `validation_sft.jsonl` | 4,689 | evaluation during training |
| `test_500_sft.jsonl` | 500 | inference & final evaluation |
| `test_500.jsonl` | 500 | baselines, references, error analysis |

Rebuild everything from scratch (≈ 5 minutes):

```bash
pip install pandas transformers huggingface_hub
python scripts/prepare_data.py --data-dir <path/to/data>
```

### Rules for every part

- Evaluate **every** system on `test_500` only — never re-sample.
- Training: `SFTConfig(max_length=1280)` — the longest example is 1,240 tokens.
- Inference and API: build inputs with `src.data_prep.prepare_article` / `build_prompt` so they match the training format exactly; `max_new_tokens = 128`.
- Keep the `id` column in every results file.

## Results

_To be added by the evaluation part._
