# Data pipeline: XL-Sum Arabic

Owner: **Mohamed Ali** (dataset engineering & preprocessing). Any change to the data goes through the data owner and this repository. Nobody edits data files locally.

## Files (Google Drive: `Qwen_FineTuning/data/`)

Data files are **not** stored in Git. They live in the shared Drive folder and are rebuilt with the scripts below.

| File | Rows | Used for |
|---|---:|---|
| `train_sft.jsonl` | 18,262 | SFT training (`prompt` / `completion`) |
| `validation_sft.jsonl` | 2,467 | Evaluation during training, best checkpoint |
| `test_500_sft.jsonl` | 500 | Inference and evaluation of **every** system |
| `test_500.jsonl` | 500 | Baselines (Lead-1), references, error analysis |
| `train_clean.jsonl`, `validation_clean.jsonl` | 18,262 / 2,467 | Cleaned raw columns |
| `dpo_pairs_lead.jsonl` | 5,000 | DPO bonus (`prompt` / `chosen` / `rejected`) |

## How the training data is split

```
37,079  train rows after cleaning
 ├── 18,262  summary supported by the article   -> SFT
 └── 18,817  summary NOT supported by the article
      ├──  5,000  -> DPO pairs (original summary = rejected)
      └── 13,817  unused (more DPO pairs if needed: --n-pairs)
test: 4,689 rows, never filtered; everyone evaluates on the fixed test_500 sample.
```

## Main data finding

In XL-Sum the summary is the BBC lead sentence, which was removed from the article. About **48% of summary words** and **70% of the numbers in summaries** are not in the article (notebook, EDA Q10). Training on these rows teaches the model to invent facts. `is_faithful` keeps a row only if every number in the summary is in the article and at most 50% of its content words are new.

## Rebuild the data

From the repository root:

```bash
# 1) cleaning, faithfulness filter, test_500, SFT files
python scripts/prepare_data.py --data-dir /content/drive/MyDrive/Qwen_FineTuning/data

# 2) DPO pairs, chosen = first sentence of the article (no model needed)
python scripts/prepare_dpo.py --data-dir /content/drive/MyDrive/Qwen_FineTuning/data

# 3) after SFT: chosen = the SFT model's own summary, kept only if faithful (GPU)
python scripts/prepare_dpo.py --data-dir /content/drive/MyDrive/Qwen_FineTuning/data \
    --chosen-from model --sft-model /path/to/sft_model
```

The full analysis (EDA, every decision and its evidence) is in `feature_data_preprocessing.ipynb`.

## Rules

1. Evaluate every system on `test_500` only.
2. Training: `SFTConfig(max_length=1280)`; inference: the `prompt` from `test_500_sft.jsonl` as it is, `max_new_tokens=128`.
3. All prompts are built with `src.data_prep.build_prompt` (training, evaluation and the API).
4. Keep the `id` column in every output file.
