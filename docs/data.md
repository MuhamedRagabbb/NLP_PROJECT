# Data pipeline: XL-Sum Arabic

Owner: **Mohamed Ali** (dataset engineering & preprocessing). Any change to the data goes through the data owner and this repository. Nobody edits data files locally.

## Files (Google Drive: `Qwen_FineTuning/data/`)

The prepared JSONL splits live in the shared Drive folder. The [evaluation notebooks](evaluation.md) read the saved prediction CSVs, which include article text and references. [XL-Sum Arabic](https://huggingface.co/datasets/csebuetnlp/xlsum) contains BBC articles and lists CC BY-NC-SA 4.0. Credit the source and observe the noncommercial and share-alike terms when sharing data.

Training overlap checks cannot rule out prior exposure to public BBC stories during Qwen pretraining. Treat the results as performance on the held-out sample.

| File | Rows | Used for |
|---|---:|---|
| `train_sft.jsonl` | 18,262 | SFT training (`prompt` / `completion`) |
| `validation_sft.jsonl` | 2,467 | Monitor validation performance during training |
| `test_500_sft.jsonl` | 500 | Inference and evaluation of **every** system |
| `test_500.jsonl` | 500 | Baselines (Lead-1), references, error analysis |
| `train_clean.jsonl`, `validation_clean.jsonl` | 18,262 / 2,467 | Cleaned raw columns |
| `dpo_pairs_lead.jsonl` | 5,000 | DPO bonus (`prompt` / `chosen` / `rejected`) |

## How the training data is split

```
37,079  train rows after cleaning
 ├── 18,262  passed the faithfulness filter   -> SFT
 └── 18,817  failed the faithfulness filter
      ├──  5,000  -> DPO pairs (original summary = rejected)
      └── 13,817  unused (more DPO pairs if needed: --n-pairs)
test: 4,689 rows, never filtered; everyone evaluates on the fixed test_500 sample.
```

## Main data finding

In XL-Sum the summary is the BBC lead sentence, which was removed from the article. About **48% of summary words** and **70% of the numbers in summaries** are not in the article (notebook, EDA Q10). Missing words may reflect paraphrasing. A failed filter is a warning, not proof of an invented fact. `is_faithful` keeps a row only if every number in the summary is in the article and at most 50% of its content words are new.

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

See the [preprocessing notebook](../notebooks/feature_data_preprocessing.ipynb) for the exploratory analysis.

## How the experiments use these files

1. Use training data for adaptation and preference pairs, validation for model decisions and the fixed 500 test articles for reporting. The sampling script defaults to seed 42.
2. The preparation script defaults to 1,024 article tokens. For longer articles it retains the beginning and cuts back to a word boundary. The SFT notebooks allow 2,304 tokens for the entire training sequence.
3. Notebooks 06 and 07 format the article with their own strict prompt and generate up to 128 new tokens. The API mock does not run Qwen.
4. Preserve article IDs in prediction files.
