[Project home](../README.md)

# Experiment guide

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

The dataset files are kept outside Git. See [Data pipeline](data.md) for detailed data preparation and [Data preprocessing notebook](../notebooks/feature_data_preprocessing.ipynb) for the original analysis. The actual training and evaluation settings are recorded in the experiment notebooks below.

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

The preparation script defaults to a 1,024-token article budget. The SFT notebooks enforce a separate 2,304-token limit for the full sequence, including the prompt and target.

### Notebook and artifact index

Run 01 is a separate small-model comparison. For the 3B model, follow 02 → 03 → 04. Use 06 and 07 to generate predictions. Run [08](evaluation.md) using those predictions and the three saved validation files from 01–03. Run 05 documents an earlier checkpoint and is optional for the final comparison. Run [09](../notebooks/09_baselines_comparison.ipynb) adds the baselines and the SFT/DPO comparison on the saved predictions. Its 50-example review sheet is committed in [output/09_baselines_comparison/](../output/09_baselines_comparison/), so upload it from there into the notebook input folder.


| Notebook | Purpose | Saved artifacts |
| --- | --- | --- |
| [Preprocessing](../notebooks/feature_data_preprocessing.ipynb) | Explore and prepare XL-Sum | Local data files |
| [01 - SFT 1.5B](../notebooks/01_sft_1.5b_8k.ipynb) | Establish a smaller-model baseline | [Results](../output/01_sft_1.5b_8k/) |
| [02 - SFT 3B](../notebooks/02_sft_3b_8k.ipynb) | Compare model capacity on the same subset | [Results](../output/02_sft_3b_8k/) |
| [03 - Full SFT 3B](../notebooks/03_sft_3b_full.ipynb) | Continue training on the remaining rows | [Results](../output/03_sft_3b_full/) |
| [04 - DPO](../notebooks/04_dpo_1k.ipynb) | Optimize preferred summaries and compare against Full SFT | [Results](../output/04_dpo_1k/) |
| [05 - SFT 8K inference](../notebooks/05_inference_sft_8k.ipynb) | Historical 8K adapter test | No committed output folder |
| [06 - Full SFT inference](../notebooks/06_inference_sft_full.ipynb) | Evaluate Base and Full SFT on 500 test articles | [Results](../output/06_inference_sft_full/) |
| [07 - DPO inference](../notebooks/07_inference_dpo.ipynb) | Evaluate DPO on the same test set and reuse saved Base predictions | [Results](../output/07_inference_dpo/) |
| [08 - Final evaluation](../notebooks/08-final-evaluation.ipynb) | Score all four systems, inspect output quality and compare validation runs | [Exports](../output/08_final_evaluation/) |
| [09 - Baselines and comparison](../notebooks/09_baselines_comparison.ipynb) | Add the Lead-1 and zero-shot baselines, the 50-example review and the SFT/DPO comparison on the same 500 articles | [Results](../output/09_baselines_comparison/) |
| [Final comparison](../notebooks/final_comparison.ipynb) | Consolidated training and evaluation results with visualizations | Reads [saved outputs](../output/) |

For training, use Kaggle with internet access and two T4 GPUs. Attach the required JSONL files and, for continued training or DPO, the corresponding SFT adapter. Each notebook includes installation commands, input requirements and output instructions. The inference notebooks use one T4 GPU.

## Reproducing the recorded runs

Qwen2.5 Instruct supplies causal text generation at two sizes. Using the same 8,000 training examples in 01 and 02 makes model size easier to compare. QLoRA reduces the amount of GPU memory needed to adapt the models.

| Model card | Checkpoint revision | Listed license |
| --- | --- | --- |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | `775b11afaf83e0dc75bd5abaf90133e47b3ec082` | Apache 2.0 |
| [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | Qwen Research License |

The training stages start from the named instruction checkpoints or their project adapters. The source notebooks specify Transformers 4.56.2, PEFT 0.17.1, Accelerate 1.10.1, huggingface-hub 0.35.3 and rouge-score 0.1.2. Training also specifies bitsandbytes 0.48.2 and datasets 4.1.1. DPO adds TRL 0.24.0.

| Stage | Kaggle hardware | Elapsed time |
| --- | --- | ---: |
| 01 · SFT 1.5B, 8K | 2 × T4 | 57 min 03 s |
| 02 · SFT 3B, 8K | 2 × T4 | 96 min 11 s |
| 03 · Additional 10,262 examples | 2 × T4 | 138 min 59 s |
| 04 · DPO, 1K | 2 × T4 | 31 min 16 s |
| 06 · Base, 500 articles | 1 × T4 | 40 min 25 s |
| 06 · Full SFT, 500 articles | 1 × T4 | 27 min 09 s |
| 07 · DPO, 500 articles | 1 × T4 | 27 min 03 s |

Training times use the saved trainer `train_runtime` values. Inference times use the busy-to-idle timestamps of the generation cells, including CSV writes and excluding model loading. Each [NVIDIA T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) has 16 GB of physical GPU memory. Peak usage was not established from these records.

The separate local CPU evaluation used Python 3.13.2, pandas 3.1.1, PyTorch 2.15.0, rouge-score 0.1.2 and bert-score 0.3.13. Notebook 08 uses matplotlib for charts. The merged notebook was checked with Transformers 4.57.3 and bert-score 0.3.13. Notebook 09 ran in Colab with bert-score 0.3.13, Transformers 5.24.1 and torch 2.14.1; its tables were reproduced locally with rouge-score 0.1.2, pandas 2.3.3, numpy 2.2.6, matplotlib 3.10.9 and scipy 1.15.3.

## Evaluation and results

The final inference comparison uses the same 500 test articles, IDs, references, strict Arabic prompt and greedy decoding (`max_new_tokens=128`). Full SFT and DPO use the same FP16 base checkpoint for this test. The 100-article SFT validation sample and 2,467-article DPO validation run are reported separately from the test set.

Notebooks 06 and 07 use the same strict instruction and the article without the reference. Generation stops at the configured end-of-sequence token or the 128-token cap. No extra stop string is set. The parser removes prompt tokens, decodes only the continuation, skips special tokens and strips surrounding whitespace. Notebook 08 keeps failed outputs in the denominator.

### SFT validation

The training notebooks use a fixed one-epoch schedule with automatic checkpoint saving disabled. They evaluate the adapters and preserve the final run outputs. The 3B model had higher validation ROUGE-L than 1.5B on the same 8K training budget (24.48 versus 21.02). Continuing 3B reduced validation loss from 1.3258 to 1.3044, while validation ROUGE-L changed only slightly. These results describe the observed runs. They do not document a search for the best checkpoint.

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Full validation loss |
| --- | ---: | ---: | ---: | ---: |
| 1.5B SFT (8K) | 24.97 | 9.85 | 21.02 | 1.4959 |
| 3B SFT (8K) | 28.97 | 13.22 | 24.48 | 1.3258 |
| 3B Full SFT | 28.38 | 12.70 | 24.51 | 1.3044 |

ROUGE is mean F1 multiplied by 100 on the shared 100 validation articles; loss is measured on the full validation set.

### Inference notebook scores (500 articles)

These scores come from [06](../output/06_inference_sft_full/test_500_metrics.csv) and [07](../output/07_inference_dpo/test_500_dpo_metrics.csv). Notebook 08 additionally normalizes Alef variants and Alef Maqsura before computing ROUGE. Use the [README table](../README.md#final-evaluation) for the normalized results. Keep each comparison within one scoring method.

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Mean words | Number flags | Flagged summaries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base 3B | 16.47 | 4.34 | 12.64 | 41.93 | 20 | 4.0% |
| Full SFT 3B | **25.74** | **10.37** | **22.18** | 17.90 | 29 | 5.8% |
| DPO 3B | 25.04 | 10.20 | 21.65 | 18.51 | 24 | 4.8% |

Full SFT achieves the highest test ROUGE. DPO retains most of that overlap while reducing summaries containing unsupported number tokens from 29 to 24 (17.2% relative to Full SFT). The paired DPO validation run also reduces the number-flag rate from 3.16% to 1.86% (78 to 46 out of 2,467). The DPO validation and final test use different prompts and precision, so their raw scores should not be ranked against each other.

An unsupported-number flag is a limited factuality proxy, not an overall hallucination rate. The test reduction is not conclusive at the 95% confidence level, and the automated checks cannot establish overall factual accuracy. The experiments show a trade-off rather than establishing a definitive checkpoint for deployment.

### View or rerun the comparison

The [final comparison notebook](../notebooks/final_comparison.ipynb) contains charts for loss, ROUGE, numerical flags, summary length, complete vs truncated articles, paired changes and confidence intervals. It reads saved result CSVs and requires no model downloads or GPU.

```bash
python -m pip install jupyter pandas numpy matplotlib
jupyter notebook notebooks/final_comparison.ipynb
```

Open the notebook and run all cells. The core comparison works with the saved results; the optional DPO training log can be added later. The historical 8K inference run is not required by the final detailed test comparison.

## Adding a run

Use a new notebook name and a matching folder under `output/`. Record the parent checkpoint, data split, seed, prompt, token limits, decoding settings and scorer version. Keep earlier notebooks and their saved outputs in place. Save adapters locally under `output/adapters/` and commit the metrics and figures needed to compare runs.
