# Arabic Article Summarization

This project fine-tunes Qwen2.5 Instruct to generate short Arabic news summaries from BBC articles in [XL-Sum Arabic](https://huggingface.co/datasets/csebuetnlp/xlsum). It compares model size, training set size and direct preference optimization (DPO).

| Start here | What you can do |
| --- | --- |
| [Experiment guide](docs/experiments.md) | Find all 11 notebooks, their inputs, training settings and saved results |
| [Data pipeline](docs/data.md) | Inspect split sizes, cleaning and leakage checks |
| [08 · Final evaluation](notebooks/08-final-evaluation.ipynb) | Recompute ROUGE and BERTScore, inspect errors and compare training runs |
| [Coursework checklist](docs/evaluation.md#submission-checklist) | Check the remaining work against Project 1 |
| [API guide](docs/api.md) | Start Express, configure the FastAPI mock and run tests |

## Final evaluation

Full SFT 3B scored highest on all four metrics on the same 500 held-out articles. ROUGE values are mean F1 × 100. BERTScore F1 uses multilingual BERT on a 0–1 scale.

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 |
| --- | ---: | ---: | ---: | ---: |
| Lead-1 | 15.53 | 4.06 | 12.20 | 0.7007 |
| Base 3B | 16.95 | 4.54 | 12.93 | 0.7058 |
| **Full SFT 3B** | **26.32** | **10.85** | **22.66** | **0.7517** |
| DPO 3B | 25.58 | 10.71 | 22.09 | 0.7482 |

[Notebook 08](notebooks/08-final-evaluation.ipynb) calculates the table from the prediction text and checks output quality. The [inference notebooks](docs/experiments.md#inference-notebook-scores-500-articles) used different Arabic normalization, so their ROUGE values differ slightly.

Full SFT and DPO each generated one or two sentences on 499 of 500 articles under the punctuation check. DPO produced fewer summaries with unmatched numbers (24 versus 29) and more with high word overlap (82 versus 21). These checks alone cannot establish which model is more factually accurate.

## Run the evaluation

From the project root, use a fresh Python environment and run the following commands.

```bash
python -m pip install jupyter pandas matplotlib rouge-score bert-score "transformers<5"
jupyter notebook notebooks/08-final-evaluation.ipynb
```

Run **08** from top to bottom. Sections 1–4 use predictions from 06 and 07. Section 5 compares the validation outputs from 01–03. Section 6 writes seven CSVs directly to [output/08_final_evaluation/](output/08_final_evaluation/). Rerunning it replaces those seven files. No adapter or retraining is needed. The first BERTScore run downloads multilingual BERT and can run on CPU.

See the [evaluation walkthrough](docs/evaluation.md) for the input files, scoring rules and review procedure. The [historical comparison](notebooks/final_comparison.ipynb) plots earlier experiments from saved metrics.

## Repository map

| Path | Contents |
| --- | --- |
| [notebooks/](notebooks/) | Original preprocessing, training, inference and evaluation experiments |
| [output/](output/) | Predictions, metrics and plots grouped by experiment |
| [scripts/](scripts/) | Commands to rebuild supervised and preference datasets |
| [src/](src/) | Python preprocessing helpers and Express API |
| [mock-model-service/](mock-model-service/) | FastAPI test service that returns the first two sentences |
| [test/](test/) | API tests |
| [docs/](docs/) | Data, experiment, evaluation and API guides |

The raw datasets and trained adapters live outside Git. The API needs a separate trained-model service for real inference. This repository includes a mock for integration tests and has no frontend.

## Project contributions

- Data engineering and preprocessing: Mohamed Ali
- Model training, experiment evaluation and comparison: Mohamed Ragab
- Model service and inference integration: Mohamed Zaki
- Backend API: Youssef
- Frontend: Walid
- Evaluation baselines and error analysis: Ahmed Tarek
