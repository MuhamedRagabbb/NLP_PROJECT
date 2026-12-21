# Arabic News Summarization with Qwen2.5

This project trains Qwen2.5-Instruct to summarize an Arabic news article in one or two sentences. We compare the original model, two trained adapters and a first-sentence baseline on the same held-out articles.

**Preprocessing → Supervised fine-tuning → Preference optimization → Inference → Evaluation → API integration**

## 1. Data preprocessing

We started with Arabic BBC articles and their reference summaries from [XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum). During [exploratory analysis](notebooks/feature_data_preprocessing.ipynb), we found that some reference summaries included numbers missing from the article. Training on those examples could encourage the model to add unsupported details.

We removed URLs, boilerplate and extra whitespace, then checked for duplicates and overlap between splits. For training and validation, we kept examples where every number in the summary appeared in the article and at least half of the summary’s content words came from the article.

The [data pipeline](docs/data.md) produced **18,262 training examples** and **2,467 validation examples**. We reserved **500 test articles** without applying the training filter. Every system used this same test sample.

## 2. Supervised fine-tuning (SFT)

We paired each article and instruction with its reference summary. Using 4-bit QLoRA, we trained small adapters while keeping the underlying model weights frozen. The training loss covered only the target summary.

First, we trained [Qwen2.5-1.5B](notebooks/01_sft_1.5b_8k.ipynb) and [Qwen2.5-3B](notebooks/02_sft_3b_8k.ipynb) on the same 8,000 examples to compare model sizes. We then [continued training the 3B adapter](notebooks/03_sft_3b_full.ipynb) on the remaining 10,262 examples to produce **Full SFT 3B**.

On the [same 100 validation articles](output/08_final_evaluation/validation.csv), ROUGE-L rose from **21.02 to 24.48** when we moved from 1.5B to 3B. Training on the remaining examples brought it to **24.51**. In this experiment, increasing model size made the larger difference.

## 3. Direct preference optimization (DPO)

Next, we tested whether the model could learn to favor summaries grounded in the article. We built 5,000 pairs from training examples that failed the preprocessing filter. Each pair used the article’s first sentence as the preferred response and the original reference summary as the rejected response.

[Notebook 04](notebooks/04_dpo_1k.ipynb) trained on **1,000 of those pairs**, starting from Full SFT 3B and keeping a frozen copy as the reference model. This gave us two adapters to compare on the same articles.

## 4. Inference

We generated summaries for the 500 held-out articles and saved them alongside the article IDs and reference summaries.

| Notebook | What it produced |
| --- | --- |
| [05 · Early SFT](notebooks/05_inference_sft_8k.ipynb) | Predictions from the 8,000-example checkpoint for an earlier experiment |
| [06 · Base and Full SFT](notebooks/06_inference_sft_full.ipynb) | [Predictions](output/06_inference_sft_full/test_500_predictions.csv) from the original 3B model prompted without examples and the fully fine-tuned adapter |
| [07 · DPO](notebooks/07_inference_dpo.ipynb) | [Predictions](output/07_inference_dpo/test_500_dpo_predictions.csv) from the preference-trained adapter |

The final comparison uses notebooks 06 and 07. Notebook 05 is optional when reproducing the results.

<a id="final-evaluation"></a>

## 5. Final evaluation

[Notebook 08](notebooks/08-final-evaluation.ipynb) checks that the prediction files contain the same articles and references. It also creates **Lead-1**, a simple baseline that takes the first sentence of each article.

We measured word sequence overlap with ROUGE-L and similarity in context with multilingual BERTScore. Both columns show mean F1 across the test set. Higher scores indicate closer agreement with the reference summaries.

| System | ROUGE-L × 100 | BERTScore F1 |
| --- | ---: | ---: |
| Lead-1 | 12.20 | 0.7007 |
| Base 3B | 12.93 | 0.7058 |
| **Full SFT 3B** | **22.66** | **0.7517** |
| DPO 3B | 22.09 | 0.7482 |

**Full SFT 3B led on both metrics.** DPO scored slightly lower and produced more summaries with high word overlap with the article (82 versus 21). The preference for first sentences during DPO may help explain that difference.

We also checked length, repetition, mixed scripts and numbers. In sample 4, both adapters combined two court rulings from separate cases. This illustrates why checking the source article matters even when a summary scores well.

[Full results](output/08_final_evaluation/comparison.csv) · [Quality checks](output/08_final_evaluation/quality_counts.csv) · [Evaluation guide](docs/evaluation.md) · [Historical comparisons](notebooks/final_comparison.ipynb)

### Additional evaluation

[Notebook 09](notebooks/09_baselines_comparison.ipynb) extends the comparison with a [review of 50 held-out articles](output/09_baselines_comparison/B1_HUMAN_EVALUATION_REPORT.md) and a [copy-adjusted analysis](output/09_baselines_comparison/B2_SFT_DPO_INTERPRETATION.md). The review covers factual errors, main-event coverage and readability. Its sample is smaller than the 500 articles used for the automatic metrics above.

## 6. Dashboard and API integration

The [Gradio dashboard and model service](ui_dashboard/README.md) let you explore saved predictions, results and data without a GPU. For live inference, configure the base model and adapters as described in the dashboard guide. After installing the dashboard dependencies, run `python -m ui_dashboard.service` and open [the dashboard](http://127.0.0.1:8000/ui).

The Express backend accepts an article at `POST /api/summarize` and forwards it to a Python service. The included [FastAPI mock](mock-model-service/) returns the first two sentences for integration tests. For live summaries, point `MODEL_SERVICE_URL` to the configured dashboard service. Both services default to port 8000, so run only one at a time on that port.

## Getting started

To reproduce the evaluation, use the prediction and validation files included in this repository. Training data and model adapters are stored separately. The [experiment guide](docs/experiments.md) covers data preparation, training settings and saved artifacts.

### Requirements

| Task | Requirements |
| --- | --- |
| Reproduce results | Python 3.12 recommended, Jupyter and the packages below. CPU is sufficient. |
| Train models or generate predictions | A compatible GPU, the prepared data and the dependencies listed in each notebook |
| Test the API | Node.js 18+ and npm. The optional mock service requires Python 3.10+. |

### Installation

From the repository root, create a virtual environment.

```bash
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Then install the evaluation dependencies.

```bash
python -m pip install jupyter pandas matplotlib rouge-score bert-score "transformers<5"
```

## Run the evaluation

```bash
jupyter notebook notebooks/08-final-evaluation.ipynb
```

Select **Run All** in [Notebook 08](notebooks/08-final-evaluation.ipynb). The first run downloads multilingual BERT. The notebook reads the predictions from 06 and 07, calculates scores from the summary text and compares the validation runs from 01–03.

The last section writes seven CSV files to [output/08_final_evaluation/](output/08_final_evaluation/). Rerunning it replaces those files. Open [comparison.csv](output/08_final_evaluation/comparison.csv) for the four-system comparison or [article_checks.csv](output/08_final_evaluation/article_checks.csv) for individual quality flags.

## API usage

Start the mock in one terminal from the project root.

```bash
python -m pip install fastapi uvicorn
python -m uvicorn app:app --app-dir mock-model-service --host 127.0.0.1 --port 8000
```

Start the backend in a second terminal from the project root.

```bash
npm ci
npm start
```

Open [Swagger UI](http://127.0.0.1:3000/docs) and submit an Arabic article in the `text` field of `POST /api/summarize`. See the [API guide](docs/api.md) for request examples, environment variables and fallback behavior.

### Tests

Stop the mock service and leave `USE_MOCK_FALLBACK=true` so the fallback test can simulate an unavailable upstream service.

```bash
npm test
```

## Repository map

| Path | Contents |
| --- | --- |
| [notebooks/](notebooks/) | [All 11 notebooks](docs/experiments.md) covering preprocessing, training, inference and evaluation |
| [output/](output/) | Predictions, metrics and plots grouped by experiment |
| [scripts/](scripts/) | Commands to rebuild supervised and preference datasets |
| [src/](src/) | Python preprocessing helpers and Express API |
| [ui_dashboard/](ui_dashboard/) | Gradio interface and Python model service |
| [mock-model-service/](mock-model-service/) | FastAPI test service that returns the first two sentences |
| [test/](test/) | API tests |
| [docs/](docs/) | Data, experiment, evaluation and API guides |

## Limitations

The test results describe one fixed sample of Arabic BBC news. Performance on other publishers, dialects and writing styles remains unmeasured. ROUGE and BERTScore reward similarity to a reference and cannot verify facts. Use the [article-level flags](output/08_final_evaluation/article_checks.csv) and [evaluation guide](docs/evaluation.md) to check names, numbers and events against the source.

## Dataset license

[XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum) is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Follow its attribution, noncommercial and share-alike terms when reusing the data.
