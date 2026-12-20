# Arabic news summarization with Qwen2.5

[Presentation plan](#9-presentation-plan) · [Real examples](#10-examples-for-the-presentation) · [Extra results and Q&A](#11-additional-results-for-questions)

[Project home](../README.md) · [Notebook map](#notebook-map) · [Results](#5-final-evaluation) · [Reproduction](#7-reproduce-the-project) · [Discussion checklist](#8-discussion-checklist)

This project asks how well a decoder-only language model can condense an Arabic BBC news article while preserving the main event, names, quantities and relationships. We compare two model sizes, continue training on more data, and then test whether learning from preferred summaries helps.

**Main finding.** On 500 held-out articles, Full SFT 3B led all four systems on ROUGE and BERTScore F1. Its ROUGE-L rose from the base model’s 12.93 to 22.66 while average length fell from 41.93 to 17.90 words. Preference training produced five fewer summaries with unmatched numbers and 61 more with high word overlap. Neither check alone establishes factual accuracy.

## Notebook map

Follow **preprocessing → 02 → 03 → 04** to build the two final adapters. Run **06 → 07 → 08** to generate and compare predictions. Notebook 01 is the independent smaller-model experiment. For evaluation with the included files, start directly at 08.

| Notebook | Question and output |
| --- | --- |
| [Data preprocessing](../notebooks/feature_data_preprocessing.ipynb) | What is in XL-Sum Arabic? Explore lengths, duplicates and differences between articles and references. |
| [01 · 1.5B SFT](../notebooks/01_sft_1.5b_8k.ipynb) | How much does a smaller model improve after training on 8,000 examples? [Results](../output/01_sft_1.5b_8k/) |
| [02 · 3B SFT](../notebooks/02_sft_3b_8k.ipynb) | Repeat the same experiment with 3B. Save the adapter that 03 continues. [Results](../output/02_sft_3b_8k/) |
| [03 · Full SFT](../notebooks/03_sft_3b_full.ipynb) | Train the 3B adapter on the remaining 10,262 examples and compare all three runs. [Results](../output/03_sft_3b_full/) |
| [04 · DPO](../notebooks/04_dpo_1k.ipynb) | Train a second adapter from Full SFT using 1,000 preference pairs. [Paired validation](../output/04_dpo_1k/validation_predictions.csv) |
| [05 · Early inference](../notebooks/05_inference_sft_8k.ipynb) | Historical inference experiment with the 8K checkpoint. Optional for the final report. |
| [06 · Base and Full SFT](../notebooks/06_inference_sft_full.ipynb) | Generate [two prediction columns](../output/06_inference_sft_full/test_500_predictions.csv) on the fixed test set. |
| [07 · DPO inference](../notebooks/07_inference_dpo.ipynb) | Generate [DPO predictions](../output/07_inference_dpo/test_500_dpo_predictions.csv) and reuse the Base outputs from 06. |
| [08 · Final evaluation](../notebooks/08-final-evaluation.ipynb) | Recompute scores from text, add Lead-1, inspect errors and produce [seven CSVs](../output/08_final_evaluation/). |
| [Historical comparison](../notebooks/final_comparison.ipynb) | Visualize previous experiments from saved results. Use 08 for final test metrics. |

## 1. Data preparation

### Why filter the references?

[XL-Sum Arabic](https://huggingface.co/datasets/csebuetnlp/xlsum) pairs BBC articles with short reference summaries. The reference can contain details absent from the supplied article body. For example, a reference might give a precise amount while the body only describes the event. Training on such a pair can reward the model for introducing an unsupported number.

The [preprocessing code](../src/data_prep.py) applies the following steps in order.

1. Load the official splits. Clean URLs, boilerplate and whitespace in article and summary text.
2. In training, drop articles shorter than 50 words and summaries shorter than five words. Remove duplicate article text.
3. Remove training examples whose normalized article or summary exactly matches one in validation or test. This protects against exact overlap but cannot exclude paraphrases or prior exposure during pretraining.
4. Apply `is_faithful` to training and validation. Every numeric string in the summary must occur in the article, and at most half of the summary’s content words may be absent. A valid paraphrase can fail this rule. A factually wrong summary can also pass.
5. Sample 500 of the 4,689 test rows with seed 42, without the training filter. This keeps difficult test cases in the evaluation.

### Data inventory

Of 37,079 cleaned training rows, 18,262 passed the filter and 18,817 entered the candidate pool for preference pairs. The raw data and prepared JSONL files live outside Git. Each JSONL line is one record.

| File | Rows | How it is used |
| --- | ---: | --- |
| `train_sft.jsonl` | 18,262 | Supervised examples split across the two 3B stages |
| `validation_sft.jsonl` | 2,467 | Full loss evaluation, a fixed 100-row generation sample and DPO validation |
| `test_500.jsonl` | 500 | Article text and reference summaries |
| `test_500_sft.jsonl` | 500 | The same test sample in chat format |
| `dpo_pairs_lead.jsonl` | 5,000 | Preference examples available to 04, with 1,000 used |

An SFT record contains `id`, `prompt`, `completion` and `truncated`. The prompt contains the system message and the user’s article. The completion contains the assistant’s reference summary. A DPO record replaces the completion with two assistant responses, `chosen` and `rejected`.

### Three different token limits

| Limit | Applies to | Behavior |
| --- | --- | --- |
| 1,024 | Article preprocessing default | Shorten an overlong article at a word boundary and record truncation. |
| 2,304 | SFT sequence | Count the chat template, prompt, answer and end marker together. An overlong example raises an error. DPO also sets a maximum length of 2,304. |
| 128 | Generated continuation | Stop at the end token or the new-token cap. The prompt does not consume this allowance. |

These limits address different memory and generation constraints. The recorded runs establish that the settings worked for this experiment. No length sweep established an optimal value. See the [data guide](data.md) for the preparation scripts and file layout.

## 2. Supervised fine-tuning

### Model and objective

Qwen2.5-Instruct is a causal language model. The chat template places the instruction and article before the assistant answer. During training, each reference token is predicted from the prompt and the correct preceding tokens. During inference, the model continues from its own generated tokens.

The batch builder pads to the longest sequence in that batch. The attention mask makes padding invisible. Labels of `-100` exclude prompt and padding positions from the loss, while the summary and end-of-sequence token remain supervised. To predict the first answer token, the model needs the last prompt position. The code keeps logits starting one position before the earliest answer, saving memory. Notebook 03, cell 20, checks the labels against two independently encoded references.

### How the runs connect

- **01 and 02** independently shuffle the original rows with seed 42 and train on the same first 8,000. Their adapters belong to different base models.
- **03** loads the adapter from 02 in trainable mode. It reconstructs the split, checks zero overlap and 18,262 unique IDs across both groups, and trains on the remaining 10,262. This requires the original source order. It starts a new optimizer schedule.
- **Full SFT** means the 3B adapter has covered the full training dataset. The base model remains frozen.

### Training settings

| Setting | Value and purpose |
| --- | --- |
| Quantization | QLoRA with 4-bit NF4, double quantization and FP16 computation to reduce GPU memory |
| LoRA | Rank 16, alpha 32, dropout 0.05 on attention projections `q_proj`, `k_proj`, `v_proj` and `o_proj` |
| Trainable weights | 4,358,144 for 1.5B and 7,372,800 for 3B, each below 0.3% of the model |
| Hardware | Two T4 GPUs, one worker per GPU with synchronized gradients |
| Effective batch | 2 examples per GPU × 2 GPUs × 2 accumulation steps = 8 examples per full update |
| Optimizer | Paged 8-bit AdamW, learning rate `2e-5`, 3% warmup, cosine decay and one epoch per stage |
| Memory controls | Group similar lengths, use gradient checkpointing and disable the generation cache during training |
| Monitoring | Log every 10 steps, monitor 100 validation examples every 100 steps, then measure loss on all 2,467 |
| Saving | Explicit final adapter and training history. The runs use a fixed schedule without automatic checkpoint selection. |

### Validation results

| Model | Training coverage | ROUGE-1 | ROUGE-2 | ROUGE-L | Full validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5B | 8,000 | 24.97 | 9.85 | 21.02 | 1.4959 |
| 3B | 8,000 | 28.97 | 13.22 | 24.48 | 1.3258 |
| 3B | 18,262 | 28.38 | 12.70 | 24.51 | 1.3044 |

The [ROUGE averages](../output/08_final_evaluation/validation.csv) use the same 100 validation articles. With equal training data, moving to 3B improved ROUGE-L by 3.46 points. Additional training improved it by about 0.03 and slightly lowered ROUGE-1 and ROUGE-2. Lower loss means the model assigned more probability to the correct next tokens under reference context. Generated summaries can still differ from the reference.

The [training comparison](../output/03_sft_3b_full/exp3_3b_final_validation_metrics.csv) contains historical manual counts for the first two rows. Full SFT has no completed comparable human count. A blank field means unknown.

## 3. Direct preference optimization

The [pair builder](../scripts/prepare_dpo.py) uses articles from the training pool that failed the reference filter. For the recorded run, the first sentence is preferred and the original reference is rejected. This is an automatic preference rule. No human judged all 5,000 pairs.

Notebook 04 samples 1,000 pairs with seed 42. It loads the Full SFT adapter twice. One copy stays frozen as the reference and the other learns. For each prompt, DPO encourages the trainable model to favor the chosen response over the rejected one more strongly than the frozen reference does. The frozen copy lets us measure the change from the starting policy.

- **Settings** — one epoch, learning rate `5e-6`, beta `0.1`, 3% warmup, FP16, and an effective batch of 1 × 2 GPUs × 4 accumulation steps = 8 pairs.
- **Paired validation** — on [2,467 articles](../output/04_dpo_1k/validation_predictions.csv), unmatched-number flags fell from 78 to 46 while ROUGE-L moved from 23.51 to 22.79. This validation run used a different prompt and precision from the final test.
- **Trade-off** — a first sentence quotes the article but may miss the central event. Preferring it may encourage the model to reuse wording. A future experiment could compare this strategy with carefully reviewed abstractive preferences.

## 4. Inference

Notebook 06 loads the unadapted 3B model and then Full SFT. Notebook 07 loads the DPO adapter and reuses the saved Base predictions. Both use one T4, the same FP16 base checkpoint and the same fixed test articles.

The strict Arabic instruction asks for one concise sentence in formal Arabic, preserving names, numbers, dates, attribution, uncertainty and cause and effect. The model gets the article and instructions only. The reference is used for scoring. The quality check accepts one or two sentences, which is more permissive than the prompt.

Generation uses the Qwen chat template, greedy decoding (`do_sample=False`) and up to 128 new tokens. The code removes the input tokens, skips special tokens and trims whitespace. Predictions are stored against the article ID so evaluation can compare the same story across systems.

## 5. Final evaluation

### How the comparison works

[Notebook 08](../notebooks/08-final-evaluation.ipynb) checks 500 unique IDs, row order, article text, reference, truncation flags and Base outputs across the two prediction files. It adds **Lead-1**, which takes the first sentence without a model. **Base** is the zero-shot model. **Final SFT** in the CSVs is Full SFT 3B. **DPO** is the preference-trained 3B adapter.

ROUGE-1 measures single-word overlap, ROUGE-2 measures adjacent word pairs, and ROUGE-L measures ordered overlap through the longest common subsequence. The scorer normalizes Arabic letter variants, removes diacritics and elongation marks, and tokenizes the text. For each article, F1 balances precision and recall. The CSVs report mean ROUGE F1 × 100. Some notebook tables show raw F1, so 0.2266 and 22.66 describe the same rounded result.

BERTScore compares contextual token embeddings using `bert-base-multilingual-cased` with batch size 16. Precision measures how well generated tokens match the reference, while recall reverses the direction. BERTScore F1 remains unscaled. The inference notebooks normalize Arabic differently, so use the [final comparison](../output/08_final_evaluation/comparison.csv) for reported scores.

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | Mean words |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lead-1 | 15.53 | 4.06 | 12.20 | 0.7007 | 28.10 |
| Base 3B | 16.95 | 4.54 | 12.93 | 0.7058 | 41.93 |
| **Full SFT 3B** | **26.32** | **10.85** | **22.66** | **0.7517** | 17.90 |
| DPO 3B | 25.58 | 10.71 | 22.09 | 0.7482 | 18.51 |

**Model choice.** Full SFT is the strongest candidate for a demo based on these measured similarities, short outputs and low repetition. The small gap over DPO is descriptive. No significance test or completed human factuality comparison establishes a broader advantage.

### Output quality and robustness

Counts below use all 500 outputs per system. A single output can trigger several checks.

| Flag | Lead-1 | Base | Full SFT | DPO |
| --- | ---: | ---: | ---: | ---: |
| Empty | 0 | 0 | 0 | 0 |
| Fewer than half the letters are Arabic | 0 | 2 | 0 | 0 |
| Malformed | 0 | 0 | 0 | 0 |
| Repeated three-word phrase | 28 | 18 | 3 | 8 |
| Outside one or two sentences | 0 | 30 | 1 | 1 |
| Any of the five format failures above | 28 | 47 | 4 | 6 |
| Mixed Arabic and Han characters | 0 | 31 | 5 | 6 |
| Format failure or mixed Han characters | 28 | 71 | 9 | 15 |
| High word overlap with the article | 494 | 0 | 21 | 82 |
| Exact normalized article copy | 0 | 0 | 0 | 0 |
| Unmatched digit sequence | 0 | 20 | 29 | 24 |

The combined failure counts use a union, so each affected summary counts once. High overlap requires at least eight words and at least 90% of summary words matched against article word counts. An extractive baseline naturally scores high here. The number check normalizes digit forms but cannot determine which event or person a number belongs to. Sentence boundaries and repeated phrases can also produce false alarms.

[Truncation results](../output/08_final_evaluation/by_truncation.csv) show Full SFT ROUGE-L of **23.83** on 372 complete inputs and **19.25** on 128 truncated inputs. DPO scores were 23.52 and 17.97. The groups contain different stories. To isolate truncation, evaluate the same long articles with two input budgets.

### Error analysis for discussion

In sample 4 (`140404_india_rape_death_sentences`), the current ruling imposed a death sentence. A separate earlier case involved life sentences. Both adapters merged the two decisions and included Han characters in an Arabic summary.

1. Show the article, reference and both predictions in section 10 of notebook 08.
2. Point out that both punishments occur in the article. The error is assigning them to the same ruling.
3. Explain why the majority-language test can pass while the mixed-script check fires. Neither flag detects the mistaken relationship.
4. Propose checking each event, date and participant against the source, then reviewing a larger sample before claiming a factuality gain.

### Seven exported files

| File | Contents |
| --- | --- |
| [comparison.csv](../output/08_final_evaluation/comparison.csv) | Four systems and the headline similarity scores |
| [bertscore_results.csv](../output/08_final_evaluation/bertscore_results.csv) | Precision, recall and F1 for each system |
| [by_truncation.csv](../output/08_final_evaluation/by_truncation.csv) | Eight system and input-length groups |
| [quality_counts.csv](../output/08_final_evaluation/quality_counts.csv) | Flag counts for each system |
| [quality_percentages_and_words.csv](../output/08_final_evaluation/quality_percentages_and_words.csv) | Percentages and average summary lengths |
| [article_checks.csv](../output/08_final_evaluation/article_checks.csv) | 2,000 article and system combinations. Match IDs back to notebooks 06 and 07 for text. |
| [validation.csv](../output/08_final_evaluation/validation.csv) | Three SFT validation comparisons, separate from the held-out results |

## 6. Application and API

The [Express application](../src/app.js) exposes `GET /health`, `GET /docs`, `GET /openapi.json` and `POST /api/summarize`. The [route](../src/routes/summarize.js) validates the request. The [model client](../src/modelClient.js) forwards the article to `POST /summarize` on the configured service.

- Send a nonempty `text` string up to 20,000 characters. Optional integer fields `maxLength` and `minLength` are forwarded as `max_length` and `min_length`. Invalid text returns HTTP 400.
- A successful response includes `summary`, `source`, `inputChars` and `summaryChars`. The included [FastAPI mock](../mock-model-service/) extracts the first two sentences. Even this mock produces `source: "model"` when the upstream request succeeds.
- When the upstream is unavailable, the default fallback returns the original text with `source: "mock"`. Disable fallback to receive HTTP 502 instead.
- [Configuration](../src/config.js) defaults to `PORT=3000`, `MODEL_SERVICE_URL=http://127.0.0.1:8000`, `MODEL_TIMEOUT_MS=5000` and `USE_MOCK_FALLBACK=true`. Keep local settings in an untracked `.env`.

The repository provides a backend and integration mock. A live model demo still needs a compatible service that loads the chosen base model and adapter, applies the validated prompt, and returns generated text. Swagger UI can act as a client. A dedicated frontend is not included.

## 7. Reproduce the project

Run commands from the repository root. Choose the path that matches what you want to reproduce.

### A. Recompute results from the saved predictions

Use a fresh Python environment. A CPU is sufficient. The first BERTScore run needs access to the multilingual checkpoint unless it is already cached.

```bash
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install jupyter pandas matplotlib rouge-score==0.1.2 bert-score==0.3.13 transformers==4.57.3
jupyter notebook notebooks/08-final-evaluation.ipynb
```

Run all cells in order. The notebook searches for one copy of each input under the project’s `output/` directory, or under `/kaggle/input` on Kaggle.

- [01 validation](../output/01_sft_1.5b_8k/exp3_1p5b_validation_comparison.csv), [02 validation](../output/02_sft_3b_8k/exp3_3b_validation_comparison.csv) and [03 validation](../output/03_sft_3b_full/exp3_3b_final_validation_comparison.csv)
- [06 Base and SFT](../output/06_inference_sft_full/test_500_predictions.csv) and [07 DPO](../output/07_inference_dpo/test_500_dpo_predictions.csv)

The notebook recomputes test scores from generated text and aggregates validation scores from the three validation files. Its last section replaces the seven existing exports directly in `output/08_final_evaluation/`. On Kaggle the output root is `/kaggle/working/output/`. If a file lookup fails, check for missing or duplicate copies. If the consistency check fails, verify that both inference runs used the same ordered sample.

### B. Rebuild the data and train adapters

Use a separate environment for training. Replace the example data directory with the location where you want to store the datasets.

```bash
python -m pip install pandas transformers==4.56.2 huggingface-hub==0.35.3
python scripts/prepare_data.py --data-dir "/path/to/data"
python scripts/prepare_dpo.py --data-dir "/path/to/data" --chosen-from lead
```

1. Attach the training and validation JSONL files to Kaggle. Use two T4 GPUs for 01–04. Run 01 and 02 separately with `CONTINUE_TRAINING=False`. Script-writing cells create and append to Python files, so execute them in order.
2. Preserve `exp3_3b_adapter.zip` from 02. Supply its extracted folder to 03 along with the unchanged data files. Keep `exp3_3b_final_adapter.zip` for 04 and 06.
3. Supply the Full SFT adapter, preference pairs and validation set to 04. Preserve its DPO weights. Training output CSVs alone cannot regenerate predictions.
4. Use one T4 for inference. Run 06 on the fixed test sample, then give 07 the same sample, DPO adapter and Base CSV from 06. Put saved files in the corresponding [output folders](../output/) before running 08.

The [experiment guide](experiments.md#reproducing-the-recorded-runs) lists checkpoint revisions, package versions and runtimes. The recorded training stack uses Transformers 4.56.2, PEFT 0.17.1, bitsandbytes 0.48.2, Accelerate 1.10.1 and Datasets 4.1.1. DPO adds TRL 0.24.0. Recorded training durations were about 57, 96, 139 and 31 minutes for 01–04 respectively. These are observations from the original hardware. Peak GPU memory was not recorded.

### C. Test the application

Use Node.js 18 or newer and Python 3.10 or newer. In one terminal, start the mock.

```bash
python -m pip install fastapi uvicorn
python -m uvicorn app:app --app-dir mock-model-service --host 127.0.0.1 --port 8000
```

In a second terminal, start Express.

```bash
npm ci
npm start
```

Open [Swagger UI](http://127.0.0.1:3000/docs) and try the Arabic article in the [API guide](api.md). To run `npm test`, stop the mock and leave fallback enabled. The [test suite](../test/api.test.js) covers health, missing text and fallback behavior. It does not measure model quality.

## 8. Discussion checklist

| Question | Evidence to show |
| --- | --- |
| How did you protect the test set? | Exact-match leakage removal in the preprocessing code and the same 500 IDs in 06 and 07 |
| Why QLoRA? | Small trainable parameter counts in 01 and 02, plus the label-mask check in 03 |
| Did size or extra data help more? | Compare the two 8K validation runs first, then the 3B continuation |
| What did DPO learn? | Explain how pairs were constructed and show the number and overlap flags together |
| Why choose Full SFT? | It leads all four reference-similarity metrics. Show sample 4 to explain its limitations. |
| What is still missing? | Independent factuality review, uncertainty estimates, evaluation beyond BBC news and a deployed model service |

For the detailed coursework handoff, see the [submission checklist](evaluation.md#submission-checklist). Keep project findings separate from future experiments. The work documents one seeded set of runs and does not establish a universal model ranking.

## Data and model references

The project uses [XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum), [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) and [multilingual BERT](https://huggingface.co/bert-base-multilingual-cased). The repository records XL-Sum under CC BY-NC-SA 4.0 and different terms for the two Qwen checkpoints. See the [dataset notes](data.md) and [model table](experiments.md#reproducing-the-recorded-runs) for attribution and the checkpoint revisions used here.

## 9. Presentation plan

This outline fits a **10-minute university presentation**, including the cover. Each heading can serve as a slide title. Keep the exhibit on screen and use the quoted text as speaker notes. The figures come from the saved experiments. Sections 10 and 11 provide optional evidence for questions.

### Slide 1. Arabic news summarization with Qwen2.5

**Show** the project title and the question “Can a model shorten an Arabic news story without changing what happened?” Allow 20 seconds.

> A reader may only see the summary. If a model changes a number or merges two events, the reader can leave with the wrong story. We trained a model to write one concise sentence and then checked what it kept, what it missed and what it changed.

### Slide 2. What does a useful summary preserve?

**Show** the Bolivia aircraft example from [section 10](#10-examples-for-the-presentation). Underline the word “considering” in the English explanation. Allow 40 seconds.

> The source describes a possible purchase. Saying the purchase happened would change the story. Both trained models preserved the uncertainty and identified the buyer. They left out helicopters and the purpose of the purchase. This example shows why we need to judge both accuracy and coverage.

### Slide 3. Preparing XL-Sum Arabic

**Show** a split diagram. Start with 37,079 cleaned training pairs. Branch into 18,262 that passed the filter and 18,817 candidates for preference training. Place 2,467 validation examples and 500 test articles outside the training branches. Allow 55 seconds.

> Some reference summaries mention numbers that the supplied article never gives. We screened for this and for unusually low word overlap. We also removed exact matches between training and the held-out splits. The test sample kept difficult examples. The filter is an approximation because a good paraphrase may use very different words.

**Evidence** [Preprocessing rules](../src/data_prep.py) and [split inventory](data.md).

### Slide 4. How Qwen learns to summarize

**Show** a row of tokens with one color for the prompt and another for the summary. Label the prompt “context” and the summary plus end marker “training target.” Allow 55 seconds.

> The model reads the article before generating its answer. During training, we give it the correct preceding words and reward it for predicting the next summary token. We mask the prompt labels so it can read the article without spending training effort learning to reproduce the entire input. QLoRA lets us adapt a 3B model by updating about 7.37 million parameters.

**Evidence** [Notebook 03](../notebooks/03_sft_3b_full.ipynb), cells 18–20 and 36. The first inspected example has 1,060 masked prompt tokens and 61 supervised tokens. Both counts include the relevant formatting or end markers.

### Slide 5. Model size made the larger difference

**Show** the [three-run validation chart](../output/03_sft_3b_full/exp3_3b_final_comparison.png). Point to the ROUGE-L bars for the same 100 articles. Allow 55 seconds.

> We held the training examples fixed and changed the model size first. Moving from 1.5B to 3B took ROUGE-L from 21.02 to 24.48. We then continued the 3B adapter on 10,262 more examples. ROUGE-L reached 24.51, while the other two ROUGE scores fell slightly. The larger model produced the clearer gain in our runs.

**Keep in reserve** the [training curves](../output/03_sft_3b_full/exp3_3b_final_loss.png). The loss chart uses optimizer steps. The full validation loss in its title covers 2,467 examples.

### Slide 6. What did we ask DPO to prefer?

**Show** one article with two candidate responses. Label the article’s first sentence “chosen” and the reference that failed the filter “rejected.” Allow 50 seconds.

> We built 5,000 pairs and sampled 1,000 for training. A frozen copy of the SFT adapter gave us a reference point. The second copy learned to favor the chosen response more strongly. Our rule made the first sentence attractive because its words come directly from the article. But the first sentence may miss the most important event. We checked how that choice affected the outputs.

**Evidence** [Pair construction](../scripts/prepare_dpo.py) and [Notebook 04](../notebooks/04_dpo_1k.ipynb).

### Slide 7. Four systems summarized the same 500 articles

**Show** four rows for Lead-1, zero-shot Base, Full SFT and DPO. Label the two baselines and the two trained adapters. Allow 45 seconds.

> Lead-1 measures what we can achieve by copying the first sentence. The Base model measures what Qwen can do with instructions alone. For the three generative systems we kept the prompt and greedy decoding consistent. Notebook 08 checks that the article IDs, references and Base predictions match, then scores the outputs.

**Evidence** [Notebook 06](../notebooks/06_inference_sft_full.ipynb), [Notebook 07](../notebooks/07_inference_dpo.ipynb) and [Notebook 08](../notebooks/08-final-evaluation.ipynb).

### Slide 8. Full SFT led on all four similarity metrics

**Show** a horizontal bar chart of test ROUGE-L with a zero baseline. Add BERTScore F1 as a separate numeric column. Allow 60 seconds.

| System | ROUGE-L F1 × 100 | BERTScore F1 |
| --- | ---: | ---: |
| Lead-1 | 12.20 | 0.7007 |
| Base 3B | 12.93 | 0.7058 |
| Full SFT 3B | 22.66 | 0.7517 |
| DPO 3B | 22.09 | 0.7482 |

> ROUGE-L checks whether words occur in a similar order. BERTScore compares words in context. Both measures ranked Full SFT first. The gain over Base was large, while the gap between the adapters was smaller. In fact, DPO had higher ROUGE-L on 162 individual stories.

**Evidence** [Final comparison](../output/08_final_evaluation/comparison.csv) and [article-level analysis](#11-additional-results-for-questions). Use the table above for the final chart. The PNGs from 06 and 07 use different Arabic normalization.

### Slide 9. DPO reduced number flags but increased word overlap

**Show** two pairs of bars with counts per 500 articles. Allow 55 seconds.

| Check | Full SFT | DPO |
| --- | ---: | ---: |
| Number absent from the supplied article | 29 | 24 |
| High word overlap with the article | 21 | 82 |

> DPO produced five fewer number flags overall. At the same time, its summaries reused much more of the article’s wording. That pattern is consistent with our first-sentence preference rule. We would need another experiment with different preference pairs to establish the cause. An unmatched number is a reason to inspect the article, not a confirmed factual error.

**Evidence** [Quality counts](../output/08_final_evaluation/quality_counts.csv). The high-overlap rule requires at least eight words and a match for at least 90% of the summary words.

### Slide 10. Two separate court rulings became one

**Show** two lines for the source timeline and one line for the merged prediction. Allow 65 seconds.

> The article describes an earlier life sentence in one case and a later death sentence in another. Both adapters presented them as one ruling. The summaries also switched scripts inside an Arabic sentence. We could detect the script change automatically, but finding the event mix-up required reading the article. This is the error I would prioritize in a factuality review.

**Evidence** [Notebook 08, sections 10.2 and 10.4](../notebooks/08-final-evaluation.ipynb). Use the exact article ID and extracts in section 10 below.

### Slide 11. What can we demonstrate today?

**Show** the saved article and predictions in notebook 08. If demonstrating Swagger, label it “API integration test” and explain the mock first. Allow 50 seconds.

> We can reproduce the evaluation directly from the stored predictions. We also built an Express API that sends an article to a Python service. The included service returns the first two sentences. That lets us demonstrate the request and response path. Serving our selected adapter requires a model service that loads Qwen and the trained weights.

**Evidence** [API contract and example request](api.md). The saved prediction demo works without a live model endpoint.

### Slide 12. Which model would we use next?

**Show** Full SFT 3B as the proposed demo model. Place the next experiment beneath it. Allow 50 seconds.

> We would start with Full SFT 3B. It produced concise summaries and led the similarity measures on our sample. Our next experiment would compare first-sentence preferences with reviewed summaries that preserve the main event in different words. We would ask reviewers to check names, quantities and event relationships without knowing which system produced each answer.

Close by returning to the question on slide 1. The model can shorten the article. The court example shows why we still need to verify the facts.

## 10. Examples for the presentation

These examples use the saved test outputs. The English descriptions are paraphrases for discussion. The short Arabic excerpts reproduce the original model output, including any errors. They are useful when someone asks to see the actual task.

### Example A. Preserving uncertainty

**Article ID** `101031_bolivia_iran_planes_tc2`, the 14th data row in both prediction files.

**Source meaning.** Bolivia’s finance minister said the country was considering aircraft purchases from Iran. The article also mentioned helicopters.

**Reference**

> تقول بوليفيا انها تفكر في شراء طائرات ومروحيات ايرانية الصنع للتدريب والنقل.

**Full SFT and DPO produced the same sentence**

> قال وزير المالية البوليفي لويس ارس ان بلاده تفكر في شراء طائرات من ايران.

The output retains the possibility of a purchase and attributes it to the minister. Compared with the reference, it omits helicopters and the training and transport purposes. Ask whether a shorter summary still covers the main event. The Base prediction also mentions nuclear energy and banking, which distract from the reference’s focus.

### Example B. Combining separate events

**Article ID** `140404_india_rape_death_sentences`, the fourth data row.

| Evidence | What to highlight |
| --- | --- |
| Earlier ruling | The source connects life imprisonment to another case the previous month. |
| Current ruling | The reference describes death sentences for three defendants in the current case. |
| Phrase in both generated summaries | `بالسجن المؤبد و死刑` combines life imprisonment with the Chinese term for the death penalty. |
| Why an automatic check misses part of the issue | The article contains both punishments. A word match does not test which ruling belongs to which case. |

For both examples, open the [Base and SFT predictions](../output/06_inference_sft_full/test_500_predictions.csv) and [DPO predictions](../output/07_inference_dpo/test_500_dpo_predictions.csv). Search by ID if spreadsheet sorting changes the row order.

## 11. Additional results for questions

The following calculations use the existing 500 test predictions. They add comparisons by article to the aggregate tables in notebook 08. No retraining or new generation was involved.

### Did the highest-scoring model win on every article?

| Article-level ROUGE-L comparison | Full SFT higher | Same score | Other system higher |
| --- | ---: | ---: | ---: |
| Full SFT versus Base | 403 | 0 | 97 |
| Full SFT versus DPO | 178 | 160 | 162 |

Full SFT beat Base on **80.6%** of the articles. Against DPO, Full SFT led on 35.6%, tied on 32.0% and trailed on 32.4%. The two adapters produced exactly the same text on **126 of 500 articles**. Different wording can earn the same ROUGE-L, which explains why there are more score ties than identical predictions.

To reproduce the counts, run this optional snippet in a separate scratch cell after notebook 08 finishes. It uses the existing Arabic scorer and aligned prediction tables. It reads the in-memory data and prints results without changing any files.

```python
refs = sft_df["Reference"]

def article_rouge_l(predictions):
    return pd.Series([
        scorer.score(ref, pred)["rougeL"].fmeasure
        for ref, pred in zip(refs, predictions)
    ])

full = article_rouge_l(sft_df["Final SFT"])
for name, predictions in [("Base", sft_df["Base"]), ("DPO", dpo_df["DPO"])]:
    delta = full - article_rouge_l(predictions)
    print(name, (delta > 1e-12).sum(), (delta.abs() <= 1e-12).sum(), (delta < -1e-12).sum())

print("Identical predictions", (sft_df["Final SFT"] == dpo_df["DPO"]).sum())
```

### Which articles changed after DPO?

Match the rows of [article_checks.csv](../output/08_final_evaluation/article_checks.csv) by `id` and compare `Final SFT` with `DPO`. Each row of the table sums to 500.

| Flag | Both adapters | SFT only | DPO only | Neither |
| --- | ---: | ---: | ---: | ---: |
| Unmatched number | 19 | 10 | 5 | 466 |
| High overlap | 15 | 6 | 67 | 412 |
| Strict format or mixed-script failure | 6 | 3 | 9 | 482 |

The number flag disappeared on ten articles and appeared on five others. Saying “DPO fixed five hallucinations” would overstate the evidence. The data shows a net reduction of five automated flags.

### How concise were the summaries?

The supplied article inputs averaged 322.50 whitespace-separated words. The references averaged 23.63 words. Base averaged 41.93, Full SFT 17.90 and DPO 18.51. Full SFT produced a shorter answer than the reference on 377 articles. These input counts include shortened articles, so they describe the text available to the model. A shorter answer can omit useful details, as in example A.

### What if the professor asks for implementation details?

**Why choose this model family?** The instruction checkpoints accept chat messages and support the same causal generation setup at two sizes. That gives us a direct model-size comparison. The experiment does not establish that Qwen is the best Arabic model family.

**What does 8K mean here?** It means 8,000 examples. The training sequence cap is 2,304 tokens. We checked whether each complete sequence fit. We did not run a search for the ideal cap.

**Why two GPUs?** Each GPU holds a model replica. The workers process different examples and synchronize gradients. Two examples per GPU and two accumulation steps give eight examples per full SFT update. DPO uses one pair per GPU and four accumulation steps.

**Why use a seed?** Seed 42 lets us reconstruct the split and reuse the same validation sample when the source order stays fixed. Multiple independent seeds would help estimate variability.

**How can loss improve while ROUGE barely moves?** Loss measures the probability of the next correct token with a correct prefix. Greedy decoding uses the model’s preceding predictions. An improvement in probability does not always change the chosen word.

**Which comparisons are fair?** Compare 01 with 02 on the shared 100 validation articles for model size. Compare 02 with 03 for additional training. Compare the four systems in 08 on the 500 test articles. The 2,467-row comparison in 04 answers a separate validation question.

**How much did training cost?** The four recorded training stages took about 5 hours 24 minutes in total on two T4 GPUs, excluding setup and later inference. This is the sum of trainer runtimes. The project does not establish a monetary cost or peak GPU usage. [Timing evidence](experiments.md#reproducing-the-recorded-runs)

**How would you evaluate factuality next?** Randomize the order of system outputs and hide model labels. Ask two Arabic readers to independently mark unsupported claims, missing central facts and incorrect relationships. Record disagreements and resolve them against the source. This is proposed future work.

### A short demonstration and rehearsal plan

1. Open [notebook 03](../notebooks/03_sft_3b_full.ipynb) at cell 14 to show that the two training portions have zero overlapping IDs. Use cell 20 if someone asks about masking.
2. Open [notebook 08](../notebooks/08-final-evaluation.ipynb) at section 9.4 for the comparison and section 10.4 for the court example. Use section 11 to close.
3. Keep [comparison.csv](../output/08_final_evaluation/comparison.csv) and [quality_counts.csv](../output/08_final_evaluation/quality_counts.csv) available offline. If notebook rendering fails, these files contain the numbers for slides 8 and 9.
4. For a five-minute version, keep slides 1, 3, 5, 6, 8, 10 and 12. Explain the shared test set when you introduce slide 8. Reserve the API for questions.
