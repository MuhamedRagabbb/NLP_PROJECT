# Ahmed — Baselines & Experimental Comparison

Arabic News Summarization with Decoder-Only Transformers (Qwen2.5-3B-Instruct).

This folder is Ahmed's part of the team project: the baselines and the experimental comparison of four summarisation systems on the team's fixed held-out test set of 500 Arabic news articles.

---

## 1. Role and contribution

The team split the project by role. Ahmed's role is **Baselines & Experimental Comparison**:

- build the extractive Lead-1 baseline,
- define the Zero-shot (Base) baseline from the team's existing inference output,
- evaluate all four systems with one consistent methodology,
- verify that the numbers are computed from the team's real prediction files and not copied from an earlier draft,
- report what the comparison does and does not support.

This contribution does **not** retrain the model, re-run SFT or DPO, or re-run inference. It does not replace any teammate's prediction files, and it does not modify any file outside `notebooks/09_ahmed_baselines_and_comparison.ipynb`, `output/09_ahmed_baselines_comparison/` and this README.

## 2. Experimental objective

Does fine-tuning Qwen2.5-3B-Instruct on Arabic news summaries — and then preference optimisation on top of it — actually improve summarisation compared with a trivial extractive baseline and with the untuned model?

## 3. The four systems

| System | What it is | Source of the summaries |
|---|---|---|
| **Lead-1** | Extractive baseline: the first sentence of the article | Generated in the notebook |
| **Zero-shot (Base)** | Qwen2.5-3B-Instruct with the LoRA adapter disabled | `Base` column, `output/06_inference_sft_full/test_500_predictions.csv` |
| **Final SFT** | The fine-tuned 3B model after supervised fine-tuning | `Final SFT` column, same file |
| **DPO** | The SFT model after Direct Preference Optimisation | `DPO` column, `output/07_inference_dpo/test_500_dpo_predictions.csv` |

Lead-1 sentence extraction splits after `.`, `!`, `?`, `؟` and `۔`, skips closing quotes and brackets, and also splits on line breaks (many articles put the headline on its own line). If an article has no sentence boundary the whole article is kept, so the baseline never returns an empty summary.

## 4. Dataset and evaluation setup

- **Test set:** 500 held-out Arabic news articles with one human reference summary each, in the team's prediction files above.
- **Truncation:** 128 of the 500 articles are truncated (`Truncated = True`); 372 are complete. The comparison is reported for all 500 and split by group, because truncation lowers every system's scores.
- **Identical inputs:** every system is scored on the same article ids, in the same order, against the same references. The validation section of the notebook enforces this and stops if anything differs.
- **No re-inference:** the predictions are read from the team's committed files, downloaded at run time from the `Dev` branch.

## 5. Metrics

**ROUGE-1 / ROUGE-2 / ROUGE-L** — F-measure, using the same Arabic tokenizer as `notebooks/08-final-evaluation.ipynb`: lowercase, `إ أ آ → ا`, `ى → ي`, tatweel and diacritics removed, punctuation stripped, whitespace tokenisation, no stemming. Scores are on a 0–1 scale.

**BERTScore precision / recall / F1** — `bert-base-multilingual-cased`, `rescale_with_baseline=False`, batch size 16. Raw cosine similarities, not rescaled.

**Output-quality diagnostics** — empty outputs, non-Arabic outputs, numbers in the summary that do not appear in the article, repeated trigrams, and average summary length. These are signals, not a factuality verdict.

**Human evaluation** — a 50-example review sheet with factual errors, main-event coverage and a 1–5 readability rating. See section 7: the sheet is prepared but **not rated**, so no human numbers are reported.

## 6. Verified results

All numbers below were recomputed from the team's prediction files. They reproduce the team's own committed evaluation in `output/08_final_evaluation/` exactly for Base, Final SFT and DPO (ROUGE to 1e-16, BERTScore to 1e-7), and the per-article values match row by row.

### ROUGE (mean over the 500 test articles)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|
| Lead-1 | 0.1558 | 0.0407 | 0.1228 |
| Zero-shot (Base) | 0.1695 | 0.0454 | 0.1293 |
| **Final SFT** | **0.2632** | **0.1085** | **0.2266** |
| DPO | 0.2558 | 0.1071 | 0.2209 |

### BERTScore (mean over the 500 test articles)

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| Lead-1 | 0.7005 | 0.7023 | 0.7009 |
| Zero-shot (Base) | 0.6911 | **0.7218** | 0.7058 |
| **Final SFT** | **0.7672** | 0.7377 | **0.7517** |
| DPO | 0.7622 | 0.7357 | 0.7482 |

### Change against Zero-shot (Base), in score points

| Model | ROUGE-1 Δ | ROUGE-2 Δ | ROUGE-L Δ | BERTScore-F1 Δ |
|---|---:|---:|---:|---:|
| Lead-1 | −1.37 | −0.46 | −0.65 | −0.50 |
| Zero-shot (Base) | 0.00 | 0.00 | 0.00 | 0.00 |
| **Final SFT** | **+9.37** | **+6.32** | **+9.73** | **+4.58** |
| DPO | +8.63 | +6.17 | +9.16 | +4.23 |

### Output quality and length

| Model | Empty | Non-Arabic | Number flags | Repeated trigram | Average words |
|---|---:|---:|---:|---:|---:|
| Lead-1 | 0 | 0 | 0 | 26 | 27.34 |
| Zero-shot (Base) | 0 | 1 | 20 | 18 | 42.10 |
| Final SFT | 0 | 0 | 29 | 3 | 17.94 |
| DPO | 0 | 0 | 24 | 8 | 18.56 |

### Complete (372) versus truncated (128) articles

| Group | Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---:|---:|---:|
| Complete | Lead-1 | 0.1606 | 0.0436 | 0.1262 |
| Complete | Zero-shot (Base) | 0.1762 | 0.0478 | 0.1318 |
| Complete | Final SFT | 0.2772 | 0.1163 | 0.2383 |
| Complete | DPO | 0.2717 | 0.1154 | 0.2352 |
| Truncated | Lead-1 | 0.1420 | 0.0323 | 0.1130 |
| Truncated | Zero-shot (Base) | 0.1501 | 0.0384 | 0.1220 |
| Truncated | Final SFT | 0.2228 | 0.0860 | 0.1925 |
| Truncated | DPO | 0.2097 | 0.0829 | 0.1797 |

## 7. Human evaluation

ROUGE and BERTScore cannot tell whether a summary is factually right, so a 50-example human review was added: factual errors per system, whether the main event of the article is covered, and readability on a 1–5 scale.

**How these ratings were produced — read this before quoting them.** The 50 summaries per system were scored with **AI assistance**, and the resulting scores were **reviewed and approved by Ahmed Tarek** as a correct reading of the 50 examples. They are not blind, independent, multi-annotator human ratings and are not presented as such. The per-example ratings are committed in `human_evaluation_50.csv` (50 examples, four systems, twelve rating columns filled), and `human_evaluation_summary.csv` is computed from them.

| Model | Factual errors (of 50) | Main event covered | Readability (1–5) |
|---|---:|---:|---:|
| Lead-1 | 0 | 54% | 4.42 |
| Zero-shot (Base) | 19 | 88% | 3.74 |
| Final SFT | 24 | 76% | 4.66 |
| DPO | 20 | 90% | 4.62 |

The pattern matches what the automatic metrics cannot say. The extractive baseline is the most faithful (it copies the article, so it cannot invent facts) but covers the main event least often and reads worst. The fine-tuned models are far more readable and cover the main event much more often, at the cost of factual errors. DPO covers the main event most often, SFT reads best.

## 8. Main findings

1. **Fine-tuning is the step that matters.** Final SFT beats the zero-shot base by about 9.4 ROUGE-1 points and 4.6 BERTScore-F1 points, and it is the best system on every automatic metric.
2. **DPO does not improve on SFT by these measures.** It is 0.7 ROUGE-1 points and 0.35 BERTScore-F1 points behind, and slightly behind on ROUGE-2 and ROUGE-L as well. Preference optimisation changed the outputs, but it did not improve similarity to the reference summaries.
3. **DPO and SFT trade off on factuality signals.** SFT raises fewer repeated trigrams (3 against 8) while DPO raises fewer number flags (24 against 29). Neither pattern is decisive.
4. **The extractive baseline is not a straw man.** Lead-1 has the lowest ROUGE of all four systems, yet its BERTScore-F1 (0.7009) is close to the zero-shot model's (0.7058): a first sentence is semantically on-topic even when its wording differs from the reference.
5. **The zero-shot base has the highest BERTScore recall and the lowest precision.** Its summaries are more than twice as long (42.1 tokens against about 18), so they cover more of the reference and also contain more that the reference does not say. Length drives part of that pattern.
6. **Truncated inputs lower every system's scores** by roughly 2–6 ROUGE-1 points. The ranking is unchanged.
7. **The human review shows what the metrics hide.** Lead-1 makes no factual errors but covers the main event only 54% of the time; SFT and DPO cover 76% and 90% while introducing 24 and 20 factual errors in 50 examples. Readability is 4.42 / 3.74 / 4.66 / 4.62.

## 9. Limitations

- **Human evaluation is single-reviewer and AI-assisted** (section 7). The scores were reviewed and approved by Ahmed, but they are not blind multi-annotator ratings, so there is no inter-annotator agreement to report.
- **One reference per article.** ROUGE and BERTScore penalise valid paraphrases that differ from the single human summary.
- **No significance testing.** These are single-run means over 500 examples, with no confidence intervals or paired tests, so the SFT/DPO gap is described as observed, not as proven.
- **Truncated inputs.** 128 of 500 articles are truncated; the split is reported separately rather than hidden.
- **The metrics inherit the team's predictions.** Any error in the prediction files propagates into these numbers. The notebook validates their internal consistency (ids, order, references, reused Base predictions, no empty cells), not their correctness.
- **BERTScore was originally produced on a GPU.** Recomputing on CPU reproduces the same values to within a few decimals in the last place.
- **Lead-1 sentence splitting differs slightly from notebook 08.** This notebook also splits on line breaks, which changes Lead-1 ROUGE-1 from 0.15535 to 0.15582. The other three systems are unaffected because their text comes from the team's files.

## 10. Running the notebook

1. Open `notebooks/09_ahmed_baselines_and_comparison.ipynb` in Google Colab (or Jupyter).
2. Run all cells. Internet access is needed for the package install, the three prediction files, and the BERTScore checkpoint.
3. Runtime: a few minutes for ROUGE and the diagnostics, several minutes more for BERTScore (much faster on a GPU runtime).
4. Everything is written to `/content/ahmed_baseline_comparison/results/`. The files are identical to the ones committed in `output/09_ahmed_baselines_comparison/`.

The notebook downloads the prediction files from the `Dev` branch of this repository, so it always evaluates the same data the team committed.

## 11. Output files

| File | Contents |
|---|---|
| `final_performance_comparison.csv` | ROUGE, BERTScore and average length for all four systems |
| `rouge_results.csv` | ROUGE-1 / 2 / L per system |
| `bertscore_results.csv` | BERTScore precision, recall, F1 per system |
| `improvement_over_zero_shot.csv` | Metric deltas against Zero-shot (Base) |
| `complete_vs_truncated.csv` | ROUGE for all 500, the 372 complete and the 128 truncated articles |
| `per_article_rouge_scores.csv` | Per-article ROUGE for all four systems, with the article and reference |
| `output_quality_diagnostics.csv` | Empty, non-Arabic, number flags, repeated trigrams, average words |
| `human_evaluation_50.csv` | The 50-example paired review sheet with the filled ratings: article, reference, all four systems' summaries, and 12 rating columns |
| `human_evaluation_summary.csv` | Approved human-evaluation summary: factual errors, main-event coverage, readability (see section 7) |
| `verification_report.json` | Every validation check, the metric configuration, and the human-evaluation status |
| `rouge_comparison.png` | Bar chart of ROUGE by system |
| `bertscore_comparison.png` | Bar chart of BERTScore by system |
| `summary_length_comparison.png` | Bar chart of average summary length |
| `human_evaluation_comparison.png` | Bar chart of human readability ratings |
