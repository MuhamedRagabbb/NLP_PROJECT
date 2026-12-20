# Evaluation walkthrough

[Project home](../README.md) · [All 11 notebooks and run settings](experiments.md)

## Start with the same 500 articles

Run the [setup commands](../README.md#run-the-evaluation) and open [08 · Final evaluation](../notebooks/08-final-evaluation.ipynb). It reads the [Base and Full SFT predictions](../output/06_inference_sft_full/test_500_predictions.csv) and [DPO predictions](../output/07_inference_dpo/test_500_dpo_predictions.csv). The notebook checks that 500 unique IDs match, along with articles, references, truncation flags and Base outputs.

Run the cells in order. Section 6 writes seven CSV tables directly to [output/08_final_evaluation/](../output/08_final_evaluation/). Rerunning it replaces the same seven files. Test scores are calculated from prediction text.

| Saved result | Contents |
| --- | --- |
| [Model comparison](../output/08_final_evaluation/comparison.csv) | ROUGE and BERTScore F1 for all four systems |
| [BERTScore](../output/08_final_evaluation/bertscore_results.csv) | Precision, recall and F1 |
| [Truncation](../output/08_final_evaluation/by_truncation.csv) | Test scores by article length group |
| [Quality counts](../output/08_final_evaluation/quality_counts.csv) | Number of summaries flagged by each check |
| [Quality rates and length](../output/08_final_evaluation/quality_percentages_and_words.csv) | Percentages and average word counts |
| [Article checks](../output/08_final_evaluation/article_checks.csv) | All 2,000 checks by article ID and system |
| [Validation](../output/08_final_evaluation/validation.csv) | Earlier SFT runs on 100 validation articles |

## Section 2 · Compare the models

1. Lead-1 takes the article's first sentence. Base generates a summary without a project adapter. Full SFT and DPO use the adapted 3B model.
2. Arabic normalization removes diacritics and tatweel, unifies Alef variants and maps Alef Maqsura to Ya. ROUGE-1 measures unigram overlap, ROUGE-2 measures adjacent word-pair overlap and ROUGE-L measures the longest common subsequence. The notebook averages per-article F1.
3. Multilingual BERT compares contextual token representations. It scores the outputs. Qwen generates them.
4. Show the final table. Full SFT leads on all four similarity metrics. Its ROUGE-1 was 27.72 on 372 complete articles and 22.28 on 128 truncated articles. These groups contain different stories, so the gap cannot be attributed solely to truncation.

Use the [validation comparison](experiments.md#sft-validation) to discuss model size. The 1.5B run is separate from the four-system test table.

## Sections 3 and 4 · Inspect errors

Show the percentage table and the final example. Each column below covers 500 outputs. Rates are percentages except for mean words.

| Measure | Lead-1 | Base | Full SFT | DPO |
| --- | ---: | ---: | ---: | ---: |
| Mean words | 28.10 | 41.93 | 17.90 | 18.51 |
| Empty | 0 | 0 | 0 | 0 |
| Fewer than half Arabic letters | 0 | 0.4 | 0 | 0 |
| Malformed | 0 | 0 | 0 | 0 |
| Repeated three-word phrase | 5.6 | 3.6 | 0.6 | 1.6 |
| Outside one or two sentences | 0 | 6.0 | 0.2 | 0.2 |
| Any format failure | 5.6 | 9.4 | 0.8 | 1.8 |
| Arabic mixed with Han characters | 0 | 6.2 | 1.0 | 1.2 |
| Format failure or mixed Han | 5.6 | 14.2 | 1.8 | 3.0 |
| Exact article copy after normalization | 0 | 0 | 0 | 0 |
| High word overlap | 98.8 | 0 | 4.2 | 16.4 |
| Unmatched digit sequence | 0 | 4.0 | 5.8 | 4.8 |

Format failures count each affected output once across the first five error types. The stricter rate also includes mixed Han characters. Punctuation can mislead sentence counting. Repeated phrases can be legitimate. The overlap check requires at least eight words and matches at least 90% of summary words against article word counts, regardless of order.

**Discussion example.** In article `140404_india_rape_death_sentences`, the source distinguishes a current death sentence from a prior life sentence in a separate case. The SFT output merges them and includes 死刑. Most letters are still Arabic, and a digit check cannot detect the mistaken relationship. Use the source excerpt to explain why similarity scores alone cannot verify facts.

**DPO trade-off.** DPO favored first sentences over training references rejected by a lexical and numerical filter. This may encourage reuse of article wording. A rejected reference may still be a valid paraphrase. Five fewer number flags and 61 more high-overlap flags do not establish a factuality improvement.

## Submission checklist

Based on the university brief, pages 1–3, Project 1.

- **Core evidence.** Show the [data process](data.md), [adaptation settings and runtimes](experiments.md#reproducing-the-recorded-runs), shared test sample, both baselines, four metrics and separate error rates. Describe how validation informed training decisions. Keep test scores for reporting.
- **Reproducibility.** Preserve the scoring environment versions with the final submission. The experiment guide records package pins, elapsed times and GPU capacity. Actual peak GPU usage is unknown.
- **B1, improved evaluation (2 bonus marks).** The automated checks are exploratory. The project does not claim a validated human evaluation.
- **B2, comparison (3 bonus marks).** Explain the same-data 1.5B versus 3B experiment and the Full SFT versus DPO trade-off. More training is unnecessary for this comparison.
- **Individual assessment (3 marks).** Each member should explain an error they encountered, its effect and how they investigated it, then answer questions about the team’s method.
- **Submission.** Complete and print the cover sheet on page 1. The brief specifies a five-mark deduction if it is missing.
