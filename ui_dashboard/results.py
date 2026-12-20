"""Read the committed evaluation outputs (no GPU, no model download)."""
from functools import lru_cache

import pandas as pd

from .checks import lead_1, quality_checks, rouge
from .config import OUTPUT

SYSTEM_COLUMNS = ["Lead-1", "Base", "Final SFT", "DPO"]


def _csv(path, **kwargs):
    file = OUTPUT / path
    if not file.is_file():
        return pd.DataFrame({"missing file": [str(file.relative_to(OUTPUT.parent))]})
    return pd.read_csv(file, encoding="utf-8-sig", keep_default_na=False, **kwargs)


def _round(df, digits=2):
    return df.round(digits)


# ------------------------------------------------------------------ tables
def final_scores():
    df = _csv("08_final_evaluation/comparison.csv")
    if "ROUGE-1" in df:
        df[["ROUGE-1", "ROUGE-2", "ROUGE-L"]] = df[["ROUGE-1", "ROUGE-2", "ROUGE-L"]].round(2)
        df["BERT_F1"] = df["BERT_F1"].round(4)
        df = df.rename(columns={"BERT_F1": "BERTScore F1"})
    return df


def quality_rates():
    df = _csv("08_final_evaluation/quality_percentages_and_words.csv")
    names = {"mean_words": "mean words", "non_arabic": "< half Arabic %", "repeated": "repeated phrase %",
             "bad_length": "not 1-2 sentences %", "mixed_han": "mixed Han %", "format_fail": "any format failure %",
             "strict_fail": "format or Han %", "high_overlap": "high overlap %", "number_flag": "number not in article %"}
    keep = ["Model"] + [c for c in names if c in df]
    return _round(df[keep].rename(columns=names)) if "Model" in df else df


def by_truncation():
    df = _csv("08_final_evaluation/by_truncation.csv")
    return _round(df) if "ROUGE-1" in df else df


def sft_validation():
    df = _csv("08_final_evaluation/validation.csv")
    return _round(df.rename(columns={df.columns[0]: "Run"})) if len(df.columns) > 1 else df


def human_eval():
    df = _csv("09_baselines_comparison/human_evaluation_summary.csv")
    keep = ["Model", "N", "Factual error rate (%)", "Main event coverage (%)", "Average readability (1–5)"]
    return df[[c for c in keep if c in df]]


def copy_adjusted():
    df = _csv("09_baselines_comparison/b2_sft_dpo_copy_adjusted_comparison.csv")
    for col in ("All-output ROUGE-1", "Non-copy ROUGE-1"):
        if col in df:
            df[col] = (100 * df[col].astype(float)).round(2)
    return df


def chart_long(df, value_cols, id_col="Model"):
    """Long format for gr.BarPlot."""
    if id_col not in df:
        return pd.DataFrame({id_col: [], "metric": [], "value": []})
    return df.melt(id_vars=[id_col], value_vars=value_cols, var_name="metric", value_name="value")


FIGURES = {
    "ROUGE (09)": "09_baselines_comparison/rouge_comparison.png",
    "BERTScore (09)": "09_baselines_comparison/bertscore_comparison.png",
    "Human evaluation B1 (09)": "09_baselines_comparison/human_evaluation_comparison.png",
    "Summary length (09)": "09_baselines_comparison/summary_length_comparison.png",
    "SFT runs (03)": "03_sft_3b_full/exp3_3b_final_comparison.png",
    "Loss 1.5B (01)": "01_sft_1.5b_8k/exp3_1p5b_loss.png",
    "Loss 3B 8K (02)": "02_sft_3b_8k/exp3_3b_loss.png",
    "Loss 3B full (03)": "03_sft_3b_full/exp3_3b_final_loss.png",
}


def figure(name):
    path = OUTPUT / FIGURES[name]
    return str(path) if path.is_file() else None


# ------------------------------------------------------------------ test_500
@lru_cache(maxsize=1)
def test_500():
    """One row per test article with all four system outputs."""
    sft = _csv("06_inference_sft_full/test_500_predictions.csv", dtype={"id": str})
    dpo = _csv("07_inference_dpo/test_500_dpo_predictions.csv", dtype={"id": str})
    if "Article" not in sft or "Article" not in dpo:
        return pd.DataFrame()
    shared = ["id", "Article", "Reference", "Truncated", "Base"]
    data = sft.merge(dpo, on=shared, validate="one_to_one", sort=False)
    data["Lead-1"] = data["Article"].map(lead_1)
    return data


def test_ids(filter_name="all"):
    data = test_500()
    if data.empty:
        return []
    if filter_name == "all":
        return data["id"].tolist()
    system, check = filter_name.split("|")
    flags = [quality_checks(a, s)[check] for a, s in zip(data["Article"], data[system])]
    return data.loc[flags, "id"].tolist()


def test_row(article_id):
    data = test_500()
    row = data.loc[data["id"] == article_id]
    if row.empty:
        return None
    row = row.iloc[0]
    table = []
    for system in SYSTEM_COLUMNS:
        checks = quality_checks(row["Article"], row[system])
        flags = [k for k, v in checks.items() if v is True]
        table.append({"System": system, **rouge(row["Reference"], row[system]),
                      "words": checks["words"], "flags": ", ".join(flags) or "—",
                      "missing numbers": checks["missing numbers"] or "—"})
    return row, pd.DataFrame(table)


DATA_PIPELINE = pd.DataFrame([
    ["original train", 37519, "—"],
    ["article < 50 words", 37183, 336],
    ["summary < 5 words", 37119, 64],
    ["duplicate article", 37117, 2],
    ["also in val/test (leakage)", 37079, 38],
    ["summary not supported by article", 18262, 18817],
], columns=["step (train)", "rows left", "removed"])

DATA_FILES = pd.DataFrame([
    ["train_sft.jsonl", 18262, "SFT training"],
    ["validation_sft.jsonl", 2467, "validation (faithfulness-filtered)"],
    ["test_500.jsonl / test_500_sft.jsonl", 500, "fixed test sample, never filtered"],
    ["dpo_pairs_lead.jsonl", 5000, "DPO pairs (1,000 used)"],
], columns=["file", "rows", "used for"])

EDA_FINDINGS = pd.DataFrame([
    ["missing values", "0 nulls, 0 empty texts"],
    ["duplicates / leakage", "94 duplicate articles; 12 test + 14 val summaries also in train"],
    ["length", "article median 313 words; summary median 24 words (one sentence)"],
    ["tokens", "1 word ≈ 2.15 Qwen tokens; 1024 tokens keeps 72% of articles whole"],
    ["lead bias", "weak: first third 29.5%, last third 22.6% of summary words"],
    ["abstractive", "87% of summary bigrams are not in the article"],
    ["boilerplate", "«مواضيع قد تهمك نهاية» in ~70% of articles, removed"],
    ["faithfulness", "48.9% of summary words not in article; 72.1% of summaries with a number use a number absent from the article"],
], columns=["question", "finding"])
