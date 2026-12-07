"""Data preparation for Arabic news summarisation (XL-Sum Arabic).

Shared functions used by the data pipeline, training, evaluation and the API.
Every component must build prompts with `build_prompt` so that inputs at
inference time match the training data exactly.
"""
import os
import re
import tarfile

import pandas as pd

EXPECTED_ROWS = {"train": 37519, "val": 4689, "test": 4689}
COLUMNS = ["id", "url", "title", "summary", "text"]

SYSTEM_PROMPT = "أنت مساعد متخصص في تلخيص الأخبار العربية."
USER_TEMPLATE = (
    "لخّص المقال التالي في جملة واحدة باللغة العربية الفصحى، "
    "مع الحفاظ على الحدث الرئيسي والأسماء المهمة.\n\n"
    "المقال:\n{article}"
)

URL_RE = re.compile(r"https?://\S+|www\.\S+")
BOILERPLATE_RE = re.compile(r"مواضيع قد تهمك\s*(نهاية)?")
SPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------- loading
def download_xlsum_arabic(data_dir):
    """Download and extract the official XL-Sum Arabic files once."""
    os.makedirs(data_dir, exist_ok=True)
    files = {s: os.path.join(data_dir, f"arabic_{s}.jsonl") for s in EXPECTED_ROWS}
    if not all(os.path.exists(f) for f in files.values()):
        from huggingface_hub import hf_hub_download
        archive = hf_hub_download("csebuetnlp/xlsum", "data/arabic_XLSum_v2.0.tar.bz2",
                                  repo_type="dataset")
        with tarfile.open(archive, "r:bz2") as tar:
            tar.extractall(data_dir, filter="data")
    return files


def load_splits(data_dir):
    """Read the three official splits as DataFrames and check their sizes."""
    files = download_xlsum_arabic(data_dir)
    names = {"train": "train", "val": "validation", "test": "test"}
    dfs = {}
    for split, path in files.items():
        df = pd.read_json(path, lines=True, dtype={"id": str})
        if len(df) != EXPECTED_ROWS[split]:
            raise ValueError(f"{split}: expected {EXPECTED_ROWS[split]} rows, got {len(df)}")
        dfs[names[split]] = df[COLUMNS]
    return dfs


# ---------------------------------------------------------------- cleaning
def normalize_text(s):
    """Remove URLs, the BBC widget text and extra whitespace. Letters are never changed."""
    s = URL_RE.sub(" ", s)
    s = BOILERPLATE_RE.sub(" ", s)
    s = SPACE_RE.sub(" ", s)
    return s.strip()


def clean_split(dfs, min_text_words=50, min_summary_words=5):
    """Normalise every split; drop short, duplicate and leaked rows from train only."""
    clean = {split: df[COLUMNS].copy() for split, df in dfs.items()}
    for df in clean.values():
        df["text"] = df["text"].map(normalize_text)
        df["summary"] = df["summary"].map(normalize_text)

    train = clean["train"]
    report = [("original", len(train))]

    train = train[train["text"].str.split().str.len() >= min_text_words]
    report.append((f"article < {min_text_words} words", len(train)))

    train = train[train["summary"].str.split().str.len() >= min_summary_words]
    report.append((f"summary < {min_summary_words} words", len(train)))

    train = train.drop_duplicates(subset="text", keep="first")
    report.append(("duplicate article", len(train)))

    held_out = pd.concat([clean["validation"], clean["test"]])
    leaked = (train["text"].isin(set(held_out["text"]))
              | train["summary"].isin(set(held_out["summary"])))
    train = train[~leaked]
    report.append(("also in val/test (leakage)", len(train)))

    clean["train"] = train.reset_index(drop=True)

    report = pd.DataFrame(report, columns=["step", "train rows left"])
    report["removed"] = (-report["train rows left"].diff()).fillna(0).astype(int)
    return clean, report


def make_test_sample(test, n, seed):
    """Fixed random evaluation sample. Everyone evaluates on this sample only."""
    return test.sample(n=n, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------- SFT format
def truncate_tokens(text, max_tokens, tokenizer):
    """Cut text to at most `max_tokens` tokens on a word boundary. Returns (text, was_truncated)."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return text, False
    cut = tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)
    return cut.rsplit(" ", 1)[0], True


def build_prompt(article):
    """Chat messages (system + user) for one article. Used in training, evaluation and the API."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(article=article)},
    ]


def to_sft_example(row, max_tokens, tokenizer):
    """One conversational prompt/completion example for SFTTrainer."""
    article, was_truncated = truncate_tokens(row["text"], max_tokens, tokenizer)
    return {
        "id": row["id"],
        "prompt": build_prompt(article),
        "completion": [{"role": "assistant", "content": row["summary"]}],
        "truncated": was_truncated,
    }


def build_sft_split(df, max_tokens, tokenizer):
    records = [to_sft_example(row, max_tokens, tokenizer) for _, row in df.iterrows()]
    return pd.DataFrame(records)


def prepare_article(raw_text, max_tokens, tokenizer):
    """Full input pipeline for one new article (API / demo): clean -> truncate -> prompt."""
    article, _ = truncate_tokens(normalize_text(raw_text), max_tokens, tokenizer)
    return build_prompt(article)


def save_jsonl(df, path):
    df.to_json(path, orient="records", lines=True, force_ascii=False)
