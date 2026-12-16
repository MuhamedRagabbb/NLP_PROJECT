"""Build every data file the team uses, from the raw XL-Sum Arabic download.

Usage (from the repository root):
    python scripts/prepare_data.py --data-dir /content/drive/MyDrive/Qwen_FineTuning/data
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_prep import (build_sft_split, clean_split, load_splits,  # noqa: E402
                           make_test_sample, save_jsonl)


def main():
    parser = argparse.ArgumentParser(description="Prepare XL-Sum Arabic for SFT.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--n-test", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-novel", type=float, default=0.5,
                        help="max share of summary words missing from the article")
    args = parser.parse_args()

    print("1/4 Loading official splits ...")
    dfs = load_splits(args.data_dir)

    print("2/4 Cleaning ...")
    clean, report = clean_split(dfs, max_novel=args.max_novel)
    print(f"validation rows after faithfulness filter: {len(clean['validation'])}")
    print(report.to_string(index=False))

    print("3/4 Fixed test sample ...")
    test_500 = make_test_sample(clean["test"], n=args.n_test, seed=args.seed)
    save_jsonl(test_500, os.path.join(args.data_dir, f"test_{args.n_test}.jsonl"))
    for name in ["train", "validation"]:
        save_jsonl(clean[name], os.path.join(args.data_dir, f"{name}_clean.jsonl"))

    print("4/4 Building SFT files ...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    splits = {"train": clean["train"], "validation": clean["validation"],
              f"test_{args.n_test}": test_500}
    for name, df in splits.items():
        sft = build_sft_split(df, args.max_input_tokens, tokenizer)
        path = os.path.join(args.data_dir, f"{name}_sft.jsonl")
        save_jsonl(sft, path)
        print(f"  {name:10s} {len(sft):6d} rows  truncated {100 * sft['truncated'].mean():5.1f}%  -> {path}")

    print("Done.")


if __name__ == "__main__":
    main()
