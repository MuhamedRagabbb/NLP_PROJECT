"""Build preference pairs (chosen / rejected) for the DPO bonus stage.

The pool is the training rows removed by the faithfulness filter: their original
summary contains facts that are not in the article, so it is the *rejected* answer.
The *chosen* answer is a summary that is supported by the article:

  --chosen-from lead   the article's first sentence (no model needed, works now)
  --chosen-from model  the SFT model's own summary, kept only if it passes is_faithful
                       (needs a GPU and the trained SFT model; recommended for the final run)

Usage (from the repository root):
    python scripts/prepare_dpo.py --data-dir /content/drive/MyDrive/Qwen_FineTuning/data
    python scripts/prepare_dpo.py --data-dir ... --chosen-from model --sft-model /path/to/sft_model
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_prep import (build_prompt, clean_split, is_faithful,  # noqa: E402
                           lead_sentence, load_splits, save_jsonl, to_dpo_example,
                           truncate_tokens)


def lead_candidates(pool):
    """Chosen = first sentence of the article, if it looks like a real one-sentence summary."""
    chosen = pool["text"].map(lead_sentence)
    words = chosen.str.split().str.len()
    ok = words.between(8, 60) & (chosen != pool["summary"])
    return pool[ok].assign(chosen=chosen[ok])


def model_candidates(pool, args, tokenizer):
    """Chosen = the SFT model's greedy summary, kept only if it is supported by the article."""
    import torch
    from transformers import AutoModelForCausalLM

    if os.path.exists(os.path.join(args.sft_model, "adapter_config.json")):
        from peft import AutoPeftModelForCausalLM
        model = AutoPeftModelForCausalLM.from_pretrained(args.sft_model, torch_dtype="auto", device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(args.sft_model, torch_dtype="auto", device_map="auto")
    model.eval()
    tokenizer.padding_side = "left"

    kept = []
    for start in range(0, len(pool), args.batch_size):
        batch = pool.iloc[start:start + args.batch_size]
        prompts = [tokenizer.apply_chat_template(
                       build_prompt(truncate_tokens(t, args.max_input_tokens, tokenizer)[0]),
                       tokenize=False, add_generation_prompt=True)
                   for t in batch["text"]]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for (_, row), gen in zip(batch.iterrows(), texts):
            gen = gen.strip()
            if len(gen.split()) >= 5 and gen != row["summary"] and is_faithful(gen, row["text"]):
                kept.append(row.to_dict() | {"chosen": gen})
        print(f"  generated {start + len(batch):6d} | kept {len(kept):6d}", end="\r")
        if len(kept) >= args.n_pairs:
            break
    print()
    return pd.DataFrame(kept)


def main():
    parser = argparse.ArgumentParser(description="Build DPO preference pairs.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="tokenizer")
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--n-pairs", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chosen-from", choices=["lead", "model"], default="lead")
    parser.add_argument("--sft-model", help="trained SFT model or LoRA adapter folder (for --chosen-from model)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-candidates", type=int, help="cap on pool rows to try (limits generation time)")
    args = parser.parse_args()
    if args.chosen_from == "model" and not args.sft_model:
        parser.error("--chosen-from model needs --sft-model")

    print("1/3 Loading and cleaning (same steps as prepare_data.py) ...")
    clean, _ = clean_split(load_splits(args.data_dir))
    pool = clean["train_unfaithful"].sample(frac=1, random_state=args.seed).reset_index(drop=True)
    print(f"  pool of unfaithful training rows: {len(pool)}")
    if args.max_candidates:
        pool = pool.head(args.max_candidates)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    print(f"2/3 Building chosen answers from: {args.chosen_from} ...")
    if args.chosen_from == "lead":
        candidates = lead_candidates(pool)
    else:
        candidates = model_candidates(pool, args, tokenizer)
    candidates = candidates.head(args.n_pairs)
    if len(candidates) < args.n_pairs:
        print(f"  warning: only {len(candidates)} pairs available")

    print("3/3 Writing pairs ...")
    pairs = pd.DataFrame([to_dpo_example(row, row["chosen"], args.max_input_tokens, tokenizer)
                          for _, row in candidates.iterrows()])
    path = os.path.join(args.data_dir, f"dpo_pairs_{args.chosen_from}.jsonl")
    save_jsonl(pairs, path)
    print(f"  {len(pairs)} pairs -> {path}")


if __name__ == "__main__":
    main()
