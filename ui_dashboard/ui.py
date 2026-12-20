"""Gradio dashboard: live summaries, the test_500 explorer, results, data and status."""
import json
import random
import urllib.request

import gradio as gr
import pandas as pd

from . import config, results
from .checks import quality_checks, rouge
from .models import PROMPTS, SYSTEMS, runner

SYSTEM_BY_LABEL = {name: key for key, name in SYSTEMS.items()}
FILTERS = {
    "All 500 articles": "all",
    "Final SFT: number not in article": "Final SFT|number not in article",
    "DPO: number not in article": "DPO|number not in article",
    "Final SFT: high overlap with article": "Final SFT|high overlap with article (>=90%)",
    "DPO: high overlap with article": "DPO|high overlap with article (>=90%)",
    "Base: mixed Han characters": "Base|mixed Han characters",
    "Final SFT: mixed Han characters": "Final SFT|mixed Han characters",
}

INTRO = """
# Arabic News Summarisation — Dashboard
**Qwen2.5-3B + QLoRA on XL-Sum Arabic.** Every part of the project in one place: data → SFT → DPO → evaluation → API.
"""


# ------------------------------------------------------------------ helpers
def _http_json(url, payload=None, timeout=5):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


# ------------------------------------------------------------------ tab 1: summarise
def random_example():
    data = results.test_500()
    if data.empty:
        return "", ""
    row = data.iloc[random.randrange(len(data))]
    return row["Article"], row["Reference"]


def _cards(items):
    """items: list of (title, text). Markdown blocks, one per system."""
    return "\n\n".join(f"**{title}**\n\n> {text}" for title, text in items)


def _metrics_row(label, article, summary, reference, **extra):
    checks = quality_checks(article, summary)
    row = {"System": label, **extra, "words": checks["words"],
           "flags": ", ".join(k for k, v in checks.items() if v is True) or "—",
           "missing numbers": checks["missing numbers"] or "—"}
    if reference.strip():
        row.update(rouge(reference, summary))
    return row


def run_summaries(article, labels, prompt_label, reference, via_backend):
    if not article.strip():
        raise gr.Error("Paste an article first.")
    if not labels and not via_backend:
        raise gr.Error("Select at least one system.")
    prompt = {v: k for k, v in PROMPTS.items()}[prompt_label]
    cards, rows = [], []
    if via_backend:
        try:
            res = _http_json(f"{config.BACKEND_URL}/api/summarize", {"text": article}, timeout=600)
        except Exception as exc:
            raise gr.Error(f"The backend is not reachable at {config.BACKEND_URL}: {exc}")
        title = f"Express backend → model service (source: {res.get('source')})"
        cards.append((title, res.get("summary", "")))
        rows.append(_metrics_row("via backend", article, res.get("summary", ""), reference,
                                 source=res.get("source")))
        return _cards(cards), pd.DataFrame(rows)
    for label in labels:
        try:
            res = runner.summarize(article, SYSTEM_BY_LABEL[label], prompt)
        except Exception as exc:
            cards.append((label, f"⚠ {exc}"))
            continue
        cards.append((label, res["summary"]))
        rows.append(_metrics_row(label, article, res["summary"], reference,
                                 seconds=res["seconds"], **{"article cut at 1024": res["truncated"]}))
    return _cards(cards), pd.DataFrame(rows)


# ------------------------------------------------------------------ tab 2: explorer
def filter_ids(filter_label):
    ids = results.test_ids(FILTERS[filter_label])
    return gr.update(choices=ids, value=ids[0] if ids else None), f"**{len(ids)}** articles"


def show_article(article_id):
    found = results.test_row(article_id) if article_id else None
    if found is None:
        return "", "", "", "", pd.DataFrame()
    row, table = found
    cut = row["Truncated"] in (True, "True")
    meta = f"`{row['id']}` · article {'**truncated at 1,024 tokens**' if cut else 'complete'}"
    names = {"Base": "Zero-shot (Base 3B)", "Final SFT": "Final SFT 3B", "DPO": "DPO 3B"}
    cards = _cards([(names.get(c, c), row[c]) for c in results.SYSTEM_COLUMNS])
    return meta, row["Article"], row["Reference"], cards, table


# ------------------------------------------------------------------ tab 5: status
def status_report():
    report = {"model service": runner.status(), "systems": runner.available(),
              "default system for /summarize": config.DEFAULT_SYSTEM,
              "fallback to Lead-1": config.FALLBACK_TO_LEAD}
    try:
        report["express backend"] = _http_json(f"{config.BACKEND_URL}/health")
    except Exception as exc:
        report["express backend"] = f"not running at {config.BACKEND_URL} ({type(exc).__name__})"
    return report


API_HELP = f"""
### How the parts connect
1. Dashboard: `Browser → Gradio :8000/ui → ModelRunner`
2. Application: `Client → Express :3000/api/summarize → POST :8000/summarize → ModelRunner`
3. Model: `ModelRunner → Qwen2.5-3B + LoRA adapters (sft / dpo)`

- The dashboard and the model service run as **one server** at `http://{config.HOST}:{config.PORT}`.
- The Express backend calls `MODEL_SERVICE_URL=http://{config.HOST}:{config.PORT}` with the same contract: `{{"text": ...}}` → `{{"summary": ...}}`.
- `POST /summarize` also accepts `system` = `lead1 | base | sft | dpo` and `prompt` = `strict | training`.
- If a model is unavailable, the service returns Lead-1 with `fallback: true` (disable with `FALLBACK_TO_LEAD=false`).

### Adapters (not in Git)
Place the folder or the Kaggle ZIP here, or set the environment variable:
- `SFT_ADAPTER` → `{config.SFT_ADAPTER}`
- `DPO_ADAPTER` → `{config.DPO_ADAPTER}`
"""


# ------------------------------------------------------------------ layout
def build_ui():
    with gr.Blocks(title="Arabic News Summarisation") as demo:
        gr.Markdown(INTRO)

        with gr.Tab("Summarise"):
            with gr.Row():
                with gr.Column(scale=3):
                    article = gr.Textbox(label="Article (Arabic)", lines=12, rtl=True,
                                         placeholder="Paste an Arabic news article…")
                    reference = gr.Textbox(label="Reference summary (optional, used for ROUGE)", lines=2, rtl=True)
                    example_btn = gr.Button("Load a random test_500 article")
                with gr.Column(scale=2):
                    systems = gr.CheckboxGroup(list(SYSTEMS.values()), value=["Lead-1"], label="Systems")
                    prompt = gr.Radio(list(PROMPTS.values()), value=PROMPTS["strict"], label="Prompt")
                    via_backend = gr.Checkbox(label="Send through the Express backend (:3000) — uses DEFAULT_SYSTEM",
                                              value=False)
                    gr.Markdown("The first model request loads Qwen2.5-3B (about 6 GB on the first download). "
                                "On a CPU, one summary takes a minute or more.")
                    run_btn = gr.Button("Summarise", variant="primary")
            out_cards = gr.Markdown(rtl=True)
            out_table = gr.Dataframe(label="Checks", wrap=True, interactive=False)
            example_btn.click(random_example, outputs=[article, reference])
            run_btn.click(run_summaries, [article, systems, prompt, reference, via_backend], [out_cards, out_table])

        with gr.Tab("test_500 explorer"):
            gr.Markdown("The 500 test articles every system was evaluated on. Summaries are the saved outputs of "
                        "notebooks 06 and 07 (not regenerated); the checks are the same as notebook 08.")
            all_ids = results.test_ids("all")
            with gr.Row():
                filt = gr.Dropdown(list(FILTERS), value="All 500 articles", label="Filter")
                art_id = gr.Dropdown(all_ids, value=all_ids[0] if all_ids else None,
                                     label="Article id", filterable=True)
            count = gr.Markdown(f"**{len(all_ids)}** articles")
            first = show_article(all_ids[0] if all_ids else None)
            meta = gr.Markdown(first[0])
            with gr.Row():
                ex_article = gr.Textbox(first[1], label="Article (as given to the model)", lines=10, rtl=True, interactive=False)
                ex_ref = gr.Textbox(first[2], label="Reference summary", lines=3, rtl=True, interactive=False)
            ex_cards = gr.Markdown(first[3], rtl=True)
            ex_table = gr.Dataframe(first[4], label="ROUGE and checks per system", wrap=True, interactive=False)
            outputs = [meta, ex_article, ex_ref, ex_cards, ex_table]
            filt.change(filter_ids, filt, [art_id, count], show_progress="hidden")
            art_id.change(show_article, art_id, outputs, show_progress="minimal")

        with gr.Tab("Results"):
            gr.Markdown("### Final scores — same 500 test articles (notebook 08)")
            gr.Dataframe(results.final_scores(), interactive=False)
            with gr.Row():
                fig_name = gr.Dropdown(list(results.FIGURES), value="ROUGE (09)", label="Figure")
            fig = gr.Image(results.figure("ROUGE (09)"), show_label=False, height=420)
            fig_name.change(results.figure, fig_name, fig)
            gr.Markdown("### Output quality checks (% of 500 summaries)")
            gr.Dataframe(results.quality_rates(), interactive=False)
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Complete vs truncated articles")
                    gr.Dataframe(results.by_truncation(), interactive=False)
                with gr.Column():
                    gr.Markdown("### SFT runs (100 validation articles)")
                    gr.Dataframe(results.sft_validation(), interactive=False)
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### B1 — human evaluation (50 articles)")
                    gr.Dataframe(results.human_eval(), interactive=False)
                with gr.Column():
                    gr.Markdown("### B2 — SFT vs DPO, copy-adjusted")
                    gr.Dataframe(results.copy_adjusted(), interactive=False)

        with gr.Tab("Data"):
            gr.Markdown("### Cleaning the training split (`clean_split`)")
            gr.Dataframe(results.DATA_PIPELINE, interactive=False)
            gr.Markdown("validation: 4,689 → 2,467 (faithfulness filter only) · test: 4,689, never filtered")
            gr.Markdown("### Files delivered to the team")
            gr.Dataframe(results.DATA_FILES, interactive=False)
            gr.Markdown("### Key EDA findings")
            gr.Dataframe(results.EDA_FINDINGS, interactive=False, wrap=True)

        with gr.Tab("Status & wiring") as status_tab:
            gr.Markdown(API_HELP)
            status = gr.JSON(label="Status")
            gr.Button("Refresh status").click(status_report, outputs=status)
            # Refresh when the tab opens (a page-load event would target an unmounted tab).
            status_tab.select(status_report, outputs=status)
    return demo
