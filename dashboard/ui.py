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
# تلخيص الأخبار العربية — Dashboard
**Qwen2.5-3B + QLoRA على XL-Sum العربي.** كل حاجة في الفريق متوصلة هنا: الداتا ← التدريب ← DPO ← التقييم ← الـ API.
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
        raise gr.Error("اكتب أو الصق مقال الأول.")
    if not labels and not via_backend:
        raise gr.Error("اختار نظام واحد على الأقل.")
    prompt = {v: k for k, v in PROMPTS.items()}[prompt_label]
    cards, rows = [], []
    if via_backend:
        try:
            res = _http_json(f"{config.BACKEND_URL}/api/summarize", {"text": article}, timeout=600)
        except Exception as exc:
            raise gr.Error(f"الـ backend مش شغّال على {config.BACKEND_URL}: {exc}")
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
    meta = f"`{row['id']}` · المقال {'**اتقص عند 1024 توكن**' if cut else 'كامل'}"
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
### إزاي الأجزاء متوصلة ببعض
1. الداشبورد: `Browser → Gradio :8000/ui → ModelRunner`
2. التطبيق: `Client → Express :3000/api/summarize → POST :8000/summarize → ModelRunner`
3. الموديل: `ModelRunner → Qwen2.5-3B + LoRA adapters (sft / dpo)`

- الداشبورد وخدمة الموديل **سيرفر واحد** على `http://{config.HOST}:{config.PORT}`.
- الـ Express backend (بتاع يوسف) بيكلّم `MODEL_SERVICE_URL=http://{config.HOST}:{config.PORT}` بنفس العقد: `{{"text": ...}}` ← `{{"summary": ...}}`.
- `POST /summarize` بيقبل كمان `system` = `lead1 | base | sft | dpo` و`prompt` = `strict | training`.
- لو الموديل مش متاح، بيرجّع Lead-1 ومعاه `fallback: true` (اقفلها بـ `FALLBACK_TO_LEAD=false`).

### الـ adapters (مش على GitHub)
حط الفولدر أو الـ ZIP اللي نزل من Kaggle هنا، أو غيّر المسار بمتغيّر بيئة:
- `{config.SFT_ADAPTER}` ← `SFT_ADAPTER`
- `{config.DPO_ADAPTER}` ← `DPO_ADAPTER`
"""


# ------------------------------------------------------------------ layout
def build_ui():
    with gr.Blocks(title="Arabic News Summarisation") as demo:
        gr.Markdown(INTRO, rtl=True)

        with gr.Tab("لخّص مقال"):
            with gr.Row():
                with gr.Column(scale=3):
                    article = gr.Textbox(label="المقال", lines=12, rtl=True,
                                         placeholder="الصق مقال أخبار عربي هنا…")
                    reference = gr.Textbox(label="الملخص المرجعي (اختياري، عشان يحسب ROUGE)", lines=2, rtl=True)
                    example_btn = gr.Button("هات مقال عشوائي من test_500")
                with gr.Column(scale=2):
                    systems = gr.CheckboxGroup(list(SYSTEMS.values()), value=["Lead-1"], label="الأنظمة")
                    prompt = gr.Radio(list(PROMPTS.values()), value=PROMPTS["strict"], label="البرومبت")
                    via_backend = gr.Checkbox(label="ابعت عن طريق الـ Express backend (:3000) — بيستخدم DEFAULT_SYSTEM",
                                              value=False)
                    gr.Markdown("أول طلب لموديل بيحمّل Qwen 3B (أول مرة بيتنزّل ~6 GB). "
                                "على CPU الملخص الواحد بياخد دقيقة أو أكتر.", rtl=True)
                    run_btn = gr.Button("لخّص", variant="primary")
            out_cards = gr.Markdown(rtl=True)
            out_table = gr.Dataframe(label="الفحوصات", wrap=True, interactive=False)
            example_btn.click(random_example, outputs=[article, reference])
            run_btn.click(run_summaries, [article, systems, prompt, reference, via_backend], [out_cards, out_table])

        with gr.Tab("مستكشف test_500"):
            gr.Markdown("نفس الـ 500 مقال اللي كل الأنظمة اتقيّمت عليها. الملخصات هنا محفوظة من نوت بوك 06 و07 "
                        "(مش بتتولد من جديد)، والفحوصات هي نفس فحوصات نوت بوك 08.", rtl=True)
            all_ids = results.test_ids("all")
            with gr.Row():
                filt = gr.Dropdown(list(FILTERS), value="All 500 articles", label="فلتر")
                art_id = gr.Dropdown(all_ids, value=all_ids[0] if all_ids else None,
                                     label="id المقال", filterable=True)
            count = gr.Markdown(f"**{len(all_ids)}** articles")
            first = show_article(all_ids[0] if all_ids else None)
            meta = gr.Markdown(first[0])
            with gr.Row():
                ex_article = gr.Textbox(first[1], label="المقال (بعد القص)", lines=10, rtl=True, interactive=False)
                ex_ref = gr.Textbox(first[2], label="الملخص المرجعي", lines=3, rtl=True, interactive=False)
            ex_cards = gr.Markdown(first[3], rtl=True)
            ex_table = gr.Dataframe(first[4], label="ROUGE والفحوصات لكل نظام", wrap=True, interactive=False)
            outputs = [meta, ex_article, ex_ref, ex_cards, ex_table]
            filt.change(filter_ids, filt, [art_id, count], show_progress="hidden")
            art_id.change(show_article, art_id, outputs, show_progress="minimal")

        with gr.Tab("النتائج"):
            gr.Markdown("### النتيجة النهائية — نفس الـ 500 مقال (نوت بوك 08)", rtl=True)
            gr.Dataframe(results.final_scores(), interactive=False)
            with gr.Row():
                fig_name = gr.Dropdown(list(results.FIGURES), value="ROUGE (09)", label="رسمة")
            fig = gr.Image(results.figure("ROUGE (09)"), show_label=False, height=420)
            fig_name.change(results.figure, fig_name, fig)
            gr.Markdown("### فحوصات الجودة (% من 500 ملخص)", rtl=True)
            gr.Dataframe(results.quality_rates(), interactive=False)
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### مقال كامل قصاد مقصوص", rtl=True)
                    gr.Dataframe(results.by_truncation(), interactive=False)
                with gr.Column():
                    gr.Markdown("### تجارب الـ SFT (100 مقال validation)", rtl=True)
                    gr.Dataframe(results.sft_validation(), interactive=False)
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### B1 — تقييم بشري على 50 مقال", rtl=True)
                    gr.Dataframe(results.human_eval(), interactive=False)
                with gr.Column():
                    gr.Markdown("### B2 — SFT قصاد DPO بعد شيل النسخ", rtl=True)
                    gr.Dataframe(results.copy_adjusted(), interactive=False)

        with gr.Tab("الداتا"):
            gr.Markdown("### التنضيف على train (`clean_split`)", rtl=True)
            gr.Dataframe(results.DATA_PIPELINE, interactive=False)
            gr.Markdown("validation: 4,689 ← 2,467 (فلتر الأمانة بس) · test: 4,689 ما اتلمسش", rtl=True)
            gr.Markdown("### الملفات اللي اتسلّمت للفريق", rtl=True)
            gr.Dataframe(results.DATA_FILES, interactive=False)
            gr.Markdown("### أهم نتايج الـ EDA", rtl=True)
            gr.Dataframe(results.EDA_FINDINGS, interactive=False, wrap=True)

        with gr.Tab("الحالة والربط") as status_tab:
            gr.Markdown(API_HELP, rtl=True)
            status = gr.JSON(label="الحالة")
            gr.Button("حدّث الحالة").click(status_report, outputs=status)
            # Refresh when the tab opens (a page-load event would target an unmounted tab).
            status_tab.select(status_report, outputs=status)
    return demo
