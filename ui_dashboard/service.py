"""One local server for the whole project.

    http://127.0.0.1:8000/ui         Gradio dashboard
    POST http://127.0.0.1:8000/summarize   model service used by the Express backend
    GET  http://127.0.0.1:8000/health      health check
    GET  http://127.0.0.1:8000/systems     which systems are available

Run from the repository root:
    python -m ui_dashboard.service
"""
import gradio as gr
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from . import config
from .checks import quality_checks
from .models import SYSTEMS, runner
from .ui import build_ui

app = FastAPI(title="Arabic News Summarisation — model service")


class SummarizeRequest(BaseModel):
    text: str
    # Kept for the Express contract. Length is fixed by MAX_NEW_TOKENS (128) as in training.
    max_length: int | None = None
    min_length: int | None = None
    system: str | None = None  # lead1 | base | sft | dpo
    prompt: str = "strict"      # strict | training


@app.get("/health")
def health():
    return {"status": "ok", "models": runner.status()}


@app.get("/systems")
def systems():
    available = runner.available()
    return {key: {"name": name, "available": available[key]} for key, name in SYSTEMS.items()}


@app.post("/summarize")
def summarize(req: SummarizeRequest):
    if not req.text.strip():
        raise HTTPException(400, "Field 'text' must be a non-empty string.")
    system = (req.system or config.DEFAULT_SYSTEM).lower()
    if system not in SYSTEMS:
        raise HTTPException(400, f"Unknown system '{system}'. Use one of {list(SYSTEMS)}.")
    note = None
    try:
        result = runner.summarize(req.text, system, req.prompt)
    except Exception as exc:
        if not config.FALLBACK_TO_LEAD:
            raise HTTPException(503, str(exc)) from exc
        note = f"{SYSTEMS[system]} unavailable ({exc}). Returned Lead-1 instead."
        result = runner.summarize(req.text, "lead1")
    checks = quality_checks(result["article"], result["summary"])
    return {
        "summary": result["summary"],
        "system": result["system"],
        "system_name": SYSTEMS[result["system"]],
        "truncated": result["truncated"],
        "seconds": result["seconds"],
        "fallback": note is not None,
        "note": note,
        "checks": {k: v for k, v in checks.items() if k != "missing numbers"},
    }


@app.get("/")
def root():
    return RedirectResponse("/ui")


app = gr.mount_gradio_app(app, build_ui(), path="/ui")


if __name__ == "__main__":
    print(f"Dashboard:     http://{config.HOST}:{config.PORT}/ui")
    print(f"Model service: http://{config.HOST}:{config.PORT}/summarize")
    uvicorn.run(app, host=config.HOST, port=config.PORT)
