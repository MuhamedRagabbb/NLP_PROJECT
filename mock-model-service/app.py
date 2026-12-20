"""
Minimal mock of Zaki's Python/FastAPI model service.

Run this to see the Node API return a REAL summary (source: "model")
instead of the mock fallback. It does naive Arabic summarisation by
returning the first couple of sentences — just enough to prove the
end-to-end wiring works before the real model is ready.

Run:
    pip install fastapi uvicorn
    uvicorn app:app --host 127.0.0.1 --port 8000
"""

import re

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Mock Arabic Summarizer Model")


class SummarizeRequest(BaseModel):
    text: str
    max_length: int | None = None
    min_length: int | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/summarize")
def summarize(req: SummarizeRequest):
    # Split on Arabic/Latin sentence enders and keep the first 2 sentences.
    sentences = re.split(r"(?<=[\.!\?؟।])\s+", req.text.strip())
    sentences = [s for s in sentences if s]
    summary = " ".join(sentences[:2]) if sentences else req.text.strip()
    return {"summary": summary}
