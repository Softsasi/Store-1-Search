"""FastAPI production wrapper for Store-1-Search."""

import os
from fastapi import FastAPI
from pydantic import BaseModel
from inference import MODEL_NAME, predict

app = FastAPI(
    title="Softsasi Store-1-Search API",
    description="FastAPI microservice for Store-1-Search (0.8B) — Multilingual Store Search & Reranker",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    prompt: str
    temperature: float = 0.1
    max_tokens: int = 512


class PredictResponse(BaseModel):
    model: str
    output: str


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "endpoint": "/v1/search"}


@app.post("/v1/search", response_model=PredictResponse)
@app.post("/v1/predict", response_model=PredictResponse)
def run_predict(req: PredictRequest):
    out = predict(req.prompt, temperature=req.temperature, max_tokens=req.max_tokens)
    return PredictResponse(model=MODEL_NAME, output=out)
