"""
FastAPI service exposing the distilled student model.

Phase 5 — Développement et intégration du système.

Endpoints (same contract as the TP, adapted to a generative model):
    GET  /          accueil
    GET  /health    vérification du service et du modèle
    POST /predict   exécution d'une prédiction (génération de texte)
    GET  /metrics   exposition des métriques Prometheus
    GET  /docs      documentation Swagger

The model is loaded once, lazily, behind lru_cache. Loading it on every
request would make each call take seconds instead of milliseconds, and
patching get_model() is what lets the unit tests run without any weights.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from functools import lru_cache

import torch
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field, field_validator
from transformers import AutoModelForCausalLM, AutoTokenizer

# --------------------------------------------------------------- configuration

MODEL_PATH = os.getenv("MODEL_PATH", "model")
MODEL_NAME = os.getenv("MODEL_NAME", "KDMythos-S-124M")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")
BASE_MODEL = os.getenv("BASE_MODEL", "gpt2")
TEACHER_MODEL = os.getenv("TEACHER_MODEL", "gpt2-medium")
GIT_SHA = os.getenv("GIT_SHA", "dev")

MAX_NEW_TOKENS_LIMIT = int(os.getenv("MAX_NEW_TOKENS_LIMIT", "256"))
MAX_PROMPT_CHARS = int(os.getenv("MAX_PROMPT_CHARS", "4000"))

# Observability of prompts. Off by default: prompt text can contain anything
# a user typed, so storing it is a decision someone must take deliberately
# rather than inherit. With it off we still log the length and a hash, which
# is enough to detect input drift without keeping the content.
LOG_PROMPTS = os.getenv("LOG_PROMPTS", "false").lower() == "true"

# Azure App Service hourly rate, used to turn compute seconds into a cost
# figure. We self-host, so there is no per-token price: the honest unit is
# compute time, converted at the rate of the plan actually being paid for.
COMPUTE_COST_PER_HOUR = float(os.getenv("COMPUTE_COST_PER_HOUR", "0.013"))

# One structured line per request. JSON because a log a machine can parse is
# worth more in production than a pretty one.
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)
request_logger = logging.getLogger("kdmythos.requests")

app = FastAPI(
    title="KDMythos MLOps API",
    description="Serving layer for a knowledge-distilled student language model.",
    version=MODEL_VERSION,
)

# Exposes http_request_duration_seconds and http_requests_total on /metrics,
# which is what the PromQL queries in the TP read.
Instrumentator().instrument(app).expose(app)

# ------------------------------------------------------------------- métriques

PREDICTIONS = Counter(
    "kdmythos_predictions_total",
    "Number of text generations served.",
    ["status"],
)

OUTPUT_TOKENS = Histogram(
    "kdmythos_output_tokens",
    "Completion length in tokens. A shift in this distribution is the "
    "cheapest early warning that model behaviour has changed.",
    buckets=(1, 5, 10, 20, 40, 64, 128, 256),
)

INFERENCE_SECONDS = Histogram(
    "kdmythos_inference_duration_seconds",
    "Model generation time, excluding HTTP overhead.",
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0),
)

EMPTY_OUTPUTS = Counter(
    "kdmythos_empty_outputs_total",
    "Generations that produced no usable text.",
)

# --- Coût de calcul -------------------------------------------------------
# We self-host, so there is no per-token invoice. The real cost is compute
# time on the App Service plan; tokens per second is what converts one into
# the other.

COMPUTE_SECONDS = Counter(
    "kdmythos_compute_seconds_total",
    "Cumulative model compute time. Multiplied by the plan's hourly rate "
    "this gives the running cost of serving the model.",
)

TOKENS_GENERATED = Counter(
    "kdmythos_tokens_generated_total",
    "Cumulative tokens generated. With compute seconds this yields "
    "tokens per second and therefore cost per 1000 tokens.",
)

TOKENS_PER_SECOND = Histogram(
    "kdmythos_tokens_per_second",
    "Generation throughput of a single request.",
    buckets=(1, 2, 5, 10, 20, 50, 100, 200),
)

# --- Qualité de sortie ----------------------------------------------------
# These are the signals that say the MODEL has degraded, as opposed to the
# service being slow or erroring. No HTTP metric can show either of them.

REPETITION_RATE = Histogram(
    "kdmythos_repetition_rate",
    "Fraction of repeated 4-grams in the output. A small model trained on "
    "a limited budget loops; a rising rate means it is looping more.",
    buckets=(0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0),
)

TRUNCATED_OUTPUTS = Counter(
    "kdmythos_truncated_outputs_total",
    "Generations stopped by the token limit rather than by an end-of-text "
    "token. A high rate means answers are being cut off mid-sentence.",
)


# --------------------------------------------------------------------- schémas


class PredictInput(BaseModel):
    """Validated before the model is ever touched."""

    prompt: str = Field(..., min_length=1, description="Texte d'entrée.")
    max_new_tokens: int = Field(
        64, ge=1, le=MAX_NEW_TOKENS_LIMIT, description="Nombre de tokens à générer."
    )
    temperature: float = Field(0.7, gt=0.0, le=2.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    seed: int | None = Field(
        None, description="Fixe la graine pour un résultat stable."
    )

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, value: str) -> str:
        # min_length=1 still allows "   ", which is not a usable prompt.
        if not value.strip():
            raise ValueError("prompt must not be empty or whitespace only")
        if len(value) > MAX_PROMPT_CHARS:
            raise ValueError(f"prompt exceeds {MAX_PROMPT_CHARS} characters")
        return value


class PredictOutput(BaseModel):
    prediction: str
    prompt_tokens: int
    completion_tokens: int
    duration_ms: float
    model_name: str
    model_version: str

    # Quality and cost, returned on every response so a caller can judge the
    # answer, not only receive it.
    tokens_per_second: float
    repetition_rate: float
    truncated: bool
    request_id: str


# ------------------------------------------------------- qualité de sortie


def repetition_rate(token_ids: list[int], n: int = 4) -> float:
    """
    Fraction of repeated n-grams in the generated sequence.

    0.0 means every 4-gram is unique; values near 1.0 mean the model is
    looping on the same phrase. This is the cheapest reliable detector of
    the failure mode a small, under-trained language model actually has.
    """
    if len(token_ids) < n + 1:
        return 0.0

    grams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return 1.0 - (len(set(grams)) / len(grams))


def prompt_signature(prompt: str) -> str:
    """
    Stable short hash of a prompt.

    Lets the same question be recognised across requests, and a prompt
    distribution to be compared between time windows for drift in phase 8,
    without storing what anyone typed.
    """
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


# ----------------------------------------------------------------- chargement


@lru_cache
def get_model():
    """
    Load the model and tokenizer once.

    lru_cache gives a singleton without a global, and it is the seam the
    unit tests patch so they can run before any model exists.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------- points d'accès


@app.get("/")
def home():
    return {
        "message": "KDMythos API",
        "model": MODEL_NAME,
        "version": MODEL_VERSION,
        "base_model": BASE_MODEL,
        "teacher_model": TEACHER_MODEL,
        "git_sha": GIT_SHA,
        "docs": "/docs",
    }


@app.get("/health")
def health():
    """
    Vérification du service et du modèle.

    Touching the model here is deliberate: a process that is alive but
    cannot load its weights is not healthy, and the smoke test after a
    deploy must catch exactly that case.
    """
    get_model()
    return {"status": "UP", "model": MODEL_NAME, "version": MODEL_VERSION}


@app.post("/predict", response_model=PredictOutput)
def predict(data: PredictInput):
    """Génère une continuation du prompt fourni."""
    request_id = str(uuid.uuid4())[:8]
    model, tokenizer = get_model()

    if data.seed is not None:
        torch.manual_seed(data.seed)

    inputs = tokenizer(data.prompt, return_tensors="pt")
    prompt_tokens = int(inputs["input_ids"].shape[-1])

    start = time.perf_counter()
    try:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=data.max_new_tokens,
                temperature=data.temperature,
                top_p=data.top_p,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
    except Exception as exc:  # pragma: no cover - defensive
        PREDICTIONS.labels(status="error").inc()
        # Never return the traceback: it would leak paths and model internals.
        raise HTTPException(status_code=500, detail="Generation failed") from exc

    duration = time.perf_counter() - start

    generated_ids = outputs[0][prompt_tokens:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    completion_tokens = int(len(generated_ids))
    token_list = [int(t) for t in generated_ids]

    # --- qualité de sortie ------------------------------------------------
    rep_rate = repetition_rate(token_list)
    # Stopped by the budget rather than by an end-of-text token: the answer
    # was cut off, which is a different failure from a bad answer.
    truncated = (
        completion_tokens >= data.max_new_tokens
        and tokenizer.eos_token_id not in token_list
    )
    throughput = completion_tokens / duration if duration > 0 else 0.0

    # --- métriques --------------------------------------------------------
    PREDICTIONS.labels(status="success").inc()
    INFERENCE_SECONDS.observe(duration)
    OUTPUT_TOKENS.observe(completion_tokens)
    COMPUTE_SECONDS.inc(duration)
    TOKENS_GENERATED.inc(completion_tokens)
    TOKENS_PER_SECOND.observe(throughput)
    REPETITION_RATE.observe(rep_rate)
    if truncated:
        TRUNCATED_OUTPUTS.inc()
    if not text.strip():
        EMPTY_OUTPUTS.inc()

    # --- journalisation ---------------------------------------------------
    # One structured line per request. The prompt itself is recorded only
    # when LOG_PROMPTS is enabled; otherwise its hash and length are kept,
    # which is enough to measure input drift without storing user text.
    log_record = {
        "request_id": request_id,
        "model_version": MODEL_VERSION,
        "prompt_hash": prompt_signature(data.prompt),
        "prompt_chars": len(data.prompt),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "duration_ms": round(duration * 1000, 2),
        "tokens_per_second": round(throughput, 2),
        "repetition_rate": round(rep_rate, 4),
        "truncated": truncated,
        "compute_cost_usd": round(duration / 3600 * COMPUTE_COST_PER_HOUR, 8),
    }
    if LOG_PROMPTS:
        log_record["prompt"] = data.prompt
        log_record["completion"] = text
    request_logger.info(json.dumps(log_record, ensure_ascii=False))

    return PredictOutput(
        prediction=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        duration_ms=round(duration * 1000, 2),
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        tokens_per_second=round(throughput, 2),
        repetition_rate=round(rep_rate, 4),
        truncated=truncated,
        request_id=request_id,
    )
