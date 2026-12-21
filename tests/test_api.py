"""
Tests de l'API — Phase 6, job `tests`.

The model is patched, so these run in CI in seconds without any weights
present. That is the same technique as the TP: patch("app.main.get_model").
The real model is exercised later by JMeter against the running service.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def fake_model(generated_text: str = " Paris is the capital.", n_new: int = 6):
    """
    Build a stand-in for (model, tokenizer).

    The tokenizer returns a tensor-like object with a known shape so the
    endpoint's token arithmetic runs unchanged; the model returns a fixed
    sequence so the assertion is deterministic.
    """
    import torch

    tokenizer = MagicMock()
    tokenizer.return_value = {"input_ids": torch.zeros((1, 4), dtype=torch.long)}
    tokenizer.eos_token_id = 50256
    tokenizer.decode.return_value = generated_text

    model = MagicMock()
    model.generate.return_value = torch.zeros((1, 4 + n_new), dtype=torch.long)

    return model, tokenizer


# ------------------------------------------------------------------ endpoints


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["message"] == "KDMythos API"
    # Provenance must be reported: it is how a deploy or rollback is verified.
    for field in ("model", "version", "base_model", "teacher_model", "git_sha"):
        assert body[field]


def test_health():
    with patch("app.main.get_model"):
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "UP"


def test_health_fails_when_the_model_cannot_load():
    """
    A process that is alive but cannot load its weights is not healthy.
    The post-deploy smoke test depends on this returning an error.
    """
    with patch("app.main.get_model", side_effect=OSError("no weights")):
        with pytest.raises(OSError):
            client.get("/health")


def test_prediction():
    with patch("app.main.get_model", return_value=fake_model()):
        response = client.post(
            "/predict",
            json={"prompt": "The capital of France is", "max_new_tokens": 10},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == " Paris is the capital."
    assert body["prompt_tokens"] == 4
    assert body["completion_tokens"] == 6
    assert body["duration_ms"] >= 0
    assert body["model_name"]
    assert body["model_version"]


def test_metrics():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "kdmythos_predictions_total" in response.text


def test_metrics_increment_after_a_prediction():
    """
    A dashboard wired to a counter nobody increments is the most common
    monitoring failure there is, so assert the counter actually moves.
    """
    before = client.get("/metrics").text
    with patch("app.main.get_model", return_value=fake_model()):
        client.post("/predict", json={"prompt": "hello", "max_new_tokens": 5})
    after = client.get("/metrics").text
    assert before != after


# ----------------------------------------------------------------- validation


def test_invalid_data():
    response = client.post("/predict", json={})
    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload,reason",
    [
        ({"prompt": ""}, "prompt vide"),
        ({"prompt": "   "}, "prompt composé d'espaces"),
        ({"prompt": "hi", "max_new_tokens": 0}, "zéro token"),
        ({"prompt": "hi", "max_new_tokens": -5}, "tokens négatifs"),
        ({"prompt": "hi", "max_new_tokens": 999999}, "au-delà de la limite"),
        ({"prompt": "hi", "temperature": 0}, "température nulle"),
        ({"prompt": "hi", "temperature": 99}, "température hors bornes"),
        ({"prompt": "hi", "top_p": 1.5}, "top_p hors bornes"),
    ],
)
def test_invalid_requests_are_rejected(payload, reason):
    """Bad input returns 422, never a 500."""
    response = client.post("/predict", json=payload)
    assert response.status_code == 422, f"{reason} devrait être rejeté"


def test_oversized_prompt_is_rejected():
    response = client.post("/predict", json={"prompt": "x" * 10_000})
    assert response.status_code == 422


# ------------------------------------------------- qualité de sortie (LLMOps)


def test_repetition_rate_is_zero_for_unique_output():
    """A sequence with no repeated 4-gram scores 0."""
    from app.main import repetition_rate

    assert repetition_rate([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) == 0.0


def test_repetition_rate_is_high_for_a_looping_output():
    """
    The failure mode a small under-trained model actually has: looping.
    Twelve repeats of the same 3 tokens must score close to 1.
    """
    from app.main import repetition_rate

    assert repetition_rate([1, 2, 3] * 12) > 0.8


def test_repetition_rate_handles_short_sequences():
    """Fewer tokens than the n-gram size must not raise."""
    from app.main import repetition_rate

    assert repetition_rate([]) == 0.0
    assert repetition_rate([1, 2]) == 0.0


def test_prompt_signature_is_stable_and_distinct():
    """
    Same prompt, same hash — so a prompt distribution can be compared
    between time windows without storing what anyone typed.
    """
    from app.main import prompt_signature

    assert prompt_signature("bonjour") == prompt_signature("bonjour")
    assert prompt_signature("bonjour") != prompt_signature("bonsoir")
    assert len(prompt_signature("bonjour")) == 12


def test_prediction_reports_quality_and_cost_fields():
    """Every response carries enough to judge the answer, not just receive it."""
    with patch("app.main.get_model", return_value=fake_model()):
        response = client.post(
            "/predict", json={"prompt": "hello", "max_new_tokens": 10}
        )

    body = response.json()
    assert "tokens_per_second" in body and body["tokens_per_second"] >= 0
    assert "repetition_rate" in body and 0.0 <= body["repetition_rate"] <= 1.0
    assert "truncated" in body and isinstance(body["truncated"], bool)
    assert body["request_id"]


def test_truncation_is_detected():
    """
    Hitting the token budget without an end-of-text token means the answer
    was cut off. That is a different failure from a bad answer, so it is
    reported separately.
    """
    # fake_model returns 6 new tokens, all zeros, and eos_token_id is 50256,
    # so asking for exactly 6 means the budget was reached without an EOS.
    with patch("app.main.get_model", return_value=fake_model(n_new=6)):
        response = client.post(
            "/predict", json={"prompt": "hello", "max_new_tokens": 6}
        )

    assert response.json()["truncated"] is True


def test_llmops_metrics_are_exposed():
    """The model-health and cost metrics must reach Prometheus."""
    with patch("app.main.get_model", return_value=fake_model()):
        client.post("/predict", json={"prompt": "hello", "max_new_tokens": 5})

    text = client.get("/metrics").text
    for metric in (
        "kdmythos_compute_seconds_total",
        "kdmythos_tokens_generated_total",
        "kdmythos_tokens_per_second",
        "kdmythos_repetition_rate",
        "kdmythos_truncated_outputs_total",
        "kdmythos_empty_outputs_total",
    ):
        assert metric in text, f"métrique absente : {metric}"


def test_prompts_are_not_logged_by_default(caplog):
    """
    Prompt text is user input. It is logged only when LOG_PROMPTS is
    switched on deliberately, never by default.
    """
    import logging as _logging

    secret = "mon-prompt-confidentiel-12345"
    with caplog.at_level(_logging.INFO, logger="kdmythos.requests"):
        with patch("app.main.get_model", return_value=fake_model()):
            client.post("/predict", json={"prompt": secret, "max_new_tokens": 5})

    logged = " ".join(record.message for record in caplog.records)
    assert secret not in logged, "le prompt a été journalisé alors qu'il ne devrait pas"
    assert "prompt_hash" in logged, "le hash du prompt devrait être journalisé"


def test_errors_do_not_leak_internals():
    """An error response must not expose paths, modules or tracebacks."""
    body = client.post("/predict", json={"prompt": ""}).text
    for leak in ("Traceback", "/home/", "site-packages", "app.main"):
        assert leak not in body
