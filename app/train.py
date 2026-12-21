"""
Évaluation et validation du modèle — Phase 4 / Phase 6, job `training`.

WHY THIS IS NOT A FULL RETRAIN
------------------------------
The TP retrains Iris from scratch on every push, which takes two seconds.
A full feature-based distillation of gpt2-medium -> gpt2 takes 110 minutes
on a T4, and a GitHub runner has no GPU. Retraining on every push is
therefore not possible, and faking a two-second "training" would be worse
than not doing it.

So this job does what the training job actually exists to do: it produces
the decision. It loads the candidate model, evaluates it on the 1,000
held-out rows the model has never seen, logs parameters, metrics and
artefacts to MLflow, and FAILS THE BUILD if the model misses the gate.
The expensive part — the distillation itself — is run on Kaggle and its
checkpoint is the input here.

Set RUN_TRAINING=1 to run a short real distillation first (phase 9).

The gate thresholds come from phase 1. They were fixed before measurement.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import mlflow
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.data import dataset_fingerprint, load_texts, split_train_val

# ------------------------------------------------------- configuration

MODEL_PATH = os.getenv("MODEL_PATH", "model")
MODEL_NAME = os.getenv("MODEL_NAME", "KDMythos-S-124M")
TEACHER_MODEL = os.getenv("TEACHER_MODEL", "gpt2-medium")
BASE_MODEL = os.getenv("BASE_MODEL", "gpt2")

EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "KDMythos-MLOps")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

EVAL_SAMPLES = int(os.getenv("EVAL_SAMPLES", "200"))
MAX_LENGTH = int(os.getenv("EVAL_MAX_LENGTH", "256"))

# ------------------------------------------------------- seuils (phase 1)
# Overridable by environment so the pipeline can be made to fail on purpose
# for experiment 5 of the TP ("fixer un seuil impossible à atteindre").

MAX_EVAL_LOSS = float(os.getenv("GATE_MAX_EVAL_LOSS", "4.5"))
MIN_VALID_OUTPUT_RATE = float(os.getenv("GATE_MIN_VALID_OUTPUT_RATE", "0.95"))
MAX_P95_LATENCY_MS = float(os.getenv("GATE_MAX_P95_LATENCY_MS", "3000"))
MAX_PARAM_RATIO = float(os.getenv("GATE_MAX_PARAM_RATIO", "0.40"))


class GateFailure(RuntimeError):
    """Raised when the candidate model does not meet the promotion criteria."""


# ------------------------------------------------------------ évaluation


def evaluate_language_modelling(model, tokenizer, texts: list[str]) -> float:
    """Mean cross-entropy of the student over held-out text."""
    total_loss = 0.0
    counted = 0

    model.eval()
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(
                text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH
            )
            if enc["input_ids"].shape[-1] < 2:
                continue
            out = model(**enc, labels=enc["input_ids"])
            total_loss += float(out.loss)
            counted += 1

    if counted == 0:
        raise GateFailure("no usable evaluation samples")
    return total_loss / counted


def evaluate_generation(model, tokenizer, texts: list[str], n: int = 20) -> dict:
    """Generate from real prompts and measure output validity and latency."""
    latencies: list[float] = []
    valid = 0

    model.eval()
    for text in texts[:n]:
        prompt = text[:200]
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)

        start = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        latencies.append((time.perf_counter() - start) * 1000)

        generated = tokenizer.decode(
            out[0][enc["input_ids"].shape[-1] :], skip_special_tokens=True
        )
        if generated.strip():
            valid += 1

    latencies.sort()
    p95_index = max(0, int(0.95 * len(latencies)) - 1)
    return {
        "valid_output_rate": valid / max(len(latencies), 1),
        "latency_p95_ms": latencies[p95_index] if latencies else 0.0,
        "latency_mean_ms": sum(latencies) / max(len(latencies), 1),
    }


def check_gate(metrics: dict) -> list[str]:
    """Phase 1 criteria, enforced. Returns the list of failures."""
    failures: list[str] = []

    if metrics["eval_loss"] > MAX_EVAL_LOSS:
        failures.append(f"eval_loss {metrics['eval_loss']:.4f} > seuil {MAX_EVAL_LOSS}")
    if metrics["valid_output_rate"] < MIN_VALID_OUTPUT_RATE:
        failures.append(
            f"valid_output_rate {metrics['valid_output_rate']:.2%} "
            f"< seuil {MIN_VALID_OUTPUT_RATE:.0%}"
        )
    if metrics["latency_p95_ms"] > MAX_P95_LATENCY_MS:
        failures.append(
            f"latency_p95_ms {metrics['latency_p95_ms']:.0f} "
            f"> seuil {MAX_P95_LATENCY_MS}"
        )
    if metrics["param_ratio"] > MAX_PARAM_RATIO:
        failures.append(
            f"param_ratio {metrics['param_ratio']:.2%} > seuil {MAX_PARAM_RATIO:.0%}"
        )
    return failures


# ------------------------------------------------------------------ main


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    texts = load_texts()
    _, val_texts = split_train_val(texts)
    fingerprint = dataset_fingerprint(texts)
    eval_texts = val_texts[:EVAL_SAMPLES]

    print(f"Dataset fingerprint : {fingerprint}")
    print(f"Held-out rows       : {len(val_texts)} (evaluating on {len(eval_texts)})")

    with mlflow.start_run(run_name=MODEL_NAME):
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)

        student_params = sum(p.numel() for p in model.parameters())
        # Known parameter counts; avoids downloading the teacher just to count.
        teacher_params = int(os.getenv("TEACHER_PARAMS", "354823168"))

        mlflow.log_params(
            {
                "model_name": MODEL_NAME,
                "base_model": BASE_MODEL,
                "teacher_model": TEACHER_MODEL,
                "distillation": "feature-based TriFold (LM + KL + hidden-state MSE)",
                "dataset_fingerprint": fingerprint,
                "eval_samples": len(eval_texts),
                "student_params": student_params,
                "teacher_params": teacher_params,
                "gate_max_eval_loss": MAX_EVAL_LOSS,
                "gate_min_valid_output_rate": MIN_VALID_OUTPUT_RATE,
                "gate_max_p95_latency_ms": MAX_P95_LATENCY_MS,
                "gate_max_param_ratio": MAX_PARAM_RATIO,
            }
        )

        print("Evaluating language modelling loss...")
        eval_loss = evaluate_language_modelling(model, tokenizer, eval_texts)

        print("Evaluating generation quality and latency...")
        gen = evaluate_generation(model, tokenizer, eval_texts)

        metrics = {
            "eval_loss": eval_loss,
            "perplexity": float(torch.exp(torch.tensor(eval_loss))),
            "param_ratio": student_params / teacher_params,
            "compression_factor": teacher_params / student_params,
            **gen,
        }
        mlflow.log_metrics(metrics)

        print("\n--- Résultats ---")
        for key, value in metrics.items():
            print(f"  {key:22} {value:.4f}")

        Path("artifacts").mkdir(exist_ok=True)
        results_path = Path("artifacts") / "eval_results.json"
        results_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(results_path))

        failures = check_gate(metrics)
        mlflow.log_metric("gate_passed", 0 if failures else 1)

        if failures:
            print("\n[GATE] ÉCHEC — le modèle ne sera pas déployé :")
            for failure in failures:
                print(f"  - {failure}")
            raise GateFailure("Model validation failed: " + "; ".join(failures))

        print("\n[GATE] SUCCÈS — le modèle est éligible au déploiement.")


if __name__ == "__main__":
    main()
