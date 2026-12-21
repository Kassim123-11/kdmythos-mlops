"""
Feature-Based Knowledge Distillation - KDMythos (CUDA / Kaggle version)
=======================================================================

This file is the GPU edition of kd_script.py. The architecture, the TriFold
loss, the MLP adapters and the hook mechanism are UNCHANGED. Only the parts
that were written around the DirectML limitation have been rewritten.

Every difference from the original is marked with:   # GPU CHANGE:

WHY THIS FILE EXISTS
--------------------
The original script ran the teacher on a DirectML (AMD) device and the student
on CPU, because DirectML cannot execute a backward pass. That split forced a
device-to-device copy of every activation on every step and put the expensive
gradient computation on CPU. Measured cost: ~370 seconds per step.

On CUDA both models live on the same device, the copies disappear and mixed
precision becomes available. Expected cost: well under one second per step.

Teacher: gpt2-medium (355M, d=1024, 24 layers)  - frozen, inference only
Student: gpt2        (124M, d=768,  12 layers)  - trainable
"""

import argparse
import gc
import json
import logging
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

warnings.filterwarnings("ignore")

# Single source of truth for the dataset and the train/validation split.
from app.data import load_texts, split_train_val  # noqa: E402

# GPU CHANGE: the DirectML attention-mask patch is removed entirely.
# It existed only to work around an operator DirectML does not implement.
# CUDA supports masked_fill natively.


# =============================================================================
# CONFIGURATION
# =============================================================================


class DistillationConfig:
    """Configuration for high-fidelity knowledge distillation on CUDA."""

    # ---- Models (unchanged from the local script) ----
    TEACHER_MODEL = "gpt2-medium"  # 355M params, d=1024, 24 layers
    STUDENT_MODEL = "gpt2"  # 124M params, d=768,  12 layers
    STUDENT_HIDDEN_DIM = 768
    TEACHER_HIDDEN_DIM = 1024

    # Explicit layer alignment pairs: (student_layer, teacher_layer)
    LAYER_ALIGNMENT_PAIRS = [(3, 6), (6, 12), (9, 18), (11, 23)]

    # ---- Loss balancing (unchanged) ----
    TEMPERATURE = 2.0
    LM_LOSS_WEIGHT = 0.3  # ground-truth cross-entropy
    LOGITS_LOSS_WEIGHT = 0.3  # soft-target KL divergence
    FEATURE_LOSS_WEIGHT = 0.4  # deep feature alignment MSE

    # ---- GPU CHANGE: a real training budget instead of a smoke test ----
    # Local run was: BATCH_SIZE=1, MAX_SEQ_LENGTH=64, MAX_TRAIN_SAMPLES=8.
    BATCH_SIZE = 8
    GRADIENT_ACCUMULATION_STEPS = 2  # effective batch size 16
    MAX_SEQ_LENGTH = 256
    NUM_EPOCHS = 6
    MAX_TRAIN_SAMPLES = None  # None = use the whole dataset

    # ---- GPU CHANGE: held-out validation + early stopping ----
    # Without a validation split a falling training loss cannot be told apart
    # from memorisation. The split is also reused as the evaluation set in the
    # deployment pipeline's promotion gate.
    VALIDATION_SPLIT = 0.05  # 5% held out, never trained on
    EVAL_BATCH_SIZE = 16  # no gradients, so a bigger batch fits
    EARLY_STOPPING_PATIENCE = 2  # epochs without improvement before stopping
    EARLY_STOPPING_MIN_DELTA = 1e-3  # improvement smaller than this does not count

    LEARNING_RATE = 5e-5
    WARMUP_STEPS = 200
    WEIGHT_DECAY = 0.01
    GRAD_CLIP = 1.0

    # ---- Housekeeping ----
    SAVE_STEPS = 500
    SAVE_DIR = "./distilled_models"
    DATASET_PATH = "./data/training_data.jsonl"

    # GPU CHANGE: fp16 autocast is available on CUDA and roughly halves step time.
    USE_AMP = True

    SEED = 42

    def to_dict(self):
        """
        GPU CHANGE (bug fix): report the config that ACTUALLY ran.

        The original was a @classmethod reading cls.__dict__, so anything set
        at runtime (`config.NUM_EPOCHS = args.epochs` creates an *instance*
        attribute) was invisible to it. Every saved metrics.json therefore
        recorded the class defaults rather than the real run - a provenance
        bug that silently invalidates the record of the experiment.

        Class defaults are read first, then overridden by instance attributes.
        """
        values = {
            k: v
            for k, v in type(self).__dict__.items()
            if not k.startswith("_")
            and not isinstance(v, (classmethod, staticmethod))
            and not callable(v)
        }
        values.update({k: v for k, v in self.__dict__.items() if not k.startswith("_")})
        return values


# =============================================================================
# LOGGING
# =============================================================================


def setup_logging(log_dir: str = "./logs") -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"distillation_{stamp}.log"

    log = logging.getLogger("KDMythos")
    log.setLevel(logging.INFO)
    log.handlers.clear()

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter("%(message)s"))

    log.addHandler(file_handler)
    log.addHandler(stream_handler)
    return log


logger = setup_logging()


# =============================================================================
# DATASET
# =============================================================================


class TextDataset(Dataset):
    """Holds a list of raw text samples for knowledge distillation."""

    def __init__(self, examples: List[str]):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


# ---------------------------------------------------------------------------
# Data loading and splitting live in app/data.py and are imported, not copied.
#
# Two copies of the split would drift. If they drifted, this script would
# train on one set of rows while the promotion gate in app/train.py scored
# the model on a different set, and the validation number would be a lie.
# One source of truth is the only safe arrangement.
# ---------------------------------------------------------------------------


# =============================================================================
# ADVANCED MLP ADAPTER - dimensionality bridge student -> teacher (UNCHANGED)
# =============================================================================


class AdvancedMLPAdapter(nn.Module):
    """LayerNorm -> expand -> GELU -> project. Maps student dim to teacher dim."""

    def __init__(self, student_dim: int, teacher_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(student_dim),
            nn.Linear(student_dim, student_dim * 2),
            nn.GELU(),
            nn.Linear(student_dim * 2, teacher_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


# =============================================================================
# HIDDEN STATE HOOKS (UNCHANGED)
# =============================================================================


class HiddenStateHook:
    """Interceptors attached to specific transformer layers to capture activations."""

    def __init__(self):
        self.activations: Dict[str, torch.Tensor] = {}

    def __call__(self, name: str):
        def hook(model, input_tensor, output_tensor):
            if isinstance(output_tensor, tuple):
                self.activations[name] = output_tensor[0]
            else:
                self.activations[name] = output_tensor

        return hook


def attach_explicit_hooks(model, layers_to_hook: List[int]) -> HiddenStateHook:
    """Registers forward hooks onto decoder layers. Supports LLaMA/Qwen and GPT-2."""
    hook_handler = HiddenStateHook()

    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers  # LLaMA / Qwen
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers = model.transformer.h  # GPT-2
    else:
        raise ValueError("Unrecognized transformer layer topology")

    for idx in layers_to_hook:
        layers[idx].register_forward_hook(hook_handler(f"layer_{idx}"))
        logger.info(f"Attached hook to decoder layer {idx}")

    return hook_handler


# =============================================================================
# TRIFOLD DISTILLATION LOSS - CE + KL-Div + Masked MSE
# =============================================================================


class TriFoldDistillationLoss(nn.Module):
    """
    Three-component loss:
      1. Causal LM loss      - cross-entropy against the next token
      2. Soft-target loss    - KL divergence with temperature scaling
      3. Feature alignment   - masked MSE through the MLP adapters
    """

    def __init__(
        self,
        lm_weight: float,
        logits_weight: float,
        feature_weight: float,
        temperature: float,
    ):
        super().__init__()
        self.lm_weight = lm_weight
        self.logits_weight = logits_weight
        self.feature_weight = feature_weight
        self.temperature = temperature

        self.mse_loss = nn.MSELoss()
        # GPU CHANGE (bug fix): ignore padding positions in the LM loss.
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-100)
        self.kl_loss = nn.KLDivLoss(reduction="batchmean")

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        student_hooked_features: Dict[str, torch.Tensor],
        teacher_hooked_features: Dict[str, torch.Tensor],
        alignment_pairs: List[Tuple[int, int]],
        adapters: nn.ModuleDict,
        labels: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:

        # ------------------------------------------------------------------
        # 1. Causal language-modelling loss
        #
        # GPU CHANGE (bug fix): the original compared logits[t] with labels[t].
        # In a causal LM the logits at position t predict the token at t+1, so
        # the original was scoring the model on a token it had already been
        # shown. The standard shift is applied here.
        #
        # Padding positions are set to -100 so CrossEntropyLoss skips them;
        # previously the model was penalised for its predictions on <pad>.
        # ------------------------------------------------------------------
        shift_logits = student_logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        shift_mask = attention_mask[:, 1:].contiguous()
        shift_labels = shift_labels.masked_fill(shift_mask == 0, -100)

        vocab_size = shift_logits.size(-1)
        lm_loss = self.ce_loss(
            shift_logits.view(-1, vocab_size).float(),
            shift_labels.view(-1),
        )

        # ------------------------------------------------------------------
        # 2. Soft-target KL divergence, temperature scaled
        # GPU CHANGE: computed in float32 for numerical stability under AMP,
        # and restricted to non-padding positions.
        # ------------------------------------------------------------------
        teacher_logits_local = teacher_logits.to(
            device=student_logits.device, dtype=torch.float32
        )
        valid = attention_mask.bool().view(-1)

        s_flat = student_logits.float().view(-1, vocab_size)[valid]
        t_flat = teacher_logits_local.view(-1, vocab_size)[valid]

        student_log_probs = F.log_softmax(s_flat / self.temperature, dim=-1)
        teacher_probs = F.softmax(t_flat / self.temperature, dim=-1)
        logits_loss = self.kl_loss(student_log_probs, teacher_probs) * (
            self.temperature**2
        )

        # ------------------------------------------------------------------
        # 3. Feature alignment loss through the MLP bridges (UNCHANGED logic)
        # ------------------------------------------------------------------
        feature_loss = torch.zeros(
            (), device=student_logits.device, dtype=torch.float32
        )
        mask = attention_mask.unsqueeze(-1).float()
        num_aligned = 0
        layer_losses: Dict[str, float] = {}

        for s_idx, t_idx in alignment_pairs:
            s_key, t_key = f"layer_{s_idx}", f"layer_{t_idx}"
            if (
                s_key not in student_hooked_features
                or t_key not in teacher_hooked_features
            ):
                continue

            s_feat = student_hooked_features[s_key]
            t_feat = teacher_hooked_features[t_key].to(device=s_feat.device)

            adapter_key = f"bridge_s{s_idx}_t{t_idx}"
            projected_s_feat = adapters[adapter_key](s_feat).float()

            masked_projected = projected_s_feat * mask
            masked_target = t_feat.detach().float() * mask

            l_mse = self.mse_loss(masked_projected, masked_target)
            feature_loss = feature_loss + l_mse
            layer_losses[f"s{s_idx}_t{t_idx}"] = l_mse.item()
            num_aligned += 1

        if num_aligned > 0:
            feature_loss = feature_loss / num_aligned

        total_loss = (
            self.lm_weight * lm_loss
            + self.logits_weight * logits_loss
            + self.feature_weight * feature_loss
        )

        return {
            "total_loss": total_loss,
            "lm_loss": lm_loss.item(),
            "logits_loss": logits_loss.item(),
            "feature_loss": feature_loss.item(),
            "layer_losses": layer_losses,
            "num_aligned_layers": num_aligned,
        }


# =============================================================================
# TRAINER
# =============================================================================


class DistillationTrainer:
    """Orchestrates model loading, the training loop and checkpoint saving."""

    def __init__(self, config: DistillationConfig, log: logging.Logger):
        self.config = config
        self.logger = log
        self.device = self._setup_device()

        # GPU CHANGE: Accelerate is replaced by a plain GradScaler. One device,
        # one process, no distributed setup - fewer moving parts to explain.
        self.use_amp = bool(config.USE_AMP and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.logger.info(f"Device: {self.device} | AMP: {self.use_amp}")
        self.logger.info(
            f"Config: {json.dumps(config.to_dict(), indent=2, default=str)}"
        )

        self.teacher_model = None
        self.student_model = None
        self.student_tokenizer = None
        self.adapters = None
        self.criterion = None
        self.optimizer = None
        self.scheduler = None
        self.teacher_hook = None
        self.student_hook = None

        self.global_step = 0
        self.best_loss = float("inf")
        self.train_losses: List[float] = []
        self.epoch_metrics: List[dict] = []
        self.step_metrics: List[dict] = []

        # GPU CHANGE: validation tracking and early stopping state.
        self.val_losses: List[float] = []
        self.best_val_loss = float("inf")
        self.best_val_epoch = -1
        self.epochs_without_improvement = 0
        self.stopped_early = False

    def _setup_device(self) -> torch.device:
        """GPU CHANGE: CUDA only. DirectML detection is gone."""
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            self.logger.info(f"CUDA available: {name} ({total:.1f} GB)")
            return torch.device("cuda")

        self.logger.warning(
            "No CUDA device found. Training will run on CPU and will be very slow. "
            "On Kaggle: Settings -> Accelerator -> GPU T4 x2."
        )
        return torch.device("cpu")

    def load_models_and_components(self):
        """Load models, hooks, adapters and the loss criterion."""
        # GPU CHANGE: the student is kept in float32 and AMP handles the
        # precision. Training master weights directly in fp16 with AdamW is
        # unstable; autocast gives the same speed without that risk.
        teacher_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        student_dtype = torch.float32

        self.student_tokenizer = AutoTokenizer.from_pretrained(
            self.config.STUDENT_MODEL
        )
        if self.student_tokenizer.pad_token is None:
            self.student_tokenizer.pad_token = self.student_tokenizer.eos_token
            self.logger.info("[OK] Set pad_token = eos_token")

        # GPT-2 small and medium share a tokenizer, which is what makes the
        # KL term over logits valid. Different families would need a remap.
        self.logger.info(f"Loading teacher ({self.config.TEACHER_MODEL})...")
        self.teacher_model = AutoModelForCausalLM.from_pretrained(
            self.config.TEACHER_MODEL,
            torch_dtype=teacher_dtype,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        self.logger.info(f"[OK] Teacher loaded and frozen on {self.device}")

        gc.collect()

        self.logger.info(f"Loading student ({self.config.STUDENT_MODEL})...")
        # GPU CHANGE: the student goes to the GPU too. In the original it was
        # pinned to CPU because DirectML cannot run a backward pass.
        self.student_model = AutoModelForCausalLM.from_pretrained(
            self.config.STUDENT_MODEL,
            torch_dtype=student_dtype,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.student_model.train()
        self.logger.info(f"[OK] Student loaded on {self.device}, dtype={student_dtype}")

        self.config.STUDENT_HIDDEN_DIM = self.student_model.config.hidden_size
        self.config.TEACHER_HIDDEN_DIM = self.teacher_model.config.hidden_size
        self.logger.info(
            f"Hidden dims - teacher: {self.config.TEACHER_HIDDEN_DIM}, "
            f"student: {self.config.STUDENT_HIDDEN_DIM}"
        )

        self.logger.info("Setting up feature extraction hooks...")
        s_layers = [pair[0] for pair in self.config.LAYER_ALIGNMENT_PAIRS]
        t_layers = [pair[1] for pair in self.config.LAYER_ALIGNMENT_PAIRS]
        self.student_hook = attach_explicit_hooks(self.student_model, s_layers)
        self.teacher_hook = attach_explicit_hooks(self.teacher_model, t_layers)

        # GPU CHANGE: adapters live on the GPU beside the student.
        self.adapters = nn.ModuleDict(
            {
                f"bridge_s{s}_t{t}": AdvancedMLPAdapter(
                    self.config.STUDENT_HIDDEN_DIM, self.config.TEACHER_HIDDEN_DIM
                )
                for s, t in self.config.LAYER_ALIGNMENT_PAIRS
            }
        ).to(self.device, dtype=student_dtype)
        self.adapters.train()
        n_adapter_params = sum(p.numel() for p in self.adapters.parameters())
        self.logger.info(
            f"[OK] {len(self.config.LAYER_ALIGNMENT_PAIRS)} MLP bridges "
            f"({n_adapter_params / 1e6:.1f}M params) on {self.device}"
        )

        self.criterion = TriFoldDistillationLoss(
            lm_weight=self.config.LM_LOSS_WEIGHT,
            logits_weight=self.config.LOGITS_LOSS_WEIGHT,
            feature_weight=self.config.FEATURE_LOSS_WEIGHT,
            temperature=self.config.TEMPERATURE,
        )
        self.logger.info("[OK] TriFold distillation loss initialised")

    def setup_optimizer(self, num_training_steps: int):
        self.logger.info("Setting up optimizer...")
        param_groups = [
            {
                "params": self.student_model.parameters(),
                "lr": self.config.LEARNING_RATE,
            },
            {
                "params": self.adapters.parameters(),
                "lr": self.config.LEARNING_RATE * 1.5,
            },
        ]
        self.optimizer = optim.AdamW(
            param_groups, weight_decay=self.config.WEIGHT_DECAY
        )
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config.WARMUP_STEPS,
            num_training_steps=max(num_training_steps, 1),
        )
        self.logger.info(f"[OK] Optimizer ready for {num_training_steps} steps")

    def train_epoch(self, train_loader: DataLoader, epoch: int) -> float:
        start_time = time.time()
        self.student_model.train()

        epoch_loss = epoch_lm = epoch_kl = epoch_feat = 0.0
        epoch_layer_losses: Dict[str, float] = {}
        num_batches = 0

        progress_bar = tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{self.config.NUM_EPOCHS}"
        )

        for batch_idx, batch_texts in enumerate(progress_bar):
            # GPU CHANGE: dynamic padding to the longest item in the batch
            # instead of always padding to MAX_SEQ_LENGTH. Most rows are far
            # shorter than 256 tokens, so this alone is a large speed-up.
            enc = self.student_tokenizer(
                list(batch_texts),
                truncation=True,
                max_length=self.config.MAX_SEQ_LENGTH,
                padding="longest",
                return_tensors="pt",
            )

            # GPU CHANGE: one device for both models - no cross-device copies.
            enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}

            self.teacher_hook.activations.clear()
            self.student_hook.activations.clear()

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.use_amp):
                teacher_output = self.teacher_model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                )
            teacher_hidden = dict(self.teacher_hook.activations)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                student_output = self.student_model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                )
                student_hidden = dict(self.student_hook.activations)

                loss_dict = self.criterion(
                    student_logits=student_output.logits,
                    teacher_logits=teacher_output.logits,
                    student_hooked_features=student_hidden,
                    teacher_hooked_features=teacher_hidden,
                    alignment_pairs=self.config.LAYER_ALIGNMENT_PAIRS,
                    adapters=self.adapters,
                    labels=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                )

            total_loss = (
                loss_dict["total_loss"] / self.config.GRADIENT_ACCUMULATION_STEPS
            )

            # GPU CHANGE: scaled backward for mixed precision.
            self.scaler.scale(total_loss).backward()

            epoch_loss += loss_dict["total_loss"].item()
            epoch_lm += loss_dict["lm_loss"]
            epoch_kl += loss_dict["logits_loss"]
            epoch_feat += loss_dict["feature_loss"]
            for k, v in loss_dict.get("layer_losses", {}).items():
                epoch_layer_losses[k] = epoch_layer_losses.get(k, 0.0) + v
            num_batches += 1

            current_lr = self.optimizer.param_groups[0]["lr"]
            self.step_metrics.append(
                {
                    "step": self.global_step + 1,
                    "epoch": epoch + 1,
                    "total_loss": loss_dict["total_loss"].item(),
                    "lm_loss": loss_dict["lm_loss"],
                    "logits_loss": loss_dict["logits_loss"],
                    "feature_loss": loss_dict["feature_loss"],
                    "learning_rate": current_lr,
                }
            )

            if (batch_idx + 1) % self.config.GRADIENT_ACCUMULATION_STEPS == 0:
                # GPU CHANGE: unscale before clipping, then scaler.step().
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(self.student_model.parameters())
                    + list(self.adapters.parameters()),
                    self.config.GRAD_CLIP,
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

                progress_bar.set_postfix(
                    {
                        "loss": f"{loss_dict['total_loss'].item():.3f}",
                        "feat": f"{loss_dict['feature_loss']:.3f}",
                        "kl": f"{loss_dict['logits_loss']:.3f}",
                        "lm": f"{loss_dict['lm_loss']:.3f}",
                    }
                )

                if self.global_step % self.config.SAVE_STEPS == 0:
                    self.save_checkpoint(f"step_{self.global_step}")

        duration = time.time() - start_time
        denom = max(num_batches, 1)
        avg_loss = epoch_loss / denom

        self.train_losses.append(avg_loss)
        self.epoch_metrics.append(
            {
                "epoch": epoch + 1,
                "total_loss": avg_loss,
                "lm_loss": epoch_lm / denom,
                "logits_loss": epoch_kl / denom,
                "feature_loss": epoch_feat / denom,
                "layer_losses": {k: v / denom for k, v in epoch_layer_losses.items()},
                "duration_sec": round(duration, 3),
                "learning_rate": self.optimizer.param_groups[0]["lr"],
            }
        )

        self.logger.info(
            f"Epoch {epoch + 1}/{self.config.NUM_EPOCHS} - avg loss {avg_loss:.4f} "
            f"(LM {epoch_lm / denom:.4f}, KL {epoch_kl / denom:.4f}, "
            f"Feat {epoch_feat / denom:.4f}) | {duration:.1f}s"
        )
        return avg_loss

    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        GPU CHANGE: run the same TriFold loss over the held-out split.

        No gradients, no optimizer step, model in eval mode. This is the number
        that says whether the student is learning or memorising, and it is the
        number early stopping and the promotion gate both read.
        """
        self.student_model.eval()
        totals = {"total": 0.0, "lm": 0.0, "kl": 0.0, "feat": 0.0}
        num_batches = 0

        for batch_texts in tqdm(val_loader, desc="  validation", leave=False):
            enc = self.student_tokenizer(
                list(batch_texts),
                truncation=True,
                max_length=self.config.MAX_SEQ_LENGTH,
                padding="longest",
                return_tensors="pt",
            )
            enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}

            self.teacher_hook.activations.clear()
            self.student_hook.activations.clear()

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                teacher_output = self.teacher_model(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
                )
                teacher_hidden = dict(self.teacher_hook.activations)

                student_output = self.student_model(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
                )
                student_hidden = dict(self.student_hook.activations)

                loss_dict = self.criterion(
                    student_logits=student_output.logits,
                    teacher_logits=teacher_output.logits,
                    student_hooked_features=student_hidden,
                    teacher_hooked_features=teacher_hidden,
                    alignment_pairs=self.config.LAYER_ALIGNMENT_PAIRS,
                    adapters=self.adapters,
                    labels=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                )

            totals["total"] += loss_dict["total_loss"].item()
            totals["lm"] += loss_dict["lm_loss"]
            totals["kl"] += loss_dict["logits_loss"]
            totals["feat"] += loss_dict["feature_loss"]
            num_batches += 1

        self.student_model.train()
        denom = max(num_batches, 1)
        return {
            "val_total_loss": totals["total"] / denom,
            "val_lm_loss": totals["lm"] / denom,
            "val_logits_loss": totals["kl"] / denom,
            "val_feature_loss": totals["feat"] / denom,
            "val_batches": num_batches,
        }

    def save_checkpoint(self, tag: str = ""):
        save_dir = Path(self.config.SAVE_DIR) / f"checkpoint_{tag}"
        save_dir.mkdir(parents=True, exist_ok=True)

        # GPU CHANGE: the student lives on the GPU now, so move a copy to CPU
        # before writing it out.
        self.student_model.save_pretrained(save_dir / "student_model")
        self.student_tokenizer.save_pretrained(save_dir / "student_tokenizer")
        torch.save(
            {k: v.cpu() for k, v in self.adapters.state_dict().items()},
            save_dir / "mlp_adapters.pt",
        )

        state = {
            "global_step": self.global_step,
            "best_loss": self.best_loss,
            "config": self.config.to_dict(),
            "train_losses": self.train_losses,
            "epoch_metrics": self.epoch_metrics,
            "step_metrics": self.step_metrics,
            # GPU CHANGE: validation history travels with every checkpoint.
            "val_losses": self.val_losses,
            "best_val_loss": self.best_val_loss,
            "best_val_epoch": self.best_val_epoch,
            "stopped_early": self.stopped_early,
        }
        with open(save_dir / "training_state.json", "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2, default=str)

        metrics_file = Path(self.config.SAVE_DIR) / "metrics.json"
        with open(metrics_file, "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2, default=str)

        self.logger.info(f"[OK] Checkpoint saved to {save_dir}")

    def train(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None):
        self.logger.info("=" * 70)
        self.logger.info("STARTING KNOWLEDGE DISTILLATION TRAINING")
        self.logger.info("=" * 70)

        num_training_steps = (
            len(train_loader) // self.config.GRADIENT_ACCUMULATION_STEPS
        ) * self.config.NUM_EPOCHS
        self.setup_optimizer(num_training_steps)

        try:
            for epoch in range(self.config.NUM_EPOCHS):
                avg_loss = self.train_epoch(train_loader, epoch)

                if avg_loss < self.best_loss:
                    self.best_loss = avg_loss

                # ----------------------------------------------------------
                # GPU CHANGE: validation drives checkpointing and stopping.
                #
                # The "best" checkpoint is now chosen by VALIDATION loss, not
                # training loss. A checkpoint picked on training loss is just
                # the most-memorised one.
                # ----------------------------------------------------------
                if val_loader is not None and len(val_loader) > 0:
                    val_metrics = self.evaluate(val_loader)
                    val_loss = val_metrics["val_total_loss"]
                    self.val_losses.append(val_loss)
                    self.epoch_metrics[-1].update(val_metrics)

                    gap = val_loss - avg_loss
                    self.logger.info(
                        f"  train {avg_loss:.4f} | val {val_loss:.4f} | gap {gap:+.4f}"
                    )

                    improved = (
                        val_loss
                        < self.best_val_loss - self.config.EARLY_STOPPING_MIN_DELTA
                    )
                    if improved:
                        self.best_val_loss = val_loss
                        self.best_val_epoch = epoch
                        self.epochs_without_improvement = 0
                        self.save_checkpoint(f"best_epoch_{epoch}")
                        self.logger.info(
                            f"[BEST] New best VALIDATION loss: {val_loss:.4f}"
                        )
                    else:
                        self.epochs_without_improvement += 1
                        self.logger.info(
                            f"[WAIT] No validation improvement for "
                            f"{self.epochs_without_improvement}/"
                            f"{self.config.EARLY_STOPPING_PATIENCE} epoch(s)"
                        )
                        if (
                            self.epochs_without_improvement
                            >= self.config.EARLY_STOPPING_PATIENCE
                        ):
                            self.stopped_early = True
                            self.logger.info(
                                f"[STOP] Early stopping at epoch {epoch + 1}. "
                                f"Best was epoch {self.best_val_epoch + 1} "
                                f"(val {self.best_val_loss:.4f})."
                            )
                            break
                else:
                    # No validation split: fall back to training loss.
                    if avg_loss <= self.best_loss:
                        self.save_checkpoint(f"best_epoch_{epoch}")
                        self.logger.info(
                            f"[BEST] New best training loss: {avg_loss:.4f}"
                        )

        except KeyboardInterrupt:
            self.logger.info("Training interrupted by user")
        except Exception as exc:
            self.logger.error(f"Training error: {exc}", exc_info=True)
            raise
        finally:
            self.save_checkpoint("final")
            self.logger.info("=" * 70)
            self.logger.info("TRAINING COMPLETE")
            if self.val_losses:
                self.logger.info(
                    f"Best validation loss {self.best_val_loss:.4f} "
                    f"at epoch {self.best_val_epoch + 1} "
                    f"(early stop: {self.stopped_early})"
                )
            self.logger.info("=" * 70)


# =============================================================================
# MAIN
# =============================================================================


def main():
    parser = argparse.ArgumentParser(description="KDMythos - feature-based KD (CUDA)")
    parser.add_argument("--data", default=None, help="Path to training_data.jsonl")
    parser.add_argument("--out", default=None, help="Output directory for checkpoints")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit the dataset. Omit to use every row.",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=None,
        help="Fraction held out for validation, e.g. 0.05",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Epochs without validation improvement before stopping",
    )
    args = parser.parse_args()

    config = DistillationConfig()
    if args.data:
        config.DATASET_PATH = args.data
    if args.out:
        config.SAVE_DIR = args.out
    if args.epochs:
        config.NUM_EPOCHS = args.epochs
    if args.batch_size:
        config.BATCH_SIZE = args.batch_size
    if args.max_seq_length:
        config.MAX_SEQ_LENGTH = args.max_seq_length
    if args.max_samples:
        config.MAX_TRAIN_SAMPLES = args.max_samples
    if args.val_split is not None:
        config.VALIDATION_SPLIT = args.val_split
    if args.patience is not None:
        config.EARLY_STOPPING_PATIENCE = args.patience

    set_seed(config.SEED)

    trainer = DistillationTrainer(config, logger)
    trainer.load_models_and_components()

    # GPU CHANGE: read once, then split deterministically into train / val.
    all_texts = load_texts(config.DATASET_PATH, config.MAX_TRAIN_SAMPLES)
    train_texts, val_texts = split_train_val(
        all_texts, config.VALIDATION_SPLIT, config.SEED
    )
    logger.info(
        f"Dataset: {len(all_texts)} rows -> "
        f"{len(train_texts)} train / {len(val_texts)} validation "
        f"(split={config.VALIDATION_SPLIT}, seed={config.SEED})"
    )

    train_loader = DataLoader(
        TextDataset(train_texts),
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=(trainer.device.type == "cuda"),
    )

    val_loader = None
    if val_texts:
        val_loader = DataLoader(
            TextDataset(val_texts),
            batch_size=config.EVAL_BATCH_SIZE,
            shuffle=False,
            drop_last=False,
            num_workers=2,
            pin_memory=(trainer.device.type == "cuda"),
        )

        # GPU CHANGE: persist the held-out set so the deployment pipeline's
        # promotion gate evaluates on exactly the data the model never saw.
        Path(config.SAVE_DIR).mkdir(parents=True, exist_ok=True)
        val_path = Path(config.SAVE_DIR) / "validation_set.jsonl"
        with open(val_path, "w", encoding="utf-8") as handle:
            for text in val_texts:
                handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        logger.info(f"[OK] Held-out validation set written to {val_path}")

    logger.info(f"Train batches per epoch: {len(train_loader)}")
    if val_loader:
        logger.info(f"Validation batches: {len(val_loader)}")

    trainer.train(train_loader, val_loader)


if __name__ == "__main__":
    main()
