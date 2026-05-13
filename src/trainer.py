"""
LDP Prompt-Tuning Trainer
==========================
Implements the training loop for both:
  - Baseline (no privacy)
  - LDP-protected prompt-tuning

The LDP application happens on the SOFT PROMPT gradient only:
  1. Compute full loss.backward()
  2. Extract prompt gradient.
  3. Clip gradient (bounds sensitivity).
  4. Inject LDP noise (Laplace OR Gaussian).
  5. Write noisy gradient back.
  6. Zero all other gradients.
  7. Step optimizer.
"""

import time
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from sklearn.metrics import f1_score, accuracy_score
import numpy as np
from typing import Optional, List

from src.model import SoftPromptModel
from src.ldp_mechanism import (
    LDPConfig, GaussianMechanismLDP, LaplaceMechanism,
    clip_gradient, PrivacyBudgetTracker, PerClientBudgetTracker
)


def evaluate(model: SoftPromptModel,
             loader: DataLoader,
             device: str = "cpu") -> dict:
    """Return accuracy, F1, and avg loss on loader."""
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    n_batches  = 0

    with torch.no_grad():
        for input_ids, attention_mask, labels in loader:
            input_ids      = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels         = labels.to(device)

            out = model(input_ids, attention_mask, labels)
            logits = out["logits"]
            loss   = out["loss"]

            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            total_loss += loss.item()
            n_batches  += 1

    acc = accuracy_score(all_labels, all_preds)
    avg_loss = total_loss / n_batches if n_batches else 0.0
    avg_f1   = f1_score(all_labels, all_preds, average="macro")

    return {
        "accuracy": float(acc),
        "f1":       float(avg_f1),
        "loss":     float(avg_loss),
    }


def train_one_epoch(
    model:          SoftPromptModel,
    train_loader:   DataLoader,
    optimizer:      torch.optim.Optimizer,
    device:         str = "cpu",
    ldp_config:     Optional[LDPConfig] = None,
    budget_tracker: Optional[PrivacyBudgetTracker] = None,
    max_grad_norm:  float = 1.0,
) -> dict:
    """
    Train for one epoch.
    If ldp_config is provided, applies LDP noise to prompt gradients.
    Returns per-epoch stats.
    """
    model.train()
    epoch_loss = 0.0
    n_batches  = 0
    grad_norms = []     # track gradient norm before / after clipping

    # Build mechanism once per epoch
    if ldp_config is not None:
        if ldp_config.mechanism == "gaussian":
            mechanism = GaussianMechanismLDP(ldp_config)
        else:
            mechanism = LaplaceMechanism(ldp_config)
    else:
        mechanism = None

    for input_ids, attention_mask, labels in train_loader:
        input_ids      = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels         = labels.to(device)

        optimizer.zero_grad()

        out  = model(input_ids, attention_mask, labels)
        loss = out["loss"]
        loss.backward()

        # ── Apply LDP to ALL trainable parameter gradients ─────────────────
        # Privacy consistency: noising only the prompt but not the classifier
        # leaks information via the classifier's clean gradients.  We clip
        # and noise every parameter that requires grad (prompt + classifier).
        if mechanism is not None:
            batch_norm = 0.0
            for param in model.parameters():
                if param.requires_grad and param.grad is not None:
                    clipped, raw_norm = clip_gradient(
                        param.grad, ldp_config.clip_norm)
                    batch_norm += raw_norm
                    param.grad.copy_(mechanism.add_noise(clipped))
            grad_norms.append(batch_norm)
        else:
            # Vanilla clipping (no noise) for baseline
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        optimizer.step()

        if budget_tracker is not None:
            budget_tracker.step()

        epoch_loss += loss.item()
        n_batches  += 1

    return {
        "train_loss":         epoch_loss / n_batches if n_batches else 0,
        "mean_grad_norm":     float(np.mean(grad_norms)) if grad_norms else 0,
        "cumulative_epsilon": budget_tracker.current_budget() if budget_tracker else None,
    }


def run_experiment(
    model_name:    str = "distilbert-base-uncased",
    dataset_name:  str = "sst2",
    prompt_length: int = 20,
    num_epochs:    int = 5,
    lr:            float = 5e-3,
    ldp_epsilon:   Optional[float] = None,
    ldp_delta:     float = 1e-5,
    ldp_mechanism: str = "gaussian",
    clip_norm:     float = 1.0,
    device:        str = "cpu",
    seed:          int = 42,
    train_size:    int = 2000,
    val_size:      int = 500,
    checkpoint_dir: Optional[str] = None,
) -> dict:
    """
    Full experiment: train + evaluate + return all metrics.

    Returns a results dict suitable for JSON serialization.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ── Load data ──────────────────────────────────────────────────────────
    from src.data_utils import load_and_tokenize
    train_loader, val_loader, num_classes = load_and_tokenize(
        dataset_name, model_name,
        train_size=train_size, val_size=val_size, seed=seed
    )

    # ── Build model ────────────────────────────────────────────────────────
    model = SoftPromptModel(
        model_name    = model_name,
        num_classes   = num_classes,
        prompt_length = prompt_length,
        hidden_size   = None,
    ).to(device)

    param_info = model.param_summary()

    # ── Build LDP config if needed ─────────────────────────────────────────
    ldp_cfg     = None
    budget_trk  = None
    if ldp_epsilon is not None and ldp_epsilon < float("inf"):
        ldp_cfg = LDPConfig(
            epsilon   = ldp_epsilon,
            delta     = ldp_delta,
            clip_norm = clip_norm,
            mechanism = ldp_mechanism,
        )
        # PerClientBudgetTracker: each client owns an independent budget
        # (n_clients=1 for our single-node experiments; extend for federated).
        # Uses RDP accounting by default — tighter than advanced composition.
        budget_trk = PerClientBudgetTracker(
            ldp_epsilon, ldp_delta, n_clients=1, use_rdp=True)

    # ── Optimizer (only trainable params) ─────────────────────────────────
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr
    )

    # ── Train ──────────────────────────────────────────────────────────────
    epoch_logs: List[dict] = []
    t_start = time.time()

    for epoch in range(1, num_epochs + 1):
        train_stats = train_one_epoch(
            model, train_loader, optimizer, device,
            ldp_config=ldp_cfg, budget_tracker=budget_trk,
            max_grad_norm=clip_norm,
        )
        val_stats = evaluate(model, val_loader, device)

        log = {
            "epoch": epoch,
            **train_stats,
            **{f"val_{k}": v for k, v in val_stats.items()},
        }
        epoch_logs.append(log)
        print(f"  Epoch {epoch}/{num_epochs} | "
              f"loss={train_stats['train_loss']:.4f} | "
              f"val_acc={val_stats['accuracy']:.4f} | "
              f"val_f1={val_stats['f1']:.4f}"
              + (f" | ε={budget_trk.current_budget():.2f}"
                 if budget_trk else ""))

    duration = time.time() - t_start
    best_val = max(epoch_logs, key=lambda x: x["val_accuracy"])

    # ── Optional checkpoint save ───────────────────────────────────────────
    if checkpoint_dir is not None:
        import os
        os.makedirs(checkpoint_dir, exist_ok=True)
        ckpt_name = (
            f"{model_name.replace('/', '_')}"
            f"_eps{ldp_epsilon or 'inf'}_seed{seed}.pt"
        )
        torch.save(
            {
                "model_state": model.state_dict(),
                "epoch_logs":  epoch_logs,
                "config":      {"ldp_epsilon": ldp_epsilon, "seed": seed},
            },
            os.path.join(checkpoint_dir, ckpt_name),
        )

    return {
        "config": {
            "model_name":    model_name,
            "dataset":       dataset_name,
            "prompt_length": prompt_length,
            "num_epochs":    num_epochs,
            "lr":            lr,
            "ldp_epsilon":   ldp_epsilon,
            "ldp_delta":     ldp_delta,
            "ldp_mechanism": ldp_mechanism,
            "clip_norm":     clip_norm,
            "train_size":    train_size,
            "val_size":      val_size,
        },
        "param_info":    param_info,
        "best_val_acc":  best_val["val_accuracy"],
        "best_val_f1":   best_val["val_f1"],
        "final_val_acc": epoch_logs[-1]["val_accuracy"],
        "final_val_f1":  epoch_logs[-1]["val_f1"],
        "duration_sec":  duration,
        "epoch_logs":    epoch_logs,
        "final_epsilon": budget_trk.current_budget() if budget_trk else None,
    }
