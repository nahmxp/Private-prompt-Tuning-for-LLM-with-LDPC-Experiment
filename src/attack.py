"""
Membership Inference Attack Simulation
=======================================
Implements the LOSS-BASED membership inference attack (Yeom et al., 2018).

Intuition:
    Members (training samples) typically have LOWER loss than non-members.
    An attacker with model access guesses membership by thresholding loss.

Metrics:
    - Attack AUC:  area under ROC curve for membership prediction
    - Attack Accuracy: best-threshold accuracy
    - Advantage:   AUC - 0.5  (0 = perfect privacy, 0.5 = no privacy)

Under LDP:
    Because gradient signals are noisy, the model overfits LESS.
    This reduces the train/test loss gap → attack AUC drops toward 0.5.
    This is our empirical privacy validation.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score
from typing import Tuple, Optional


def compute_per_sample_loss(
    model: nn.Module,
    data_loader: DataLoader,
    device: str = "cpu",
    max_samples: int = 500,
) -> np.ndarray:
    """
    Compute cross-entropy loss for each sample.
    Returns array of shape (N,).
    """
    model.eval()
    losses = []
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    n = 0

    with torch.no_grad():
        for input_ids, attention_mask, labels in data_loader:
            if n >= max_samples:
                break
            input_ids      = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels         = labels.to(device)

            out = model(input_ids, attention_mask)
            logits = out["logits"]
            batch_loss = loss_fn(logits, labels)
            losses.extend(batch_loss.cpu().numpy().tolist())
            n += len(labels)

    return np.array(losses[:max_samples])


def run_mia_attack(
    model:        nn.Module,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    device:       str = "cpu",
    max_samples:  int = 400,
) -> dict:
    """
    Loss-based MIA.

    Steps:
      1. Compute per-sample loss on train set (members).
      2. Compute per-sample loss on val set (non-members).
      3. Label: train=1 (member), val=0 (non-member).
      4. Predict membership: lower loss → more likely member.
      5. Evaluate AUC + accuracy.
    """
    train_losses = compute_per_sample_loss(model, train_loader, device, max_samples)
    val_losses   = compute_per_sample_loss(model, val_loader,   device, max_samples)

    n = min(len(train_losses), len(val_losses))
    train_losses = train_losses[:n]
    val_losses   = val_losses[:n]

    labels = np.concatenate([np.ones(n), np.zeros(n)])
    # High loss → non-member, so flip sign for the membership score
    scores = np.concatenate([-train_losses, -val_losses])

    auc = roc_auc_score(labels, scores)

    # Best-threshold accuracy
    thresholds = np.linspace(scores.min(), scores.max(), 200)
    accs = [accuracy_score(labels, (scores >= t).astype(int)) for t in thresholds]
    best_acc = max(accs)

    # Train / val loss gap — diagnostic
    train_loss_mean = train_losses.mean()
    val_loss_mean   = val_losses.mean()

    return {
        "attack_auc":      float(auc),
        "attack_accuracy": float(best_acc),
        "advantage":       float(auc - 0.5),
        "train_loss_mean": float(train_loss_mean),
        "val_loss_mean":   float(val_loss_mean),
        "loss_gap":        float(val_loss_mean - train_loss_mean),
        "n_samples":       n,
    }
