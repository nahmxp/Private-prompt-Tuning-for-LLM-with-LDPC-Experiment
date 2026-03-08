"""
Soft Prompt Model
=================
Wraps a frozen HuggingFace encoder model with trainable soft prompt tokens.

Architecture:
    [Soft Prompt Embeddings (k × d)]  ||  [Input Token Embeddings]
                            ↓
                     Frozen LLM layers
                            ↓
                    Classification Head

Only the soft prompt matrix (k × d) + classifier head train.
Everything else is frozen — this is what makes LDP practical.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from typing import Optional


class SoftPromptModel(nn.Module):
    """
    Frozen encoder + learnable soft prompt prefix + linear classifier.

    Args:
        model_name:    HuggingFace model identifier
        num_classes:   Number of output classes
        prompt_length: k — number of soft prompt tokens
        hidden_size:   d — embedding dimension (auto-detected if None)
    """

    def __init__(self,
                 model_name: str = "distilbert-base-uncased",
                 num_classes: int = 2,
                 prompt_length: int = 20,
                 hidden_size: Optional[int] = None):
        super().__init__()

        self.prompt_length = prompt_length
        self.num_classes   = num_classes
        self.model_name    = model_name

        # ── Load and freeze base model ───────────────────────────────────────
        self.encoder = AutoModel.from_pretrained(model_name)
        for param in self.encoder.parameters():
            param.requires_grad = False

        # ── Detect hidden size ───────────────────────────────────────────────
        self.hidden_size = hidden_size or self.encoder.config.hidden_size

        # ── Soft prompt: the ONLY trainable part of the encoder input ────────
        # Initialise near the embedding manifold (not random noise)
        self.soft_prompt = nn.Parameter(
            torch.empty(prompt_length, self.hidden_size)
        )
        nn.init.normal_(self.soft_prompt, std=0.02)

        # ── Classification head ──────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(self.hidden_size, num_classes)
        )

        # ── Embedding layer reference (for prepending) ───────────────────────
        # Works for both BERT-style and DistilBERT
        self._embed = self.encoder.get_input_embeddings()

    # ─────────────────────────────────────────────────────────────────────────

    def forward(self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                labels: Optional[torch.Tensor] = None):
        """
        Forward pass with soft prompt prepended to input.

        Returns dict with 'logits' and optionally 'loss'.
        """
        batch_size = input_ids.size(0)

        # Token embeddings for the actual input
        token_embeds = self._embed(input_ids)   # (B, seq_len, d)

        # Expand soft prompt for entire batch: (B, k, d)
        prompt = self.soft_prompt.unsqueeze(0).expand(batch_size, -1, -1)

        # Concatenate: [prompt | token_embeddings] → (B, k+seq_len, d)
        full_embeds = torch.cat([prompt, token_embeds], dim=1)

        # Extend attention mask for the prepended prompt tokens
        prompt_mask = torch.ones(
            batch_size, self.prompt_length,
            device=attention_mask.device,
            dtype=attention_mask.dtype
        )
        full_mask = torch.cat([prompt_mask, attention_mask], dim=1)

        # Run encoder (inputs_embeds, no input_ids)
        outputs = self.encoder(
            inputs_embeds=full_embeds,
            attention_mask=full_mask
        )

        # CLS token representation (first real token is now at index k)
        # For DistilBERT: outputs.last_hidden_state[:, k, :]
        # For BERT: outputs.last_hidden_state[:, k, :]
        cls_repr = outputs.last_hidden_state[:, self.prompt_length, :]

        logits = self.classifier(cls_repr)   # (B, num_classes)

        result = {"logits": logits}
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            result["loss"] = loss_fn(logits, labels)

        return result

    # ─────────────────────────────────────────────────────────────────────────

    def trainable_params(self) -> int:
        """Count only trainable parameters (soft prompt + classifier)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_params(self) -> int:
        """Count all parameters in the model."""
        return sum(p.numel() for p in self.parameters())

    def prompt_param_count(self) -> int:
        return self.soft_prompt.numel()

    def param_summary(self) -> dict:
        return {
            "model_name":       self.model_name,
            "prompt_length":    self.prompt_length,
            "hidden_size":      self.hidden_size,
            "prompt_params":    self.prompt_param_count(),
            "classifier_params": sum(p.numel() for p in self.classifier.parameters()),
            "trainable_params": self.trainable_params(),
            "frozen_params":    self.total_params() - self.trainable_params(),
            "total_params":     self.total_params(),
            "trainable_pct":    100 * self.trainable_params() / self.total_params(),
        }

    def get_prompt_gradient(self) -> Optional[torch.Tensor]:
        """Return the current gradient on the soft prompt (for LDP application)."""
        if self.soft_prompt.grad is not None:
            return self.soft_prompt.grad.clone()
        return None

    def set_prompt_gradient(self, new_grad: torch.Tensor):
        """Replace the soft prompt gradient with LDP-perturbed version."""
        if self.soft_prompt.grad is not None:
            self.soft_prompt.grad.copy_(new_grad)
