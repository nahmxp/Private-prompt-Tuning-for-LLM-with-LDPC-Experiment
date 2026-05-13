"""
Data Utilities
==============
Load and preprocess SST-2 and AG News datasets.
Returns DataLoaders ready for training.
"""

import torch
from torch.utils.data import DataLoader, TensorDataset, Subset
from transformers import AutoTokenizer
from datasets import load_dataset
from typing import Tuple, Optional
import numpy as np


DATASETS = {
    "sst2": {
        "hf_name":    ("glue", "sst2"),
        "text_col":   "sentence",
        "label_col":  "label",
        "num_classes": 2,
        "train_split": "train",
        "val_split":   "validation",
    },
    "agnews": {
        "hf_name":    ("ag_news", None),
        "text_col":   "text",
        "label_col":  "label",
        "num_classes": 4,
        "train_split": "train",
        "val_split":   "test",
    },
    # Sensitive domain: personal emotional data from tweets.
    # Used to evaluate LDP utility/privacy trade-off on sensitive text.
    "emotion": {
        "hf_name":    ("dair-ai/emotion", None),
        "text_col":   "text",
        "label_col":  "label",
        "num_classes": 6,
        "train_split": "train",
        "val_split":   "validation",
    },
}


def get_tokenizer(model_name: str = "distilbert-base-uncased"):
    return AutoTokenizer.from_pretrained(model_name)


def load_and_tokenize(
    dataset_name: str = "sst2",
    model_name:   str = "distilbert-base-uncased",
    max_length:   int = 128,
    train_size:   Optional[int] = 2000,
    val_size:     Optional[int] = 500,
    seed:         int = 42,
) -> Tuple[DataLoader, DataLoader, int]:
    """
    Returns (train_loader, val_loader, num_classes).
    Subsets are taken for fast experimentation.
    """
    cfg = DATASETS[dataset_name]
    tokenizer = get_tokenizer(model_name)

    if cfg["hf_name"][1]:
        raw = load_dataset(*cfg["hf_name"])
    else:
        raw = load_dataset(cfg["hf_name"][0])

    def tokenize(examples):
        return tokenizer(
            examples[cfg["text_col"]],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    rng = np.random.default_rng(seed)

    def prepare_split(split_name: str, size: Optional[int]):
        split = raw[split_name]
        if size and size < len(split):
            idx = rng.choice(len(split), size=size, replace=False).tolist()
            split = split.select(idx)
        split = split.map(tokenize, batched=True,
                          remove_columns=[cfg["text_col"]])
        split.set_format("torch",
                         columns=["input_ids", "attention_mask", cfg["label_col"]])
        return split

    train_split = prepare_split(cfg["train_split"], train_size)
    val_split   = prepare_split(cfg["val_split"],   val_size)

    def collate(batch):
        input_ids      = torch.stack([b["input_ids"]      for b in batch])
        attention_mask = torch.stack([b["attention_mask"] for b in batch])
        labels         = torch.stack([b[cfg["label_col"]] for b in batch])
        return input_ids, attention_mask, labels

    train_loader = DataLoader(train_split, batch_size=32, shuffle=True,
                              collate_fn=collate)
    val_loader   = DataLoader(val_split,   batch_size=64, shuffle=False,
                              collate_fn=collate)

    return train_loader, val_loader, cfg["num_classes"]
