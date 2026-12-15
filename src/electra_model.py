import os
import time
import warnings
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.metrics import calculate_all_metrics

warnings.filterwarnings("ignore", category=UserWarning)

class ElectraClassifier:
    def __init__(
        self,
        model_name: str = "google/electra-small-discriminator",
        max_length: int = 64,
        seed: int = 42,
        device: str | None = None
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.seed = seed
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(self.device)

    def _prepare_data(self, texts: list[str], labels: list[int] | None = None, batch_size: int = 32):
        enc = self.tokenizer(
            [str(t) for t in texts],
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        if labels is not None:
            ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels, dtype=torch.long))
        else:
            ds = TensorDataset(enc["input_ids"], enc["attention_mask"])
        return DataLoader(ds, batch_size=batch_size, shuffle=(labels is not None))

    def fit(
        self,
        train_texts: list[str],
        train_labels: list[int],
        val_texts: list[str] | None = None,
        val_labels: list[int] | None = None,
        epochs: int = 2,
        lr: float = 3e-4,
        batch_size: int = 32,
        max_train_samples: int = 2000
    ) -> tuple[float, dict]:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # Stratified subsample if training set is large on CPU to maintain reasonable latency
        n_samples = len(train_texts)
        if n_samples > max_train_samples:
            from sklearn.model_selection import train_test_split
            train_texts, _, train_labels, _ = train_test_split(
                train_texts, train_labels,
                train_size=max_train_samples,
                random_state=self.seed,
                stratify=train_labels
            )

        train_loader = self._prepare_data(train_texts, train_labels, batch_size=batch_size)
        val_loader = self._prepare_data(val_texts, val_labels, batch_size=batch_size) if val_texts is not None else None

        # Freeze lower backbone for fast CPU training, tune top layers + classifier head
        for name, param in self.model.electra.named_parameters():
            if "encoder.layer.11" not in name and "encoder.layer.10" not in name:
                param.requires_grad = False

        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr, weight_decay=0.01)
        history = {"train_loss": [], "val_loss": [], "val_accuracy": []}

        start_time = time.perf_counter()
        for epoch in range(epochs):
            self.model.train()
            total_train_loss = 0.0
            for b_ids, b_mask, b_y in train_loader:
                b_ids, b_mask, b_y = b_ids.to(self.device), b_mask.to(self.device), b_y.to(self.device)
                optimizer.zero_grad()
                out = self.model(input_ids=b_ids, attention_mask=b_mask, labels=b_y)
                out.loss.backward()
                optimizer.step()
                total_train_loss += out.loss.item() * len(b_y)

            train_loss = total_train_loss / len(train_texts)
            history["train_loss"].append(round(train_loss, 4))

            if val_loader is not None and val_labels is not None:
                self.model.eval()
                val_loss_total = 0.0
                val_preds = []
                with torch.no_grad():
                    for b_ids, b_mask, b_y in val_loader:
                        b_ids, b_mask, b_y = b_ids.to(self.device), b_mask.to(self.device), b_y.to(self.device)
                        out = self.model(input_ids=b_ids, attention_mask=b_mask, labels=b_y)
                        val_loss_total += out.loss.item() * len(b_y)
                        p = torch.argmax(out.logits, dim=1).cpu().numpy()
                        val_preds.extend(p)
                v_loss = val_loss_total / len(val_labels)
                v_acc = float(np.mean(np.array(val_preds) == np.array(val_labels)))
                history["val_loss"].append(round(v_loss, 4))
                history["val_accuracy"].append(round(v_acc, 4))

        wall_time = time.perf_counter() - start_time
        return wall_time, history

    def predict(self, texts: list[str] | np.ndarray, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray, float]:
        self.model.eval()
        loader = self._prepare_data(list(texts), labels=None, batch_size=batch_size)
        preds = []
        probs = []

        start_time = time.perf_counter()
        with torch.no_grad():
            for b_ids, b_mask in loader:
                b_ids, b_mask = b_ids.to(self.device), b_mask.to(self.device)
                out = self.model(input_ids=b_ids, attention_mask=b_mask)
                p = torch.softmax(out.logits, dim=1)[:, 1].cpu().numpy()
                probs.extend(p)
                preds.extend((p > 0.5).astype(int))

        inf_time = time.perf_counter() - start_time
        return np.array(preds), np.array(probs), inf_time

    def save(self, filepath: str | Path):
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), filepath)

    def load(self, filepath: str | Path):
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
        self.model.eval()

def train_and_evaluate_electra(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = 42,
    epochs: int = 2,
    models_dir: str = "models",
    preds_dir: str = "artifacts/predictions"
) -> tuple[dict, dict, ElectraClassifier]:
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    Path(preds_dir).mkdir(parents=True, exist_ok=True)

    clf = ElectraClassifier(seed=seed)
    train_wall_s, history = clf.fit(
        train_texts=train_df["payload"].tolist(),
        train_labels=train_df["label"].tolist(),
        val_texts=val_df["payload"].tolist(),
        val_labels=val_df["label"].tolist(),
        epochs=epochs
    )

    preds, probs, inf_time = clf.predict(test_df["payload"].tolist())

    model_path = Path(models_dir) / f"electra_seed_{seed}.pt"
    clf.save(model_path)
    model_size_mb = model_path.stat().st_size / (1024 * 1024)

    # Save predictions
    pred_df = test_df[["sample_id", "label"]].copy()
    pred_df.rename(columns={"label": "true_label"}, inplace=True)
    pred_df["predicted_label"] = preds
    pred_df["score"] = probs
    pred_df["seed"] = seed
    pred_df.to_csv(Path(preds_dir) / f"electra_test.csv", index=False, encoding="utf-8")

    metrics = calculate_all_metrics(
        y_true=test_df["label"].values,
        y_pred=preds,
        y_score=probs,
        training_wall_s=train_wall_s,
        inference_total_s=inf_time,
        model_size_mb=model_size_mb,
        model_name="ELECTRA",
        seed=seed,
        branch="Branch A (Standalone Transformer)"
    )
    return metrics, history, clf
