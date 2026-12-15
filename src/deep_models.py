import os
import time
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from src.metrics import calculate_all_metrics

class CharTokenizer:
    def __init__(self, max_len: int = 256):
        self.max_len = max_len
        self.char2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2char = {0: "<PAD>", 1: "<UNK>"}

    def fit(self, texts: list[str]):
        unique_chars = sorted(list(set("".join(str(t) for t in texts))))
        for c in unique_chars:
            if c not in self.char2idx:
                idx = len(self.char2idx)
                self.char2idx[c] = idx
                self.idx2char[idx] = c

    def encode(self, text: str) -> list[int]:
        chars = [self.char2idx.get(c, 1) for c in str(text)[:self.max_len]]
        if len(chars) < self.max_len:
            chars = chars + [0] * (self.max_len - len(chars))
        return chars

    @property
    def vocab_size(self) -> int:
        return len(self.char2idx)

    def save(self, filepath: str | Path):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump({"char2idx": self.char2idx, "max_len": self.max_len}, f, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: str | Path):
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        tok = cls(max_len=data['max_len'])
        tok.char2idx = data['char2idx']
        tok.idx2char = {v: k for k, v in data['char2idx'].items()}
        return tok

class SQLiDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int] | None, tokenizer: CharTokenizer):
        self.texts = list(texts)
        self.labels = list(labels) if labels is not None else None
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        x = torch.tensor(self.tokenizer.encode(self.texts[idx]), dtype=torch.long)
        if self.labels is not None:
            y = torch.tensor(self.labels[idx], dtype=torch.float32)
            return x, y
        return x

class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64, num_filters: int = 64, filter_sizes: list[int] = [2, 3, 4, 5], dropout: float = 0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=fs)
            for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(len(filter_sizes) * num_filters, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # x: [batch_size, seq_len]
        emb = self.embedding(x).transpose(1, 2)  # [batch_size, embed_dim, seq_len]
        pooled_outputs = []
        for conv in self.convs:
            c = torch.relu(conv(emb))  # [batch_size, num_filters, seq_len - fs + 1]
            p = torch.max(c, dim=2)[0]  # Global max pooling: [batch_size, num_filters]
            pooled_outputs.append(p)
        h = torch.cat(pooled_outputs, dim=1)  # [batch_size, len(filter_sizes) * num_filters]
        h = self.dropout(h)
        h = self.relu(self.fc1(h))
        logits = self.fc2(h).squeeze(1)
        return logits

class BiLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden_dim: int = 64, dropout: float = 0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=1, bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        emb = self.embedding(x)
        out, _ = self.lstm(emb)  # [batch_size, seq_len, hidden_dim * 2]
        pooled = torch.max(out, dim=1)[0]
        h = self.dropout(pooled)
        h = self.relu(self.fc1(h))
        logits = self.fc2(h).squeeze(1)
        return logits

class CNN_BiLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64, num_filters: int = 64, kernel_size: int = 3, hidden_dim: int = 64, dropout: float = 0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, num_filters, kernel_size=kernel_size, padding=kernel_size // 2)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(num_filters, hidden_dim, num_layers=1, bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)  # [batch_size, embed_dim, seq_len]
        conv_out = self.pool(self.relu(self.conv(emb))).transpose(1, 2)  # [batch_size, seq_len // 2, num_filters]
        out, _ = self.lstm(conv_out)
        pooled = torch.max(out, dim=1)[0]
        h = self.dropout(pooled)
        h = self.relu(self.fc1(h))
        logits = self.fc2(h).squeeze(1)
        return logits

def train_and_evaluate_textcnn(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = 42,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 1e-3,
    models_dir: str = "models",
    preds_dir: str = "artifacts/predictions",
    plots_dir: str = "artifacts/plots"
) -> tuple[dict, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    Path(preds_dir).mkdir(parents=True, exist_ok=True)
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    tokenizer = CharTokenizer(max_len=256)
    tokenizer.fit(train_df['payload'].values)
    tok_path = Path(models_dir) / f"textcnn_tokenizer_seed_{seed}.json"
    tokenizer.save(tok_path)
    
    train_dataset = SQLiDataset(train_df['payload'].values, train_df['label'].values, tokenizer)
    val_dataset = SQLiDataset(val_df['payload'].values, val_df['label'].values, tokenizer)
    test_dataset = SQLiDataset(test_df['payload'].values, test_df['label'].values, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    model = TextCNN(vocab_size=tokenizer.vocab_size).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_f1": []
    }
    
    best_val_f1 = -1.0
    best_model_path = Path(models_dir) / f"textcnn_seed_{seed}.pt"
    
    start_train_time = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total_train_loss = 0.0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * len(y_b)
        train_loss = total_train_loss / len(train_dataset)
        
        # Validation
        model.eval()
        total_val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for x_b, y_b in val_loader:
                x_b, y_b = x_b.to(device), y_b.to(device)
                logits = model(x_b)
                loss = criterion(logits, y_b)
                total_val_loss += loss.item() * len(y_b)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).int().cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(y_b.int().cpu().numpy())
                
        val_loss = total_val_loss / len(val_dataset)
        val_acc = np.mean(np.array(val_preds) == np.array(val_targets))
        from sklearn.metrics import f1_score
        val_f1 = f1_score(val_targets, val_preds, zero_division=0)
        
        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_accuracy"].append(round(float(val_acc), 4))
        history["val_f1"].append(round(float(val_f1), 4))
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            
    train_wall_s = time.perf_counter() - start_train_time
    
    # Load best model for testing
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()
    
    start_test_time = time.perf_counter()
    test_scores = []
    test_preds = []
    with torch.no_grad():
        for x_b, _ in test_loader:
            x_b = x_b.to(device)
            logits = model(x_b)
            probs = torch.sigmoid(logits).cpu().numpy()
            test_scores.extend(probs)
            test_preds.extend((probs > 0.5).astype(int))
    inf_total_s = time.perf_counter() - start_test_time
    
    model_size_mb = best_model_path.stat().st_size / (1024 * 1024)
    
    # Save predictions
    pred_df = test_df[['sample_id', 'label']].copy()
    pred_df.rename(columns={'label': 'true_label'}, inplace=True)
    pred_df['predicted_label'] = test_preds
    pred_df['score'] = test_scores
    pred_df['seed'] = seed
    pred_file = Path(preds_dir) / "textcnn_test.csv"
    pred_df.to_csv(pred_file, index=False, encoding='utf-8')
    
    metrics = calculate_all_metrics(
        y_true=test_df['label'].values,
        y_pred=test_preds,
        y_score=test_scores,
        training_wall_s=train_wall_s,
        inference_total_s=inf_total_s,
        model_size_mb=model_size_mb,
        model_name="TextCNN",
        seed=seed,
        branch="Branch B (Student Extension)"
    )
    
    return metrics, history

def train_and_evaluate_bilstm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = 42,
    epochs: int = 3,
    batch_size: int = 128,
    lr: float = 1e-3,
    models_dir: str = "models",
    preds_dir: str = "artifacts/predictions",
    plots_dir: str = "artifacts/plots"
) -> tuple[dict, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    Path(preds_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    tokenizer = CharTokenizer(max_len=160)
    tokenizer.fit(train_df['payload'].values)
    tok_path = Path(models_dir) / f"bilstm_tokenizer_seed_{seed}.json"
    tokenizer.save(tok_path)
    
    train_dataset = SQLiDataset(train_df['payload'].values, train_df['label'].values, tokenizer)
    val_dataset = SQLiDataset(val_df['payload'].values, val_df['label'].values, tokenizer)
    test_dataset = SQLiDataset(test_df['payload'].values, test_df['label'].values, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    model = BiLSTM(vocab_size=tokenizer.vocab_size).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    history = {"train_loss": [], "val_loss": [], "val_accuracy": [], "val_f1": []}
    best_val_f1 = -1.0
    best_model_path = Path(models_dir) / f"bilstm_seed_{seed}.pt"
    
    start_train_time = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total_train_loss = 0.0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * len(y_b)
        train_loss = total_train_loss / len(train_dataset)
        
        model.eval()
        total_val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for x_b, y_b in val_loader:
                x_b, y_b = x_b.to(device), y_b.to(device)
                logits = model(x_b)
                loss = criterion(logits, y_b)
                total_val_loss += loss.item() * len(y_b)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).int().cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(y_b.int().cpu().numpy())
        val_loss = total_val_loss / len(val_dataset)
        val_acc = np.mean(np.array(val_preds) == np.array(val_targets))
        from sklearn.metrics import f1_score
        val_f1 = f1_score(val_targets, val_preds, zero_division=0)
        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_accuracy"].append(round(float(val_acc), 4))
        history["val_f1"].append(round(float(val_f1), 4))
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            
    train_wall_s = time.perf_counter() - start_train_time
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()
    
    start_test_time = time.perf_counter()
    test_scores, test_preds = [], []
    with torch.no_grad():
        for x_b, _ in test_loader:
            x_b = x_b.to(device)
            logits = model(x_b)
            probs = torch.sigmoid(logits).cpu().numpy()
            test_scores.extend(probs)
            test_preds.extend((probs > 0.5).astype(int))
    inf_total_s = time.perf_counter() - start_test_time
    model_size_mb = best_model_path.stat().st_size / (1024 * 1024)
    
    pred_df = test_df[['sample_id', 'label']].copy()
    pred_df.rename(columns={'label': 'true_label'}, inplace=True)
    pred_df['predicted_label'] = test_preds
    pred_df['score'] = test_scores
    pred_df['seed'] = seed
    pred_df.to_csv(Path(preds_dir) / "bilstm_test.csv", index=False, encoding='utf-8')
    
    metrics = calculate_all_metrics(
        y_true=test_df['label'].values,
        y_pred=test_preds,
        y_score=test_scores,
        training_wall_s=train_wall_s,
        inference_total_s=inf_total_s,
        model_size_mb=model_size_mb,
        model_name="BiLSTM",
        seed=seed,
        branch="Branch B (Student Extension)"
    )
    return metrics, history

def train_and_evaluate_cnn_bilstm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = 42,
    epochs: int = 3,
    batch_size: int = 128,
    lr: float = 1e-3,
    models_dir: str = "models",
    preds_dir: str = "artifacts/predictions",
    plots_dir: str = "artifacts/plots"
) -> tuple[dict, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    Path(preds_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    tokenizer = CharTokenizer(max_len=160)
    tokenizer.fit(train_df['payload'].values)
    tok_path = Path(models_dir) / f"cnn_bilstm_tokenizer_seed_{seed}.json"
    tokenizer.save(tok_path)
    
    train_dataset = SQLiDataset(train_df['payload'].values, train_df['label'].values, tokenizer)
    val_dataset = SQLiDataset(val_df['payload'].values, val_df['label'].values, tokenizer)
    test_dataset = SQLiDataset(test_df['payload'].values, test_df['label'].values, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    model = CNN_BiLSTM(vocab_size=tokenizer.vocab_size).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    history = {"train_loss": [], "val_loss": [], "val_accuracy": [], "val_f1": []}
    best_val_f1 = -1.0
    best_model_path = Path(models_dir) / f"cnn_bilstm_seed_{seed}.pt"
    
    start_train_time = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total_train_loss = 0.0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * len(y_b)
        train_loss = total_train_loss / len(train_dataset)
        
        model.eval()
        total_val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for x_b, y_b in val_loader:
                x_b, y_b = x_b.to(device), y_b.to(device)
                logits = model(x_b)
                loss = criterion(logits, y_b)
                total_val_loss += loss.item() * len(y_b)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).int().cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(y_b.int().cpu().numpy())
        val_loss = total_val_loss / len(val_dataset)
        val_acc = np.mean(np.array(val_preds) == np.array(val_targets))
        from sklearn.metrics import f1_score
        val_f1 = f1_score(val_targets, val_preds, zero_division=0)
        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_accuracy"].append(round(float(val_acc), 4))
        history["val_f1"].append(round(float(val_f1), 4))
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            
    train_wall_s = time.perf_counter() - start_train_time
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()
    
    start_test_time = time.perf_counter()
    test_scores, test_preds = [], []
    with torch.no_grad():
        for x_b, _ in test_loader:
            x_b = x_b.to(device)
            logits = model(x_b)
            probs = torch.sigmoid(logits).cpu().numpy()
            test_scores.extend(probs)
            test_preds.extend((probs > 0.5).astype(int))
    inf_total_s = time.perf_counter() - start_test_time
    model_size_mb = best_model_path.stat().st_size / (1024 * 1024)
    
    pred_df = test_df[['sample_id', 'label']].copy()
    pred_df.rename(columns={'label': 'true_label'}, inplace=True)
    pred_df['predicted_label'] = test_preds
    pred_df['score'] = test_scores
    pred_df['seed'] = seed
    pred_df.to_csv(Path(preds_dir) / "cnn_bilstm_test.csv", index=False, encoding='utf-8')
    
    metrics = calculate_all_metrics(
        y_true=test_df['label'].values,
        y_pred=test_preds,
        y_score=test_scores,
        training_wall_s=train_wall_s,
        inference_total_s=inf_total_s,
        model_size_mb=model_size_mb,
        model_name="CNN-BiLSTM",
        seed=seed,
        branch="Branch B (Student Extension)"
    )
    return metrics, history

