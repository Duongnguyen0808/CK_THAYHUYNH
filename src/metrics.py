import os
import platform
import psutil
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)
from sklearn.preprocessing import MinMaxScaler

def get_system_hardware_info() -> dict:
    cpu_info = platform.processor()
    ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    os_name = f"{platform.system()} {platform.release()}"
    python_ver = platform.python_version()
    
    gpu_available = False
    gpu_name = "None (CPU only)"
    try:
        import torch
        if torch.cuda.is_available():
            gpu_available = True
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    return {
        "os": os_name,
        "python_version": python_ver,
        "cpu": cpu_info,
        "ram_gb": ram_gb,
        "gpu_available": gpu_available,
        "gpu_name": gpu_name
    }

def calculate_all_metrics(
    y_true: np.ndarray | list,
    y_pred: np.ndarray | list,
    y_score: np.ndarray | list | None = None,
    training_wall_s: float = 0.0,
    inference_total_s: float = 0.0,
    model_size_mb: float = 0.0,
    model_name: str = "Unknown",
    seed: int = 42,
    branch: str = "Branch B (Student Extension)"
) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n_samples = len(y_true)
    
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    
    roc_auc = None
    if y_score is not None:
        try:
            roc_auc = float(roc_auc_score(y_true, y_score))
        except Exception:
            roc_auc = None
            
    inf_ms_per_sample = float((inference_total_s * 1000.0) / n_samples) if n_samples > 0 else 0.0
    throughput = float(n_samples / inference_total_s) if inference_total_s > 0 else 0.0
    
    hw_info = get_system_hardware_info()
    
    return {
        "model": model_name,
        "branch": branch,
        "seed": seed,
        "n_samples": n_samples,
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "f1_macro": round(f1_macro, 6),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "false_positive_rate": round(fpr, 6),
        "false_negative_rate": round(fnr, 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "training_wall_s": round(training_wall_s, 4),
        "inference_total_s": round(inference_total_s, 6),
        "inference_ms_per_sample": round(inf_ms_per_sample, 6),
        "throughput_payload_per_s": round(throughput, 2),
        "model_size_mb": round(model_size_mb, 4),
        "hardware": hw_info["gpu_name"] if hw_info["gpu_available"] else f"CPU: {hw_info['cpu']} ({hw_info['ram_gb']}GB RAM)"
    }

def compute_f1_efficiency(metrics_df: pd.DataFrame, alphas: list[float] = [1.0, 0.98]) -> pd.DataFrame:
    df = metrics_df.copy()
    if 'inference_ms_per_sample' not in df.columns or 'f1' not in df.columns:
        return df
        
    scaler = MinMaxScaler()
    # In the paper: x_scaled = min_max_scaler.fit_transform(1.0000 - pred_time)
    inverted_latency = (1.0 - df['inference_ms_per_sample'].values).reshape(-1, 1)
    df['inference_scaled'] = scaler.fit_transform(inverted_latency)
    
    for alpha in alphas:
        col_name = f"fe_alpha_{str(alpha).replace('.', '')}"
        df[col_name] = alpha * df['f1'] + (1.0 - alpha) * df['inference_scaled']
        df[col_name] = df[col_name].round(6)
        
    return df

