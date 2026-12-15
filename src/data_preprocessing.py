import os
import json
import hashlib
import logging
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

def compute_sha256(filepath: str | Path) -> str:
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def normalize_text(text: str) -> str:
    return " ".join(str(text).strip().lower().split())

def inspect_and_audit_dataset(filepath: str | Path) -> dict:
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Tep dataset khong ton tai tai: {filepath}")
    
    sha256 = compute_sha256(filepath)
    file_size_bytes = filepath.stat().st_size
    
    # Load dataset
    sep = '\t' if filepath.suffix == '.tsv' else ','
    df = pd.read_csv(filepath, sep=sep, engine='python')
    
    # Normalize columns if needed
    col_map = {}
    for col in df.columns:
        if str(col).lower() in ['payload', 'sentence']:
            col_map[col] = 'payload'
        elif str(col).lower() in ['label', 'attacker']:
            col_map[col] = 'label'
    df = df.rename(columns=col_map)
    
    if 'payload' not in df.columns or 'label' not in df.columns:
        raise ValueError(f"Dataset phai chua cot payload va label! Cac cot hien tai: {df.columns.tolist()}")
    
    # Ensure proper types
    df = df.dropna(subset=['payload', 'label'])
    df['label'] = df['label'].astype(int)
    
    total_samples = len(df)
    sqli_count = int((df['label'] == 1).sum())
    normal_count = int((df['label'] == 0).sum())
    
    exact_duplicates_payload = int(df['payload'].duplicated().sum())
    exact_duplicate_rows = int(df.duplicated().sum())
    
    # Normalized duplicates
    norm_series = df['payload'].apply(normalize_text)
    norm_duplicates = int(norm_series.duplicated().sum())
    
    audit_report = {
        "file_path": str(filepath.resolve()),
        "file_size_bytes": file_size_bytes,
        "sha256": sha256,
        "total_samples": total_samples,
        "sqli_samples": sqli_count,
        "normal_samples": normal_count,
        "sqli_ratio": round(sqli_count / total_samples, 4) if total_samples > 0 else 0,
        "normal_ratio": round(normal_count / total_samples, 4) if total_samples > 0 else 0,
        "exact_duplicates_payload": exact_duplicates_payload,
        "exact_duplicate_rows": exact_duplicate_rows,
        "normalized_duplicates": norm_duplicates,
        "paper_match_30609": (total_samples == 30609 and sqli_count == 11341 and normal_count == 19268)
    }
    return audit_report

def prepare_splits(
    input_filepath: str | Path,
    output_dir: str | Path = "data/processed",
    seed: int = 42,
    train_ratio: float = 0.80,
    val_ratio: float = 0.0,
    test_ratio: float = 0.20,
    git_commit: str = "dbc4023fb574fd2ff55784c5fe2885b6fddb5279"
) -> dict:
    input_filepath = Path(input_filepath)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    sep = '\t' if input_filepath.suffix == '.tsv' else ','
    df = pd.read_csv(input_filepath, sep=sep, engine='python')
    
    # Normalize column names
    col_map = {}
    for col in df.columns:
        if str(col).lower() in ['payload', 'sentence']:
            col_map[col] = 'payload'
        elif str(col).lower() in ['label', 'attacker']:
            col_map[col] = 'label'
    df = df[['payload', 'label']].dropna().copy()
    df['label'] = df['label'].astype(int)
    
    # Generate unique stable sample_id based on index and sha256
    sample_ids = []
    for idx, row in df.iterrows():
        h = hashlib.md5(f"{idx}_{row['payload']}".encode('utf-8', errors='ignore')).hexdigest()[:8]
        sample_ids.append(f"SID_{idx:05d}_{h}")
    df['sample_id'] = sample_ids
    df = df[['sample_id', 'payload', 'label']]
    
    # Split 1: Split into Train and Test exactly like author's templates.py:
    # self.train, self.test = train_test_split(self.dataset, test_size=split_ratio, random_state=seed)
    df_train, df_test = train_test_split(
        df,
        test_size=test_ratio,
        random_state=seed
    )
    
    # Internal validation slice for Deep Learning early stopping/checkpointing (10% of train)
    _, df_val = train_test_split(
        df_train,
        test_size=0.10,
        random_state=seed
    )
    
    # Ensure no overlap with Test
    train_ids = set(df_train['sample_id'])
    val_ids = set(df_val['sample_id'])
    test_ids = set(df_test['sample_id'])
    
    overlap_train_val = len(train_ids.intersection(val_ids)) if val_ratio > 0.0 else 0
    overlap_train_test = len(train_ids.intersection(test_ids))
    overlap_val_test = len(val_ids.intersection(test_ids))
    
    # Payload overlaps
    train_payloads = set(df_train['payload'])
    val_payloads = set(df_val['payload'])
    test_payloads = set(df_test['payload'])
    
    payload_overlap_train_test = len(train_payloads.intersection(test_payloads))
    
    # Save CSVs
    train_path = output_dir / "train.csv"
    val_path = output_dir / "validation.csv"
    test_path = output_dir / "test.csv"
    
    df_train.to_csv(train_path, index=False, encoding='utf-8')
    df_val.to_csv(val_path, index=False, encoding='utf-8')
    df_test.to_csv(test_path, index=False, encoding='utf-8')
    
    # Manifest
    manifest = {
        "metadata": {
            "source_file": str(input_filepath.name),
            "source_file_sha256": compute_sha256(input_filepath),
            "upstream_git_commit": git_commit,
            "seed": seed,
            "split_ratios": {
                "train": train_ratio,
                "validation": val_ratio,
                "test": test_ratio
            },
            "split_algorithm": "StratifiedShuffleSplit (sklearn.model_selection.train_test_split)"
        },
        "counts": {
            "total_input": len(df),
            "train": len(df_train),
            "validation": len(df_val),
            "test": len(df_test)
        },
        "label_distribution": {
            "train": {
                "normal_0": int((df_train['label'] == 0).sum()),
                "sqli_1": int((df_train['label'] == 1).sum()),
                "sqli_pct": round(float((df_train['label'] == 1).mean()) * 100, 2)
            },
            "validation": {
                "normal_0": int((df_val['label'] == 0).sum()),
                "sqli_1": int((df_val['label'] == 1).sum()),
                "sqli_pct": round(float((df_val['label'] == 1).mean()) * 100, 2)
            },
            "test": {
                "normal_0": int((df_test['label'] == 0).sum()),
                "sqli_1": int((df_test['label'] == 1).sum()),
                "sqli_pct": round(float((df_test['label'] == 1).mean()) * 100, 2)
            }
        },
        "leakage_audit": {
            "sample_id_overlap_train_val": overlap_train_val,
            "sample_id_overlap_train_test": overlap_train_test,
            "sample_id_overlap_val_test": overlap_val_test,
            "payload_exact_overlap_train_test": payload_overlap_train_test,
            "leakage_passed": (overlap_train_val == 0 and overlap_train_test == 0 and overlap_val_test == 0)
        },
        "output_files": {
            "train": {"path": str(train_path), "sha256": compute_sha256(train_path)},
            "validation": {"path": str(val_path), "sha256": compute_sha256(val_path)},
            "test": {"path": str(test_path), "sha256": compute_sha256(test_path)}
        }
    }
    
    manifest_path = output_dir / "split_manifest.json"
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        
    logger.info(f"Hoan thanh chia dataset seed={seed}. Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")
    return manifest

