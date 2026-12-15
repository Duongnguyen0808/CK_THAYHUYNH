import os
import json
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

def test_data_splits_exist_and_valid():
    manifest_path = Path("data/processed/split_manifest.json")
    assert manifest_path.exists(), "split_manifest.json phai ton tai"
    
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)
        
    train_path = Path("data/processed/train.csv")
    val_path = Path("data/processed/validation.csv")
    test_path = Path("data/processed/test.csv")
    
    assert train_path.exists(), "train.csv phai ton tai"
    assert val_path.exists(), "validation.csv phai ton tai"
    assert test_path.exists(), "test.csv phai ton tai"
    
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)
    
    # Check columns
    for df, name in [(df_train, "Train"), (df_val, "Val"), (df_test, "Test")]:
        assert 'sample_id' in df.columns, f"{name} thieu cot sample_id"
        assert 'payload' in df.columns, f"{name} thieu cot payload"
        assert 'label' in df.columns, f"{name} thieu cot label"
        # Check label values
        unique_labels = set(df['label'].unique())
        assert unique_labels.issubset({0, 1}), f"{name} co label khong hop le: {unique_labels}"
        
    # Check counts match manifest
    assert len(df_train) == manifest['counts']['train']
    assert len(df_val) == manifest['counts']['validation']
    assert len(df_test) == manifest['counts']['test']
    assert len(df_train) + len(df_val) + len(df_test) == manifest['counts']['total_input']

def test_zero_leakage_between_splits():
    df_train = pd.read_csv("data/processed/train.csv")
    df_val = pd.read_csv("data/processed/validation.csv")
    df_test = pd.read_csv("data/processed/test.csv")
    
    train_ids = set(df_train['sample_id'])
    val_ids = set(df_val['sample_id'])
    test_ids = set(df_test['sample_id'])
    
    assert len(train_ids.intersection(val_ids)) == 0, "Bi ro ri Sample ID giua Train va Val"
    assert len(train_ids.intersection(test_ids)) == 0, "Bi ro ri Sample ID giua Train va Test"
    assert len(val_ids.intersection(test_ids)) == 0, "Bi ro ri Sample ID giua Val va Test"

def test_classical_model_pipeline_save_and_load(tmp_path):
    from src.classical_models import ClassicalMLPipeline
    
    train_texts = ["SELECT * FROM users WHERE id = 1", "home page welcome", "' OR 1=1 --", "contact us about"]
    train_labels = [1, 0, 1, 0]
    test_texts = ["' UNION SELECT username, password FROM users --", "products catalog"]
    
    pipeline = ClassicalMLPipeline(model_type='naive_bayes', seed=42)
    pipeline.fit(train_texts, train_labels)
    preds, _, _ = pipeline.predict(test_texts)
    
    model_save_path = tmp_path / "nb_test.joblib"
    pipeline.save(model_save_path)
    assert model_save_path.exists()
    
    loaded_pipeline = ClassicalMLPipeline.load(model_save_path)
    loaded_preds, _, _ = loaded_pipeline.predict(test_texts)
    
    np.testing.assert_array_equal(preds, loaded_preds)

def test_cascade_routing_logic():
    from src.cascade_models import CascadedSQLiDetector
    
    detector = CascadedSQLiDetector(seed=42)
    train_texts = np.array(["SELECT * FROM users", "hello world", "' OR '1'='1", "normal search term"] * 20)
    train_labels = np.array([1, 0, 1, 0] * 20)
    test_texts = np.array(["' OR 1=1 --", "just a normal query", "admin' --"])
    test_labels = np.array([1, 0, 1])
    
    results = detector.run_cascade(train_texts, train_labels, test_texts, test_labels, stage2_pipeline=None)
    
    routing = results['routing_info']
    assert routing['total_test_samples'] == len(test_texts)
    assert routing['benign_passed_direct_stage1'] + routing['suspicious_forwarded_to_stage2'] == len(test_texts)
    assert len(results['final_preds']) == len(test_texts)

def test_metrics_and_confusion_matrix_consistency():
    from src.metrics import calculate_all_metrics
    
    y_true = [1, 1, 0, 0, 1, 0, 0, 1]
    y_pred = [1, 0, 0, 0, 1, 1, 0, 1]
    
    metrics = calculate_all_metrics(y_true, y_pred, model_name="TestModel")
    
    # Positive label is 1 (SQLi)
    assert metrics['tp'] == 3
    assert metrics['fn'] == 1
    assert metrics['fp'] == 1
    assert metrics['tn'] == 3
    
    assert metrics['tp'] + metrics['fn'] == 4
    assert metrics['tn'] + metrics['fp'] == 4
    assert metrics['n_samples'] == 8

def test_paper_metrics_file_validity():
    paper_path = Path("artifacts/paper_metrics.csv")
    assert paper_path.exists(), "paper_metrics.csv phai ton tai"
    
    df = pd.read_csv(paper_path)
    required_cols = ['model', 'accuracy', 'precision', 'recall', 'f1', 'inference_ms', 'source_table', 'source_page']
    for col in required_cols:
        assert col in df.columns, f"paper_metrics.csv thieu cot {col}"
    
    assert len(df) >= 5, "Bao gom it nhat 5 mo hinh tu bai bao"
    
    proposed = df[df['model'] == 'Proposed Cascade']
    assert not proposed.empty
    assert proposed['f1'].values[0] == 0.9981
    assert proposed['accuracy'].values[0] == 0.9986

def test_comparison_tables_structure():
    comp_path = Path("artifacts/comparison.csv")
    assert comp_path.exists(), "comparison.csv phai ton tai"
    df = pd.read_csv(comp_path)
    expected_cols = [
        "Model", "Paper Accuracy", "Our Accuracy", "Delta Accuracy",
        "Paper Precision", "Our Precision", "Paper Recall", "Our Recall",
        "Paper F1", "Our F1", "Delta F1", "Paper Latency", "Our Latency"
    ]
    for col in expected_cols:
        assert col in df.columns, f"Bảng comparison thiếu cột {col}"
