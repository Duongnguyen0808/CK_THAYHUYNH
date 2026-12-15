import pandas as pd
from pathlib import Path

def create_paper_metrics_csv(output_path: str = "artifacts/paper_metrics.csv") -> pd.DataFrame:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    data = [
        {
            "model": "PassiveAggressive",
            "category": "Classical ML",
            "accuracy": 0.9981,
            "precision": 0.9994,
            "recall": 0.9956,
            "f1": 0.9975,
            "tp": None,
            "tn": None,
            "fp": None,
            "fn": None,
            "inference_ms": 0.0003,
            "training_time": "0.0005 ms/sample",
            "source_page": 9,
            "source_table": "Bảng I",
            "notes": "10-run average, A100 GPU SXM 40GB, char ngram (1-3) TF-IDF"
        },
        {
            "model": "LinearSVC",
            "category": "Classical ML",
            "accuracy": 0.9979,
            "precision": 0.9996,
            "recall": 0.9948,
            "f1": 0.9972,
            "tp": None,
            "tn": None,
            "fp": None,
            "fn": None,
            "inference_ms": 0.0003,
            "training_time": "0.0039 ms/sample",
            "source_page": 9,
            "source_table": "Bảng I",
            "notes": "10-run average, A100 GPU SXM 40GB, char ngram (1-3) TF-IDF"
        },
        {
            "model": "LogisticRegression",
            "category": "Classical ML",
            "accuracy": 0.9951,
            "precision": 0.9986,
            "recall": 0.9881,
            "f1": 0.9933,
            "tp": None,
            "tn": None,
            "fp": None,
            "fn": None,
            "inference_ms": 0.0005,
            "training_time": "0.0031 ms/sample",
            "source_page": 9,
            "source_table": "Bảng I",
            "notes": "10-run average, A100 GPU SXM 40GB, char ngram (1-3) TF-IDF"
        },
        {
            "model": "MultinomialNB",
            "category": "Classical ML",
            "accuracy": 0.9209,
            "precision": 0.8309,
            "recall": 0.9876,
            "f1": 0.9024,
            "tp": None,
            "tn": None,
            "fp": None,
            "fn": None,
            "inference_ms": 0.0005,
            "training_time": "0.0003 ms/sample",
            "source_page": 9,
            "source_table": "Bảng I",
            "notes": "10-run average, A100 GPU SXM 40GB, char ngram (1-3) TF-IDF"
        },
        {
            "model": "ELECTRA",
            "category": "Transformer",
            "accuracy": 0.9984,
            "precision": 0.9979,
            "recall": 0.9978,
            "f1": 0.9978,
            "tp": None,
            "tn": None,
            "fp": None,
            "fn": None,
            "inference_ms": 2.0477,
            "training_time": "68.7000 ms/sample",
            "source_page": 9,
            "source_table": "Bảng III",
            "notes": "Standalone ELECTRA Base discriminator, A100 SXM 40GB"
        },
        {
            "model": "Proposed Cascade",
            "category": "Cascaded Ensemble",
            "accuracy": 0.9986,
            "precision": 0.9996,
            "recall": 0.9966,
            "f1": 0.9981,
            "tp": 2259,
            "tn": 3854,
            "fp": 1,
            "fn": 8,
            "inference_ms": 0.0773,
            "training_time": "68.7000 ms (tổng huấn luyện PAC+ELECTRA theo tác giả)",
            "source_page": 9,
            "source_table": "Bảng II",
            "notes": "PAC (Stage 1, threshold=-0.3, recall ưu tiên) -> ELECTRA (Stage 2). Effective latency Eq.(9)-(14) ước tính ~0.0988 ms tùy attack ratio"
        }
    ]
    
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False, encoding='utf-8')
    return df

if __name__ == "__main__":
    df = create_paper_metrics_csv()
    print("Paper metrics saved to artifacts/paper_metrics.csv")
    print(df)

