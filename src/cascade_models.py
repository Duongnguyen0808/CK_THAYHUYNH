import os
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from src.metrics import calculate_all_metrics

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

class CascadedSQLiDetector:
    def __init__(
        self,
        pac_threshold: float = -0.3,
        pac_class_weight: dict = {1: 0.999, 0: 0.001},
        seed: int = 42,
        stage2_model_type: str = "ELECTRA"
    ):
        self.pac_threshold = pac_threshold
        self.pac_class_weight = pac_class_weight
        self.seed = seed
        self.stage2_model_type = stage2_model_type
        
        # Stage 1: Char n-gram TF-IDF + Passive-Aggressive Classifier
        self.stage1_vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 3),
            analyzer='char'
        )
        self.stage1_model = PassiveAggressiveClassifier(
            C=1.0,
            max_iter=1000,
            class_weight=self.pac_class_weight,
            random_state=self.seed
        )
        self.stage2_model = None

    def fit_stage1(self, train_texts: list[str] | np.ndarray, train_labels: list[int] | np.ndarray) -> float:
        start_time = time.perf_counter()
        X_train = self.stage1_vectorizer.fit_transform(train_texts)
        self.stage1_model.fit(X_train, train_labels)
        return time.perf_counter() - start_time

    def predict_stage1(self, texts: list[str] | np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        start_time = time.perf_counter()
        X = self.stage1_vectorizer.transform(texts)
        scores = self.stage1_model.decision_function(X)
        preds = (scores > self.pac_threshold).astype(int)
        inf_time = time.perf_counter() - start_time
        return preds, scores, inf_time

    def run_cascade(
        self,
        train_texts: np.ndarray,
        train_labels: np.ndarray,
        test_texts: np.ndarray,
        test_labels: np.ndarray,
        stage2_pipeline = None,
        stage2_name: str = "ELECTRA Transformer"
    ) -> dict:
        total_test_samples = len(test_texts)
        
        # 1. Train Stage 1
        t1_train = self.fit_stage1(train_texts, train_labels)
        
        # 2. Predict Stage 1 on Test Set
        s1_preds, s1_scores, t1_inf = self.predict_stage1(test_texts)
        
        suspicious_indices = np.where(s1_preds == 1)[0]
        benign_indices = np.where(s1_preds == 0)[0]
        
        n_suspicious = len(suspicious_indices)
        n_benign = len(benign_indices)
        routing_pct_to_stage2 = (n_suspicious / total_test_samples) * 100.0 if total_test_samples > 0 else 0.0
        
        # Final predictions array initialized to 0
        final_preds = np.zeros(total_test_samples, dtype=int)
        final_preds[benign_indices] = 0
        
        # Stage 2 evaluation for suspicious requests
        t2_inf = 0.0
        t2_train = 0.0
        
        if n_suspicious > 0 and stage2_pipeline is not None:
            suspicious_texts = test_texts[suspicious_indices]
            # Stage 2 inference only on suspicious samples
            s2_preds, _, t2_inf = stage2_pipeline.predict(suspicious_texts)
            final_preds[suspicious_indices] = s2_preds
        elif n_suspicious > 0 and stage2_pipeline is None:
            final_preds[suspicious_indices] = 1
            
        total_inf_time = t1_inf + t2_inf
        
        # Number of samples corrected by Stage 2 (where Stage 1 flagged as SQLi 1, but Stage 2 corrected to Normal 0)
        corrected_by_stage2 = int(np.sum((s1_preds == 1) & (final_preds == 0)))
        
        # Stage 1 metrics alone
        s1_metrics = calculate_all_metrics(
            y_true=test_labels,
            y_pred=s1_preds,
            y_score=s1_scores,
            training_wall_s=t1_train,
            inference_total_s=t1_inf,
            model_name="PAC_Stage1_RecallOptimized",
            seed=self.seed,
            branch="Branch A (Paper Protocol Stage 1)"
        )
        
        # Cascade metrics
        cascade_metrics = calculate_all_metrics(
            y_true=test_labels,
            y_pred=final_preds,
            y_score=None,
            training_wall_s=t1_train + t2_train,
            inference_total_s=total_inf_time,
            model_name="Proposed_Cascaded_NLP",
            seed=self.seed,
            branch="Branch A (Cascaded Reproduction)"
        )
        
        routing_info = {
            "total_test_samples": total_test_samples,
            "benign_passed_direct_stage1": n_benign,
            "suspicious_forwarded_to_stage2": n_suspicious,
            "stage2_forward_rate_pct": round(routing_pct_to_stage2, 2),
            "stage2_corrected_samples": corrected_by_stage2,
            "stage2_architecture": stage2_name,
            "is_real_electra": ("electra" in stage2_name.lower()),
            "stage1_tp": s1_metrics["tp"],
            "stage1_fp": s1_metrics["fp"],
            "stage1_fn": s1_metrics["fn"],
            "stage1_tn": s1_metrics["tn"],
            "cascade_tp": cascade_metrics["tp"],
            "cascade_fp": cascade_metrics["fp"],
            "cascade_fn": cascade_metrics["fn"],
            "cascade_tn": cascade_metrics["tn"],
            "stage1_inf_ms_per_sample": s1_metrics["inference_ms_per_sample"],
            "cascade_inf_ms_per_sample": cascade_metrics["inference_ms_per_sample"]
        }
        
        return {
            "stage1_metrics": s1_metrics,
            "cascade_metrics": cascade_metrics,
            "routing_info": routing_info,
            "stage1_preds": s1_preds,
            "final_preds": final_preds
        }
