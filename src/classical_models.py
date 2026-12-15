import os
import time
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.svm import LinearSVC
from src.metrics import calculate_all_metrics

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

class ClassicalMLPipeline:
    def __init__(self, model_type: str, seed: int = 42, **kwargs):
        self.model_type = model_type
        self.seed = seed
        self.kwargs = kwargs
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 3),
            analyzer='char'
        )
        self.model = self._build_model()
        self.threshold = kwargs.get('threshold', None)

    def _build_model(self):
        if self.model_type == 'naive_bayes':
            return MultinomialNB(alpha=self.kwargs.get('alpha', 1.0))
        elif self.model_type == 'logistic_regression':
            return LogisticRegression(
                C=self.kwargs.get('C', 1.0),
                max_iter=self.kwargs.get('max_iter', 1000),
                random_state=self.seed
            )
        elif self.model_type == 'linear_svc':
            return LinearSVC(
                C=self.kwargs.get('C', 1.0),
                max_iter=self.kwargs.get('max_iter', 2000),
                random_state=self.seed
            )
        elif self.model_type in ['passive_aggressive', 'pac_stage1']:
            class_weight = self.kwargs.get('class_weight', {1: 0.999, 0: 0.001} if self.model_type == 'pac_stage1' else None)
            return PassiveAggressiveClassifier(
                C=self.kwargs.get('C', 1.0),
                max_iter=self.kwargs.get('max_iter', 1000),
                class_weight=class_weight,
                random_state=self.seed
            )
        else:
            raise ValueError(f"Unknown classical model type: {self.model_type}")

    def fit(self, train_texts: list[str] | np.ndarray, train_labels: list[int] | np.ndarray) -> float:
        start_time = time.perf_counter()
        X_train = self.vectorizer.fit_transform(train_texts)
        self.model.fit(X_train, train_labels)
        wall_time = time.perf_counter() - start_time
        return wall_time

    def predict(self, test_texts: list[str] | np.ndarray) -> tuple[np.ndarray, np.ndarray | None, float]:
        start_time = time.perf_counter()
        X_test = self.vectorizer.transform(test_texts)
        
        y_score = None
        if hasattr(self.model, 'decision_function'):
            scores = self.model.decision_function(X_test)
            y_score = scores
            if self.threshold is not None:
                preds = (scores > self.threshold).astype(int)
            else:
                preds = (scores > 0.0).astype(int)
        elif hasattr(self.model, 'predict_proba'):
            probs = self.model.predict_proba(X_test)[:, 1]
            y_score = probs
            if self.threshold is not None:
                preds = (probs > self.threshold).astype(int)
            else:
                preds = (probs > 0.5).astype(int)
        else:
            preds = self.model.predict(X_test)
            
        inf_time = time.perf_counter() - start_time
        return preds, y_score, inf_time

    def save(self, output_path: str | Path):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            'model_type': self.model_type,
            'seed': self.seed,
            'threshold': self.threshold,
            'vectorizer': self.vectorizer,
            'model': self.model
        }
        joblib.dump(bundle, output_path)

    @classmethod
    def load(cls, input_path: str | Path):
        bundle = joblib.load(input_path)
        instance = cls(model_type=bundle['model_type'], seed=bundle['seed'])
        instance.threshold = bundle.get('threshold')
        instance.vectorizer = bundle['vectorizer']
        instance.model = bundle['model']
        return instance

def run_classical_experiment(
    model_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = 42,
    models_dir: str = "models",
    preds_dir: str = "artifacts/predictions",
    branch: str = "Branch B (Student Extension)"
) -> dict:
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    Path(preds_dir).mkdir(parents=True, exist_ok=True)

    kwargs = {}
    threshold = None
    if model_name == 'pac_stage1':
        kwargs['class_weight'] = {1: 0.999, 0: 0.001}
        threshold = -0.3
        kwargs['threshold'] = threshold
        model_type = 'pac_stage1'
    elif model_name == 'passive_aggressive':
        model_type = 'passive_aggressive'
    elif model_name == 'naive_bayes':
        model_type = 'naive_bayes'
    elif model_name == 'logistic_regression':
        model_type = 'logistic_regression'
    elif model_name == 'linear_svc':
        model_type = 'linear_svc'
    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    pipeline = ClassicalMLPipeline(model_type=model_type, seed=seed, **kwargs)
    
    # Train
    train_wall_s = pipeline.fit(train_df['payload'].values, train_df['label'].values)
    
    # Predict
    preds, scores, inf_total_s = pipeline.predict(test_df['payload'].values)
    
    # Save model
    model_file = Path(models_dir) / f"{model_name}_seed_{seed}.joblib"
    pipeline.save(model_file)
    model_size_mb = model_file.stat().st_size / (1024 * 1024)

    # Save predictions
    pred_df = test_df[['sample_id', 'label']].copy()
    pred_df.rename(columns={'label': 'true_label'}, inplace=True)
    pred_df['predicted_label'] = preds
    pred_df['score'] = scores if scores is not None else np.nan
    pred_df['seed'] = seed
    pred_file = Path(preds_dir) / f"{model_name}_test.csv"
    pred_df.to_csv(pred_file, index=False, encoding='utf-8')

    # Metrics
    metrics = calculate_all_metrics(
        y_true=test_df['label'].values,
        y_pred=preds,
        y_score=scores,
        training_wall_s=train_wall_s,
        inference_total_s=inf_total_s,
        model_size_mb=model_size_mb,
        model_name=model_name,
        seed=seed,
        branch=branch
    )
    return metrics

