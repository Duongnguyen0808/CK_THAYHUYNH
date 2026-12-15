import sys
import time
import json
import joblib
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from src.deep_models import CharTokenizer, TextCNN, BiLSTM
from src.three_stage_cascade import SETextCNN, MinGRUClassifier, ModernRoPETransformer
from src.rubric_models_eval import TorchBinaryTrainer

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def run_step5_external_dataset_evaluation(
    ext_csv_path: str = "data/external_dataset/external_sqli_disjoint.csv",
    models_dir: str = "models/rigorous",
    artifacts_dir: str = "artifacts"
) -> dict:
    """Zero-shot Cross-Dataset Evaluation using LOCKED Validation thresholds from SQLiV3 (1:15:09)."""
    mp = Path(models_dir)
    ap = Path(artifacts_dir)
    plots_p = ap / "plots"
    plots_p.mkdir(parents=True, exist_ok=True)

    df_ext = pd.read_csv(ext_csv_path)
    ext_x = df_ext["payload"].astype(str).values
    ext_y = df_ext["label"].astype(int).values
    n_ext = len(ext_y)

    with open(mp / "locked_cascade_config.json", "r", encoding="utf-8") as f:
        cfg_data = json.load(f)
    locked_thrs = cfg_data["locked_thresholds"]
    c3_cfg = cfg_data["cascade_config"]

    vec_char = joblib.load(mp / "tfidf_char14.joblib")
    X_ext = vec_char.transform(ext_x)

    char_tok = CharTokenizer.load(mp / "char_tokenizer.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)

    ext_rows = []

    def eval_ext(name: str, probs: np.ndarray, wall_s: float):
        thr = float(locked_thrs[name])
        preds = (probs >= thr).astype(int)
        row = {
            "model": name,
            "locked_threshold_from_sqliv3_val": thr,
            "ext_acc": round(float(accuracy_score(ext_y, preds)), 4),
            "ext_f1": round(float(f1_score(ext_y, preds, zero_division=0)), 4),
            "ext_precision": round(float(precision_score(ext_y, preds, zero_division=0)), 4),
            "ext_recall": round(float(recall_score(ext_y, preds, zero_division=0)), 4),
            "ext_auroc": round(float(roc_auc_score(ext_y, probs)), 4),
            "ext_auprc": round(float(average_precision_score(ext_y, probs)), 4),
            "ext_latency_ms": round(float(wall_s * 1000.0 / n_ext), 4)
        }
        ext_rows.append(row)
        print(
            f"  [EXT] {name:<25} | ExtAcc={row['ext_acc']:.4f} | ExtF1={row['ext_f1']:.4f} | "
            f"AUROC={row['ext_auroc']:.4f} | AUPRC={row['ext_auprc']:.4f} | LockedThr={thr:.3f}",
            flush=True
        )
        return probs

    print(f"\n=== BƯỚC 5: KIỂM CHỨNG CHÉO TRÊN TẬP DỮ LIỆU ĐỘC LẬP THỨ 2 ({n_ext:,} MẪU, 0% TRÙNG SQLiV3) ===")

    # Run PyTorch models FIRST before loading LightGBM (avoids Windows OpenMP conflict)
    def load_torch_runner(cls_fn, pt_name: str):
        m = cls_fn()
        m.load_state_dict(torch.load(mp / pt_name, map_location=device))
        return TorchBinaryTrainer(m, char_tok)

    tr_tcnn = load_torch_runner(lambda: TextCNN(vocab_size=char_tok.vocab_size), "TextCNN.pt")
    p_tcnn, w_tcnn = tr_tcnn.predict_proba(ext_x, batch_size=256)
    eval_ext("TextCNN_CNN", p_tcnn, w_tcnn)

    tr_lstm = load_torch_runner(lambda: BiLSTM(vocab_size=char_tok.vocab_size), "BiLSTM_Imbalanced.pt")
    p_lstm, w_lstm = tr_lstm.predict_proba(ext_x, batch_size=256)
    eval_ext("BiLSTM_Imbalanced", p_lstm, w_lstm)

    tr_se = load_torch_runner(lambda: SETextCNN(vocab_size=char_tok.vocab_size), "SE_TextCNN.pt")
    p_se, w_se = tr_se.predict_proba(ext_x, batch_size=256)
    eval_ext("SE_TextCNN", p_se, w_se)

    tr_mgru = load_torch_runner(lambda: MinGRUClassifier(vocab_size=char_tok.vocab_size), "MinGRU_2024.pt")
    p_mgru, w_mgru = tr_mgru.predict_proba(ext_x, batch_size=256)
    eval_ext("MinGRU_2024", p_mgru, w_mgru)

    tr_rope = load_torch_runner(lambda: ModernRoPETransformer(vocab_size=char_tok.vocab_size, dim=64, depth=2, n_heads=4), "ModernBERT_RoPE_2024.pt")
    p_rope, w_rope = tr_rope.predict_proba(ext_x, batch_size=256)
    eval_ext("ModernBERT_RoPE_2024", p_rope, w_rope)

    # 1. Logistic Regression
    clf_lr = joblib.load(mp / "LogisticRegression.joblib")
    t0 = time.perf_counter()
    p_lr = clf_lr.predict_proba(X_ext)[:, 1]
    eval_ext("Logistic_Regression", p_lr, time.perf_counter() - t0)

    # 2. Passive-Aggressive
    pac_bundle = joblib.load(mp / "PassiveAggressive_Cal.joblib")
    t0 = time.perf_counter()
    p_pac = pac_bundle["clf"].predict_proba(pac_bundle["vec"].transform(ext_x))[:, 1]
    eval_ext("Passive_Aggressive", p_pac, time.perf_counter() - t0)

    # 4. Modified-Huber Linear
    clf_mh = joblib.load(mp / "Modified_Huber_Linear.joblib")
    t0 = time.perf_counter()
    p_mh = clf_mh.predict_proba(X_ext)[:, 1]
    t_mh = time.perf_counter() - t0
    eval_ext("Modified_Huber_Linear", p_mh, t_mh)

    # Proposed 3-Stage Cascade on External Dataset using LOCKED config from SQLiV3 Validation
    s1_low, s1_high = float(c3_cfg["s1_low"]), float(c3_cfg["s1_high"])
    w1, w2 = float(c3_cfg["w1"]), float(c3_cfg["w2"])
    s2_low, s2_high = float(c3_cfg["s2_low"]), float(c3_cfg["s2_high"])

    t0_s1 = time.perf_counter()
    s1_ext = clf_mh.predict_proba(vec_char.transform(ext_x))[:, 1]
    t_s1 = time.perf_counter() - t0_s1

    final_ext_scores = s1_ext.copy()
    amb1 = (s1_ext > s1_low) & (s1_ext < s1_high)
    idx2 = np.where(amb1)[0]

    t_s2, t_s3 = 0.0, 0.0
    idx3 = np.array([], dtype=int)
    if len(idx2) > 0:
        s2_sub, t_s2 = tr_se.predict_proba(ext_x[idx2], batch_size=256)
        p12 = w1 * s1_ext[idx2] + w2 * s2_sub
        final_ext_scores[idx2] = p12

        amb2 = (p12 > s2_low) & (p12 < s2_high)
        idx3 = idx2[amb2]
        if len(idx3) > 0:
            s3_sub, t_s3 = tr_rope.predict_proba(ext_x[idx3], batch_size=256)
            final_ext_scores[idx3] = (
                0.50 * s1_ext[idx3]
                + 0.30 * s2_sub[amb2]
                + 0.20 * s3_sub
            )

    eval_ext("Proposed_3Stage_Cascade", final_ext_scores, t_s1 + t_s2 + t_s3)

    # 3. LightGBM loaded LAST after all PyTorch passes complete
    lgb_bundle = joblib.load(mp / "LightGBM_GBDT.joblib")
    lgb_bundle["clf"].set_params(n_jobs=1)
    t0 = time.perf_counter()
    p_lgb = lgb_bundle["clf"].predict_proba(lgb_bundle["vec"].transform(ext_x))[:, 1]
    eval_ext("LightGBM_GBDT", p_lgb, time.perf_counter() - t0)

    df_out = pd.DataFrame(ext_rows).sort_values(["ext_auprc", "ext_f1"], ascending=False).reset_index(drop=True)
    df_out.to_csv(ap / "external_dataset_results.csv", index=False, encoding="utf-8")

    # Plot 5: Cross-Dataset Generalization Bar Chart (1:15:09)
    fig, ax = plt.subplots(figsize=(11.8, 5.6), dpi=300)
    x = np.arange(len(df_out))
    w = 0.27

    b1 = ax.bar(x - w, df_out["ext_acc"] * 100, w, label="External Accuracy (%)", color="#3B82F6", edgecolor="#1E3A8A")
    b2 = ax.bar(x, df_out["ext_auroc"] * 100, w, label="External AUROC (%)", color="#10B981", edgecolor="#065F46")
    b3 = ax.bar(x + w, df_out["ext_auprc"] * 100, w, label="External AUPRC (%)", color="#F59E0B", edgecolor="#78350F")

    ax.set_xticks(x)
    ax.set_xticklabels(df_out["model"], rotation=22, ha="right", fontsize=9.2, fontweight="bold")
    y_floor = max(45.0, float(min(df_out["ext_auprc"].min(), df_out["ext_acc"].min()) * 100.0) - 6.0)
    ax.set_ylim(y_floor, 102.5)
    ax.set_ylabel("Điểm đánh giá trên tập ngoài (%)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"KIỂM CHỨNG CHÉO TRÊN BỘ DỮ LIỆU SQLi THỨ 2 ({n_ext:,} MẪU)",
        fontsize=11.5, fontweight="bold", pad=12
    )
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=9.5)

    for b in b3:
        h = b.get_height()
        ax.annotate(f"{h:.1f}%", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#78350F")

    plt.tight_layout()
    plot_path = plots_p / "rubric_05_external_dataset_eval.png"
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)

    ext_summary = {
        "dataset_source": "HuggingFace Independent SQLi Corpus (firdhokk/autotrain-data-sql-injection — Disjoint Filtered)",
        "total_samples": n_ext,
        "normal_samples": int(np.sum(ext_y == 0)),
        "sqli_samples": int(np.sum(ext_y == 1)),
        "sqli_ratio_pct": round(float(np.mean(ext_y) * 100.0), 2),
        "overlap_with_sqliv3_payload_pct": 0.0,
        "overlap_with_sqliv3_cluster_pct": 0.0,
        "cascade3_routing_external": {
            "s1_resolved_pct": round((n_ext - len(idx2)) / n_ext * 100.0, 2),
            "s2_resolved_pct": round((len(idx2) - len(idx3)) / n_ext * 100.0, 2),
            "s3_forwarded_pct": round(len(idx3) / n_ext * 100.0, 2)
        },
        "results": df_out.to_dict(orient="records"),
        "plot_path": str(plot_path)
    }
    with open(ap / "external_dataset_report.json", "w", encoding="utf-8") as f:
        json.dump(ext_summary, f, indent=2, ensure_ascii=False)

    return ext_summary


if __name__ == "__main__":
    res = run_step5_external_dataset_evaluation()
    print("STEP 5 DONE! Top external model:", res["results"][0])
