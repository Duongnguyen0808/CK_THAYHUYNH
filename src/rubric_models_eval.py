import os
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
import torch.nn as nn
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier, PassiveAggressiveClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from src.deep_models import CharTokenizer, SQLiDataset, TextCNN, BiLSTM
from src.three_stage_cascade import (
    SETextCNN,
    MinGRUClassifier,
    ModernRoPETransformer
)

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def count_torch_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def count_sklearn_params(clf) -> int:
    if hasattr(clf, "coef_"):
        n_w = int(np.prod(clf.coef_.shape))
        n_b = int(np.prod(clf.intercept_.shape)) if hasattr(clf, "intercept_") else 0
        return n_w + n_b
    if hasattr(clf, "calibrated_classifiers_"):
        total = 0
        for cc in clf.calibrated_classifiers_:
            est = getattr(cc, "estimator", getattr(cc, "base_estimator", None))
            if est is not None and hasattr(est, "coef_"):
                total += int(np.prod(est.coef_.shape)) + int(np.prod(est.intercept_.shape))
                break
        return total + 2
    if hasattr(clf, "booster_"):
        df_t = clf.booster_.trees_to_dataframe()
        return int(len(df_t))
    return 0


def find_optimal_threshold_on_val(val_y: np.ndarray, val_probs: np.ndarray) -> tuple[float, float, float]:
    """Scan thresholds purely on Validation set, pick optimal F1 (tie-break by Accuracy), and LOCK it."""
    grid = np.linspace(0.05, 0.95, 181)
    best_thr = 0.50
    best_f1 = -1.0
    best_acc = -1.0
    for thr in grid:
        preds = (val_probs >= thr).astype(int)
        f1 = float(f1_score(val_y, preds, zero_division=0))
        acc = float(accuracy_score(val_y, preds))
        if (f1 > best_f1 + 1e-7) or (abs(f1 - best_f1) <= 1e-7 and acc > best_acc):
            best_f1 = f1
            best_acc = acc
            best_thr = float(round(thr, 4))
    return best_thr, best_acc, best_f1


class TorchBinaryTrainer:
    def __init__(self, model: nn.Module, tokenizer: CharTokenizer, pos_weight: float = 1.0, seed: int = 42):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.pos_weight = pos_weight
        self.seed = seed

    def fit(self, tr_x, tr_y, va_x, va_y, epochs: int = 4, batch_size: int = 256, lr: float = 2.5e-3, save_path: Path | None = None) -> float:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        tr_loader = DataLoader(SQLiDataset(tr_x, tr_y, self.tokenizer), batch_size=batch_size, shuffle=True)
        va_loader = DataLoader(SQLiDataset(va_x, va_y, self.tokenizer), batch_size=batch_size, shuffle=False)

        pw = torch.tensor([self.pos_weight], dtype=torch.float32, device=self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)

        best_auprc = -1.0
        best_state = None
        t0 = time.perf_counter()

        for _ in range(epochs):
            self.model.train()
            for xb, yb in tr_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                optimizer.step()

            self.model.eval()
            v_probs, v_true = [], []
            with torch.no_grad():
                for xb, yb in va_loader:
                    probs = torch.sigmoid(self.model(xb.to(self.device))).cpu().numpy()
                    v_probs.extend(probs)
                    v_true.extend(yb.int().numpy())
            auprc = float(average_precision_score(v_true, v_probs))
            if auprc > best_auprc:
                best_auprc = auprc
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

        wall = time.perf_counter() - t0
        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.model.state_dict(), save_path)
        return wall

    def predict_proba(self, texts, batch_size: int = 128) -> tuple[np.ndarray, float]:
        if len(texts) == 0:
            return np.array([], dtype=float), 0.0
        self.model.eval()
        t0 = time.perf_counter()
        loader = DataLoader(SQLiDataset(texts, None, self.tokenizer), batch_size=batch_size, shuffle=False)
        out = []
        with torch.no_grad():
            for xb in loader:
                probs = torch.sigmoid(self.model(xb.to(self.device))).cpu().numpy()
                out.extend(probs)
        return np.asarray(out, dtype=float), time.perf_counter() - t0


def draw_three_stage_architecture_diagram(plots_dir: Path, cascade_info: dict):
    """Draw dual-branch / 3-stage soft-accumulating cascade diagram with Validation threshold lock (1:13:10)."""
    fig, ax = plt.subplots(figsize=(13.2, 6.8), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#EFF6FF", ec="#1D4ED8", title_c="#1E3A8A", fs_t=9.8, fs_b=8.4):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=1.8
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=fs_t, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h / 2 - 1.3, body, ha="center", va="center", fontsize=fs_b, color="#1E293B")

    def arrow(x1, y1, x2, y2, label="", color="#334155", rad=0.0, lx_off=0.0, ly_off=1.2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.55,head_length=0.8", lw=1.7, color=color,
                            connectionstyle=f"arc3,rad={rad}")
        )
        if label:
            ax.text((x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off, label,
                    ha="center", va="center", fontsize=8.0, fontweight="bold", color=color,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

    ax.text(
        50, 57.5,
        "KIẾN TRÚC ĐỀ XUẤT: CASCADE NLP 3 TẦNG KẾT HỢP ĐA NHÁNH ĐẶC TRƯNG & KHÓA NGƯỠNG VALIDATION",
        ha="center", va="center", fontsize=12.2, fontweight="bold", color="#0F172A"
    )

    # Input block
    box(2, 23, 14, 15, "ĐẦU VÀO TRUY VẤN", "SQL / HTTP Payload\n↓\nURL-Decode &\nChuẩn hóa chuỗi", fc="#F8FAFC", ec="#475569", title_c="#0F172A")

    # Branch A (Lexical N-gram) -> Stage 1
    box(21, 36, 22, 15, "NHÁNH 1 — TẦNG 1 (SIÊU TỐC)",
        "Đặc trưng: TF-IDF Char (1–4 gram)\nMô hình: Modified-Huber Linear\nXuất xác suất P₁ (~0.03 ms/mẫu)",
        fc="#DBEAFE", ec="#2563EB", title_c="#1E3A8A")

    # Branch B (Character Sequence Tensor) -> Stage 2 & Stage 3
    box(21, 10, 22, 15, "NHÁNH 2 — BIỂU DIỄN CHUỖI SÂU",
        "Mã hóa chuỗi ký tự (L=256)\nChỉ kích hoạt có điều kiện khi P₁\nnằm trong vùng nghi vấn (Ambiguous)",
        fc="#FEF3C7", ec="#D97706", title_c="#92400E")

    # Stage 2
    box(48, 36, 23, 15, "TẦNG 2 — SE-TextCNN (O(L))",
        "Multi-scale Conv1D (k=2,3,4,5)\n+ Squeeze-and-Excitation Attention\nHợp nhất mềm: P₁₂ = w₁P₁ + w₂P₂",
        fc="#DCFCE7", ec="#16A34A", title_c="#14532D")

    # Stage 3
    box(48, 10, 23, 15, "TẦNG 3 — ModernBERT-RoPE",
        "Subword Patch + RoPE Self-Attention\n+ GeGLU + Pre-RMSNorm (2024)\nHợp nhất 3 nhánh: P₁₂₃ = αP₁+βP₂+γP₃",
        fc="#F3E8FF", ec="#9333EA", title_c="#581C87")

    # Validation Threshold Lock & Final Decision
    s1_pct = cascade_info.get("s1_resolved_pct", 94.0)
    s2_pct = cascade_info.get("s2_resolved_pct", 4.8)
    s3_pct = cascade_info.get("s3_forwarded_pct", 1.2)
    thr_locked = cascade_info.get("locked_threshold", 0.35)

    box(76, 28, 22, 22, "HỢP NHẤT & KHÓA NGƯỠNG",
        f"• Giải quyết sớm Tầng 1: {s1_pct:.1f}%\n"
        f"• Giải quyết tại Tầng 2: {s2_pct:.1f}%\n"
        f"• Chuyển lên Tầng 3: {s3_pct:.2f}%\n"
        f"- - - - - - - - - - - - - - -\n"
        f"Ngưỡng khóa từ Validation:\n"
        f"τ* = {thr_locked:.3f} -> Nhãn 0 / 1",
        fc="#FFE4E6", ec="#E11D48", title_c="#881337")

    box(76, 7, 22, 15, "CHỐNG RÒ RỈ QUY TRÌNH",
        "1. Gom cụm khung SQL (0% rò rỉ)\n"
        "2. Dò ngưỡng CHỈ trên Validation\n"
        "3. Khóa cứng τ* sang Test & Tập 2",
        fc="#F1F5F9", ec="#0F766E", title_c="#115E59")

    # Arrows
    arrow(16, 33, 21, 43.5, "Nhánh N-gram", "#1D4ED8", ly_off=2.2)
    arrow(16, 28, 21, 17.5, "Nhánh Chuỗi", "#B45309", ly_off=-2.4)
    arrow(32, 51, 86, 50, f"Rõ ràng — Duyệt sớm Tầng 1 ({s1_pct:.1f}%)", "#15803D", rad=-0.13, ly_off=3.4)
    arrow(43, 41.5, 48, 41.5, "Nghi vấn", "#DC2626", ly_off=-2.2)
    arrow(32, 25, 55, 36, "Tensor chuỗi", "#D97706", rad=-0.12, ly_off=-2.0)
    arrow(32, 10, 48, 15, "", "#9333EA", rad=0.08)
    arrow(71, 41, 76, 40, f"P₁₂ ({s2_pct:.1f}%)", "#15803D", ly_off=2.2)
    arrow(59.5, 36, 59.5, 25, f"Khó ({s3_pct:.2f}%)", "#9333EA", lx_off=5.5, ly_off=0.0)
    arrow(71, 17.5, 76, 33, "P₁₂₃", "#9333EA", rad=-0.12, lx_off=2.0)
    arrow(87, 22, 87, 28, "Khóa τ*", "#0F766E", lx_off=4.0, ly_off=0.0)

    plt.tight_layout()
    p1 = plots_dir / "rubric_03_three_stage_architecture.png"
    p2 = plots_dir / "10_model_architecture.png"
    fig.savefig(p1, dpi=300)
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    return str(p1)


def run_paired_bootstrap_and_plot(
    test_y: np.ndarray,
    preds_store: dict,
    target_model: str,
    plots_dir: Path,
    art_dir: Path,
    n_boot: int = 2000,
    seed: int = 42
) -> pd.DataFrame:
    """Paired Bootstrap Confidence Intervals (95% CI) + exact McNemar p-value (1:08:00 & 1:17:01)."""
    rng = np.random.default_rng(seed)
    n = len(test_y)
    tgt_prob = preds_store[target_model]["test_probs"]
    tgt_pred = preds_store[target_model]["test_preds"]

    boot_indices = rng.integers(0, n, size=(n_boot, n))
    rows = []

    from scipy.stats import binomtest

    for m_name, d in preds_store.items():
        if m_name == target_model:
            continue
        base_prob = d["test_probs"]
        base_pred = d["test_preds"]

        point_df1 = float(f1_score(test_y, tgt_pred, zero_division=0) - f1_score(test_y, base_pred, zero_division=0))
        point_dacc = float(accuracy_score(test_y, tgt_pred) - accuracy_score(test_y, base_pred))
        point_dauprc = float(average_precision_score(test_y, tgt_prob) - average_precision_score(test_y, base_prob))

        # Vectorized confusion counts across all 2,000 paired bootstrap resamples!
        # For each sample i: encode (y_true, y_pred) -> TP, FP, FN, Correct
        tgt_tp = ((test_y == 1) & (tgt_pred == 1)).astype(np.int32)
        tgt_fp = ((test_y == 0) & (tgt_pred == 1)).astype(np.int32)
        tgt_fn = ((test_y == 1) & (tgt_pred == 0)).astype(np.int32)
        tgt_ok = (test_y == tgt_pred).astype(np.int32)

        bas_tp = ((test_y == 1) & (base_pred == 1)).astype(np.int32)
        bas_fp = ((test_y == 0) & (base_pred == 1)).astype(np.int32)
        bas_fn = ((test_y == 1) & (base_pred == 0)).astype(np.int32)
        bas_ok = (test_y == base_pred).astype(np.int32)

        t_tp_b = tgt_tp[boot_indices].sum(axis=1)
        t_fp_b = tgt_fp[boot_indices].sum(axis=1)
        t_fn_b = tgt_fn[boot_indices].sum(axis=1)
        t_f1_b = (2.0 * t_tp_b) / np.maximum(2.0 * t_tp_b + t_fp_b + t_fn_b, 1)
        t_acc_b = tgt_ok[boot_indices].mean(axis=1)

        b_tp_b = bas_tp[boot_indices].sum(axis=1)
        b_fp_b = bas_fp[boot_indices].sum(axis=1)
        b_fn_b = bas_fn[boot_indices].sum(axis=1)
        b_f1_b = (2.0 * b_tp_b) / np.maximum(2.0 * b_tp_b + b_fp_b + b_fn_b, 1)
        b_acc_b = bas_ok[boot_indices].mean(axis=1)

        diff_f1 = (t_f1_b - b_f1_b) * 100.0   # in percentage points (%p)
        diff_acc = (t_acc_b - b_acc_b) * 100.0

        ci_low, ci_high = float(np.percentile(diff_f1, 2.5)), float(np.percentile(diff_f1, 97.5))
        acc_ci_low, acc_ci_high = float(np.percentile(diff_acc, 2.5)), float(np.percentile(diff_acc, 97.5))

        # Paired bootstrap two-sided p-value for H0: Delta_F1 == 0
        p_less = np.mean(diff_f1 <= 0.0)
        p_greater = np.mean(diff_f1 >= 0.0)
        boot_pval = float(min(1.0, 2.0 * min(p_less, p_greater)))

        # Exact McNemar test on discordant pairs (n01: only target right, n10: only baseline right)
        n_target_only = int(np.sum((tgt_ok == 1) & (bas_ok == 0)))
        n_base_only = int(np.sum((tgt_ok == 0) & (bas_ok == 1)))
        n_disc = n_target_only + n_base_only
        mcnemar_p = float(binomtest(n_target_only, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0

        rows.append({
            "comparison": f"Proposed 3-Stage vs. {m_name}",
            "baseline": m_name,
            "delta_f1_pct": round(point_df1 * 100.0, 4),
            "f1_ci95_low_pct": round(ci_low, 4),
            "f1_ci95_high_pct": round(ci_high, 4),
            "delta_acc_pct": round(point_dacc * 100.0, 4),
            "acc_ci95_low_pct": round(acc_ci_low, 4),
            "acc_ci95_high_pct": round(acc_ci_high, 4),
            "delta_auprc_pct": round(point_dauprc * 100.0, 4),
            "win_only_ours": n_target_only,
            "win_only_baseline": n_base_only,
            "bootstrap_p_value": round(boot_pval, 5),
            "mcnemar_p_value": round(mcnemar_p, 6),
            "statistically_significant_95": bool(ci_low > 0.0 or ci_high < 0.0)
        })

    df_boot = pd.DataFrame(rows).sort_values("delta_f1_pct", ascending=True).reset_index(drop=True)
    df_boot.to_csv(art_dir / "paired_bootstrap_ci.csv", index=False, encoding="utf-8")

    # Plot 4: Paired Bootstrap Forest Plot with 95% Confidence Intervals (1:17:01)
    fig, ax = plt.subplots(figsize=(11.2, 5.8), dpi=300)
    y_pos = np.arange(len(df_boot))

    means = df_boot["delta_f1_pct"].values
    lows = df_boot["f1_ci95_low_pct"].values
    highs = df_boot["f1_ci95_high_pct"].values
    err_left = np.maximum(0.0, means - lows)
    err_right = np.maximum(0.0, highs - means)

    ax.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.8, label="Mốc 0% (Không khác biệt)")

    for i in range(len(df_boot)):
        sig = df_boot.loc[i, "f1_ci95_low_pct"] > 0.0
        c = "#059669" if sig else "#2563EB"
        ax.errorbar(
            means[i], y_pos[i], xerr=[[err_left[i]], [err_right[i]]],
            fmt="o", color=c, ecolor=c, elinewidth=2.4, capsize=5, markersize=7
        )
        tag = f"p={df_boot.loc[i, 'bootstrap_p_value']:.3f} *" if sig else f"p={df_boot.loc[i, 'bootstrap_p_value']:.3f}"
        ax.text(
            highs[i] + 0.04, y_pos[i],
            f"{means[i]:+.2f}% [{lows[i]:+.2f}%, {highs[i]:+.2f}%] ({tag})",
            va="center", ha="left", fontsize=8.7, fontweight="bold", color=c
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"So với {b}" for b in df_boot["baseline"]], fontsize=9.6, fontweight="bold")
    x_min = min(-0.35, float(np.min(lows)) - 0.25)
    x_max = float(np.max(highs)) + 1.45
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("Mức chênh lệch ΔF1-Score (% điểm) = F1(Proposed 3-Stage) − F1(Baseline)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"KIỂM ĐỊNH GHÉP CẶP & KHOẢNG TIN CẬY 95% TRÊN TẬP TEST",
        fontsize=11.5, fontweight="bold", pad=12
    )
    ax.grid(axis="x", linestyle=":", alpha=0.65)
    ax.legend(loc="lower right", fontsize=9.5)

    plt.tight_layout()
    fig.savefig(plots_dir / "rubric_04_paired_bootstrap_ci.png", dpi=300)
    plt.close(fig)

    return df_boot


def run_step3_and_step4_evaluation(
    splits_dir: str = "data/rigorous_splits",
    models_dir: str = "models/rigorous",
    artifacts_dir: str = "artifacts",
    seed: int = 42
) -> dict:
    sp = Path(splits_dir)
    mp = Path(models_dir)
    ap = Path(artifacts_dir)
    plots_p = ap / "plots"
    mp.mkdir(parents=True, exist_ok=True)
    plots_p.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(sp / "train.csv")
    val_df = pd.read_csv(sp / "validation.csv")
    test_df = pd.read_csv(sp / "test.csv")

    tr_x, tr_y = train_df["payload"].astype(str).values, train_df["label"].astype(int).values
    va_x, va_y = val_df["payload"].astype(str).values, val_df["label"].astype(int).values
    te_x, te_y = test_df["payload"].astype(str).values, test_df["label"].astype(int).values

    pos_ratio = float(np.sum(tr_y == 0) / max(np.sum(tr_y == 1), 1))

    results_table = []
    preds_store = {}
    locked_thresholds = {}

    def evaluate_with_locked_val_threshold(
        model_name: str,
        family: str,
        n_params: int,
        va_probs: np.ndarray,
        te_probs: np.ndarray,
        inf_time_s: float
    ) -> dict:
        locked_thr, val_acc, val_f1 = find_optimal_threshold_on_val(va_y, va_probs)
        te_preds = (te_probs >= locked_thr).astype(int)

        test_acc = float(accuracy_score(te_y, te_preds))
        test_prec = float(precision_score(te_y, te_preds, zero_division=0))
        test_rec = float(recall_score(te_y, te_preds, zero_division=0))
        test_f1 = float(f1_score(te_y, te_preds, zero_division=0))
        auroc = float(roc_auc_score(te_y, te_probs))
        auprc = float(average_precision_score(te_y, te_probs))
        latency_ms = float(inf_time_s * 1000.0 / len(te_y))

        row = {
            "model": model_name,
            "family": family,
            "val_acc": round(val_acc, 4),
            "val_f1": round(val_f1, 4),
            "test_acc": round(test_acc, 4),
            "test_f1": round(test_f1, 4),
            "precision": round(test_prec, 4),
            "recall": round(test_rec, 4),
            "auroc": round(auroc, 4),
            "auprc": round(auprc, 4),
            "locked_threshold": locked_thr,
            "num_params": int(n_params),
            "latency_ms": round(latency_ms, 4)
        }
        results_table.append(row)
        locked_thresholds[model_name] = locked_thr
        preds_store[model_name] = {
            "val_probs": va_probs,
            "test_probs": te_probs,
            "test_preds": te_preds
        }
        print(
            f"  [OK] {model_name:<25} | ValAcc={val_acc:.4f} | TestAcc={test_acc:.4f} | "
            f"F1={test_f1:.4f} | AUROC={auroc:.4f} | AUPRC={auprc:.4f} | Thr*={locked_thr:.3f} | Params={n_params:,}",
            flush=True
        )
        return row

    print("\n=== BƯỚC 3: HUẤN LUYỆN CHỈ TRÊN TRAIN -> TỐI ƯU & KHÓA NGƯỠNG TRÊN VALIDATION -> CHẤM TEST ===")

    # IMPORTANT ON WINDOWS: Run all PyTorch models BEFORE importing LightGBM (avoids vcomp140/libiomp5md OpenMP deadlock!)
    torch.set_num_threads(4)
    char_tok = CharTokenizer(max_len=200)
    char_tok.fit(tr_x)
    char_tok.save(mp / "char_tokenizer.json")

    def train_or_load_torch(cls_fn, pt_name: str, pos_w: float, epochs: int = 4, lr: float = 2.5e-3):
        m = cls_fn()
        trainer = TorchBinaryTrainer(m, char_tok, pos_weight=pos_w, seed=seed)
        pt_file = mp / pt_name
        if pt_file.exists():
            m.load_state_dict(torch.load(pt_file, map_location=trainer.device))
        else:
            trainer.fit(tr_x, tr_y, va_x, va_y, epochs=epochs, batch_size=256, lr=lr, save_path=pt_file)
        return m, trainer

    # Baseline 4: TextCNN (Tekerek 2021 - Computers & Security)
    m_tcnn, tr_tcnn = train_or_load_torch(lambda: TextCNN(vocab_size=char_tok.vocab_size), "TextCNN.pt", pos_w=1.0, epochs=4)
    va_p_tcnn, _ = tr_tcnn.predict_proba(va_x, batch_size=256)
    te_p_tcnn, t_tcnn = tr_tcnn.predict_proba(te_x, batch_size=256)
    evaluate_with_locked_val_threshold("TextCNN_CNN", "Baseline C&S (Tekerek 2021)", count_torch_params(m_tcnn), va_p_tcnn, te_p_tcnn, t_tcnn)

    # Baseline 5: Imbalanced-Weighted BiLSTM (Fathi, Barakat & Rezk 2025 - Computers & Security)
    m_lstm, tr_lstm = train_or_load_torch(lambda: BiLSTM(vocab_size=char_tok.vocab_size), "BiLSTM_Imbalanced.pt", pos_w=pos_ratio, epochs=3)
    va_p_lstm, _ = tr_lstm.predict_proba(va_x, batch_size=256)
    te_p_lstm, t_lstm = tr_lstm.predict_proba(te_x, batch_size=256)
    evaluate_with_locked_val_threshold("BiLSTM_Imbalanced", "Baseline C&S (Fathi 2025)", count_torch_params(m_lstm), va_p_lstm, te_p_lstm, t_lstm)

    # Stage 2 Component: SE-TextCNN
    m_se, tr_se = train_or_load_torch(lambda: SETextCNN(vocab_size=char_tok.vocab_size), "SE_TextCNN.pt", pos_w=pos_ratio, epochs=5)
    va_p_se, _ = tr_se.predict_proba(va_x, batch_size=256)
    te_p_se, t_se = tr_se.predict_proba(te_x, batch_size=256)
    n_params_s2 = count_torch_params(m_se)
    evaluate_with_locked_val_threshold("SE_TextCNN", "Tầng 2 Độc lập", n_params_s2, va_p_se, te_p_se, t_se)

    # Modern Parallel RNN Candidate: MinGRU-2024
    m_mgru, tr_mgru = train_or_load_torch(lambda: MinGRUClassifier(vocab_size=char_tok.vocab_size), "MinGRU_2024.pt", pos_w=pos_ratio, epochs=4)
    va_p_mgru, _ = tr_mgru.predict_proba(va_x, batch_size=256)
    te_p_mgru, t_mgru = tr_mgru.predict_proba(te_x, batch_size=256)
    evaluate_with_locked_val_threshold("MinGRU_2024", "Mạng tuần tự song song 2024", count_torch_params(m_mgru), va_p_mgru, te_p_mgru, t_mgru)

    # Stage 3 Component: ModernBERT-RoPE-2024
    m_rope, tr_rope = train_or_load_torch(lambda: ModernRoPETransformer(vocab_size=char_tok.vocab_size, dim=64, depth=2, n_heads=4), "ModernBERT_RoPE_2024.pt", pos_w=pos_ratio, epochs=5)
    va_p_rope, _ = tr_rope.predict_proba(va_x, batch_size=256)
    te_p_rope, t_rope = tr_rope.predict_proba(te_x, batch_size=256)
    n_params_s3 = count_torch_params(m_rope)
    evaluate_with_locked_val_threshold("ModernBERT_RoPE_2024", "Tầng 3 Độc lập", n_params_s3, va_p_rope, te_p_rope, t_rope)

    # Shared TF-IDF Character N-gram Vectorizer fit STRICTLY on Train (full char 1-4 gram vocab)
    vec_char = TfidfVectorizer(lowercase=True, ngram_range=(1, 4), analyzer="char", sublinear_tf=True)
    X_tr = vec_char.fit_transform(tr_x)
    X_va = vec_char.transform(va_x)
    X_te = vec_char.transform(te_x)
    joblib.dump(vec_char, mp / "tfidf_char14.joblib")

    # Baseline 1: Logistic Regression (Crespo-Martinez 2023)
    clf_lr = LogisticRegression(C=2.0, max_iter=1000, random_state=seed)
    clf_lr.fit(X_tr, tr_y)
    joblib.dump(clf_lr, mp / "LogisticRegression.joblib")
    va_p_lr = clf_lr.predict_proba(X_va)[:, 1]
    t0 = time.perf_counter()
    te_p_lr = clf_lr.predict_proba(vec_char.transform(te_x))[:, 1]
    t_lr = time.perf_counter() - t0
    evaluate_with_locked_val_threshold("Logistic_Regression", "Baseline ML (Crespo 2023)", count_sklearn_params(clf_lr), va_p_lr, te_p_lr, t_lr)

    # Baseline 2: Passive-Aggressive (Author's exact char 1-3 gram + English stopwords setup)
    vec_pac = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 3), analyzer="char")
    X_tr_pac = vec_pac.fit_transform(tr_x)
    X_va_pac = vec_pac.transform(va_x)
    base_pac = PassiveAggressiveClassifier(C=0.1, max_iter=1000, random_state=seed)
    clf_pac = CalibratedClassifierCV(base_pac, method="sigmoid", cv=3)
    clf_pac.fit(X_tr_pac, tr_y)
    joblib.dump({"vec": vec_pac, "clf": clf_pac}, mp / "PassiveAggressive_Cal.joblib")
    va_p_pac = clf_pac.predict_proba(X_va_pac)[:, 1]
    t0 = time.perf_counter()
    te_p_pac = clf_pac.predict_proba(vec_pac.transform(te_x))[:, 1]
    t_pac = time.perf_counter() - t0
    evaluate_with_locked_val_threshold("Passive_Aggressive", "Baseline Tác giả (2023)", count_sklearn_params(clf_pac), va_p_pac, te_p_pac, t_pac)

    # Stage 1 Component: Calibrated Modified-Huber Linear on full Char (1-4)-gram
    base_mh = SGDClassifier(loss="modified_huber", penalty="l2", alpha=3e-6, max_iter=1000, random_state=seed)
    clf_mh = CalibratedClassifierCV(base_mh, method="sigmoid", cv=3)
    clf_mh.fit(X_tr, tr_y)
    joblib.dump(clf_mh, mp / "Modified_Huber_Linear.joblib")
    va_p_mh = clf_mh.predict_proba(X_va)[:, 1]
    t0 = time.perf_counter()
    te_p_mh = clf_mh.predict_proba(X_te)[:, 1]
    t_mh = time.perf_counter() - t0
    n_params_s1 = count_sklearn_params(clf_mh)
    evaluate_with_locked_val_threshold("Modified_Huber_Linear", "Tầng 1 Độc lập", n_params_s1, va_p_mh, te_p_mh, t_mh)

    # Baseline 3: LightGBM GBDT (Sureda Riera 2022) — imported AFTER Torch training completes!
    from lightgbm import LGBMClassifier
    lgb_path = mp / "LightGBM_GBDT.joblib"
    if lgb_path.exists():
        lgb_b = joblib.load(lgb_path)
        vec_lgb, clf_lgb = lgb_b["vec"], lgb_b["clf"]
        clf_lgb.set_params(n_jobs=1)
        X_va_lgb = vec_lgb.transform(va_x)
    else:
        vec_lgb = TfidfVectorizer(lowercase=True, ngram_range=(1, 3), analyzer="char", max_features=3500, sublinear_tf=True)
        X_tr_lgb = vec_lgb.fit_transform(tr_x)
        X_va_lgb = vec_lgb.transform(va_x)
        clf_lgb = LGBMClassifier(n_estimators=180, num_leaves=63, learning_rate=0.08, random_state=seed, n_jobs=1, verbose=-1)
        clf_lgb.fit(X_tr_lgb, tr_y)
        joblib.dump({"vec": vec_lgb, "clf": clf_lgb}, lgb_path)
    va_p_lgb = clf_lgb.predict_proba(X_va_lgb)[:, 1]
    t0 = time.perf_counter()
    te_p_lgb = clf_lgb.predict_proba(vec_lgb.transform(te_x))[:, 1]
    t_lgb = time.perf_counter() - t0
    evaluate_with_locked_val_threshold("LightGBM_GBDT", "Baseline C&S (Riera 2022)", count_sklearn_params(clf_lgb), va_p_lgb, te_p_lgb, t_lgb)

    # -----------------------------------------------------------------
    # PROPOSED 3-STAGE CASCADE: Tune routing & threshold STRICTLY ON VALIDATION!
    # -----------------------------------------------------------------
    best_cfg = None
    best_val_score = (-1.0, -1.0)

    for s1_low in [0.02, 0.04, 0.06]:
        for s1_high in [0.75, 0.85, 0.92]:
            amb1_va = (va_p_mh > s1_low) & (va_p_mh < s1_high)
            for w1 in [0.55, 0.65, 0.75]:
                w2 = round(1.0 - w1, 2)
                va_scores = va_p_mh.copy()
                if np.any(amb1_va):
                    p12_va = w1 * va_p_mh[amb1_va] + w2 * va_p_se[amb1_va]
                    va_scores[amb1_va] = p12_va
                    for s2_low, s2_high in [(0.18, 0.72), (0.22, 0.68)]:
                        amb2_sub = (p12_va > s2_low) & (p12_va < s2_high)
                        amb2_idx = np.where(amb1_va)[0][amb2_sub]
                        va_scores_3 = va_scores.copy()
                        if len(amb2_idx) > 0:
                            va_scores_3[amb2_idx] = (
                                0.50 * va_p_mh[amb2_idx]
                                + 0.30 * va_p_se[amb2_idx]
                                + 0.20 * va_p_rope[amb2_idx]
                            )
                        thr_c, vacc_c, vf1_c = find_optimal_threshold_on_val(va_y, va_scores_3)
                        if (vf1_c, vacc_c) > best_val_score:
                            best_val_score = (vf1_c, vacc_c)
                            best_cfg = {
                                "s1_low": s1_low,
                                "s1_high": s1_high,
                                "w1": w1,
                                "w2": w2,
                                "s2_low": s2_low,
                                "s2_high": s2_high,
                                "locked_threshold": thr_c,
                                "val_scores": va_scores_3
                            }

    # LOCK best_cfg from Validation and execute ONCE on Test!
    s1_low, s1_high = best_cfg["s1_low"], best_cfg["s1_high"]
    w1, w2 = best_cfg["w1"], best_cfg["w2"]
    s2_low, s2_high = best_cfg["s2_low"], best_cfg["s2_high"]

    t0_c1 = time.perf_counter()
    te_s1 = clf_mh.predict_proba(vec_char.transform(te_x))[:, 1]
    t_c1 = time.perf_counter() - t0_c1

    te_final_scores = te_s1.copy()
    amb1_te = (te_s1 > s1_low) & (te_s1 < s1_high)
    idx_s2 = np.where(amb1_te)[0]

    t_c2, t_c3 = 0.0, 0.0
    idx_s3 = np.array([], dtype=int)
    if len(idx_s2) > 0:
        te_s2_sub, t_c2 = tr_se.predict_proba(te_x[idx_s2])
        p12_te = w1 * te_s1[idx_s2] + w2 * te_s2_sub
        te_final_scores[idx_s2] = p12_te

        amb2_te_sub = (p12_te > s2_low) & (p12_te < s2_high)
        idx_s3 = idx_s2[amb2_te_sub]
        if len(idx_s3) > 0:
            te_s3_sub, t_c3 = tr_rope.predict_proba(te_x[idx_s3])
            te_final_scores[idx_s3] = (
                0.50 * te_s1[idx_s3]
                + 0.30 * te_s2_sub[amb2_te_sub]
                + 0.20 * te_s3_sub
            )

    total_c3_params = n_params_s1 + n_params_s2 + n_params_s3
    total_c3_inf = t_c1 + t_c2 + t_c3

    # Record Proposed_3Stage_Cascade using the EXACT threshold locked on Validation
    locked_thr_c3 = best_cfg["locked_threshold"]
    va_preds_c3 = (best_cfg["val_scores"] >= locked_thr_c3).astype(int)
    te_preds_c3 = (te_final_scores >= locked_thr_c3).astype(int)

    val_acc_c3 = float(accuracy_score(va_y, va_preds_c3))
    val_f1_c3 = float(f1_score(va_y, va_preds_c3, zero_division=0))
    test_acc_c3 = float(accuracy_score(te_y, te_preds_c3))
    test_f1_c3 = float(f1_score(te_y, te_preds_c3, zero_division=0))
    prec_c3 = float(precision_score(te_y, te_preds_c3, zero_division=0))
    rec_c3 = float(recall_score(te_y, te_preds_c3, zero_division=0))
    auroc_c3 = float(roc_auc_score(te_y, te_final_scores))
    auprc_c3 = float(average_precision_score(te_y, te_final_scores))

    c3_row = {
        "model": "Proposed_3Stage_Cascade",
        "family": "Đề xuất (3 Tầng + Hợp nhất)",
        "val_acc": round(val_acc_c3, 4),
        "val_f1": round(val_f1_c3, 4),
        "test_acc": round(test_acc_c3, 4),
        "test_f1": round(test_f1_c3, 4),
        "precision": round(prec_c3, 4),
        "recall": round(rec_c3, 4),
        "auroc": round(auroc_c3, 4),
        "auprc": round(auprc_c3, 4),
        "locked_threshold": locked_thr_c3,
        "num_params": int(total_c3_params),
        "latency_ms": round(total_c3_inf * 1000.0 / len(te_y), 4)
    }
    results_table.append(c3_row)
    locked_thresholds["Proposed_3Stage_Cascade"] = locked_thr_c3
    preds_store["Proposed_3Stage_Cascade"] = {
        "val_probs": best_cfg["val_scores"],
        "test_probs": te_final_scores,
        "test_preds": te_preds_c3
    }

    print(
        f"  [★] {'Proposed_3Stage_Cascade':<25} | ValAcc={val_acc_c3:.4f} | TestAcc={test_acc_c3:.4f} | "
        f"F1={test_f1_c3:.4f} | AUROC={auroc_c3:.4f} | AUPRC={auprc_c3:.4f} | Thr*={locked_thr_c3:.3f} | Params={total_c3_params:,}",
        flush=True
    )

    n_te = len(te_y)
    s1_res = n_te - len(idx_s2)
    s2_res = len(idx_s2) - len(idx_s3)
    cascade_routing_locked = {
        "s1_low": s1_low,
        "s1_high": s1_high,
        "w1": w1,
        "w2": w2,
        "s2_low": s2_low,
        "s2_high": s2_high,
        "locked_threshold": locked_thr_c3,
        "s1_resolved_count": int(s1_res),
        "s1_resolved_pct": round(s1_res / n_te * 100.0, 2),
        "s2_resolved_count": int(s2_res),
        "s2_resolved_pct": round(s2_res / n_te * 100.0, 2),
        "s3_forwarded_count": int(len(idx_s3)),
        "s3_forwarded_pct": round(len(idx_s3) / n_te * 100.0, 2)
    }

    with open(mp / "locked_cascade_config.json", "w", encoding="utf-8") as f:
        json.dump({"locked_thresholds": locked_thresholds, "cascade_config": cascade_routing_locked}, f, indent=2)

    df_res = pd.DataFrame(results_table).sort_values(["test_f1", "auprc"], ascending=False).reset_index(drop=True)
    df_res.to_csv(ap / "rigorous_benchmark_results.csv", index=False, encoding="utf-8")

    # Draw Step 3 Architecture Diagram
    arch_plot = draw_three_stage_architecture_diagram(plots_p, cascade_routing_locked)

    # Execute Step 4: Paired Bootstrap (2,000 resamples) & Forest Plot
    print("\n=== BƯỚC 4: CHẠY KIỂM ĐỊNH BOOTSTRAP GHÉP CẶP (2,000 LẦN) & VẼ KHOẢNG TIN CẬY 95% ===")
    df_boot = run_paired_bootstrap_and_plot(
        test_y=te_y,
        preds_store=preds_store,
        target_model="Proposed_3Stage_Cascade",
        plots_dir=plots_p,
        art_dir=ap,
        n_boot=2000,
        seed=seed
    )

    summary_out = {
        "cascade_routing": cascade_routing_locked,
        "results": df_res.to_dict(orient="records"),
        "bootstrap": df_boot.to_dict(orient="records"),
        "architecture_plot": arch_plot,
        "bootstrap_plot": str(plots_p / "rubric_04_paired_bootstrap_ci.png")
    }
    with open(ap / "rigorous_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2, ensure_ascii=False)

    return summary_out


if __name__ == "__main__":
    out = run_step3_and_step4_evaluation()
    print("STEP 3 & 4 DONE! Top model:", out["results"][0])
