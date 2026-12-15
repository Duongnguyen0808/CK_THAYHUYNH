import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Segoe UI']
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

def generate_all_7_charts(
    paper_df: pd.DataFrame,
    our_df: pd.DataFrame,
    routing_info: dict,
    textcnn_history: dict | None = None,
    electra_history: dict | None = None,
    output_dir: str = "artifacts/plots"
):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # CHART 1: So sánh F1 giữa bài báo và kết quả chạy lại
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    model_map = [
        ('PassiveAggressive', ['passive_aggressive', 'PassiveAggressive']),
        ('LinearSVC', ['linear_svc', 'LinearSVC']),
        ('LogisticRegression', ['logistic_regression', 'LogisticRegression']),
        ('MultinomialNB', ['naive_bayes', 'MultinomialNB']),
        ('ELECTRA', ['electra', 'ELECTRA']),
        ('Proposed Cascade', ['Proposed_Cascaded_NLP', 'Proposed Cascade'])
    ]
    models, p_f1, o_f1 = [], [], []
    for p_name, aliases in model_map:
        p_row = paper_df[paper_df['model'] == p_name]
        o_row = our_df[our_df['model'].isin(aliases)]
        if not p_row.empty and not o_row.empty:
            models.append(p_name)
            p_f1.append(float(p_row['f1'].values[0]))
            o_f1.append(float(o_row['f1'].values[0]))

    x = np.arange(len(models))
    w = 0.35
    b1 = ax.bar(x - w/2, p_f1, w, label='Bài Báo (Tasdemir et al., 2023)', color='#7f8c8d')
    b2 = ax.bar(x + w/2, o_f1, w, label='Tái Lập Thực Tế (Ours)', color='#2563eb')
    ax.set_title('Chart 1: So Sánh Điểm F1-Score Giữa Bài Báo Và Kết Quả Chạy Lại', fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel('F1-Score', fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9.5, rotation=15)
    ax.set_ylim(0.85, 1.02)
    ax.legend(frameon=True, fontsize=10)
    for bars in [b1, b2]:
        for b in bars:
            h = b.get_height()
            ax.annotate(f'{h:.4f}', xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha='center', va='bottom', fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "chart_01_f1_paper_vs_ours.png")
    plt.close(fig)

    # -------------------------------------------------------------
    # CHART 2: So sánh Accuracy của các mô hình sinh viên
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    s_models = our_df['model'].tolist()
    s_acc = our_df['accuracy'].tolist()
    y_pos = np.arange(len(s_models))
    bars = ax.barh(y_pos, s_acc, color='#0d9488', edgecolor='#0f766e', height=0.55)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(s_models, fontsize=10)
    ax.set_xlim(0.88, 1.005)
    ax.set_xlabel('Độ Chính Xác (Accuracy)', fontsize=11)
    ax.set_title('Chart 2: So Sánh Accuracy Của Toàn Bộ Các Mô Hình Sinh Viên', fontsize=13, fontweight='bold', pad=12)
    for b in bars:
        w_val = b.get_width()
        ax.annotate(f'{w_val:.4f}', xy=(w_val, b.get_y() + b.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", ha='left', va='center', fontsize=9, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out / "chart_02_student_accuracy.png")
    plt.close(fig)

    # -------------------------------------------------------------
    # CHART 3: So sánh Recall và F1 của các mô hình
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)
    x = np.arange(len(s_models))
    w = 0.35
    b_rec = ax.bar(x - w/2, our_df['recall'], w, label='Recall (Độ nhạy bắt SQLi)', color='#ea580c')
    b_f1 = ax.bar(x + w/2, our_df['f1'], w, label='F1-Score (Cân bằng P & R)', color='#9333ea')
    ax.set_title('Chart 3: So Sánh Recall Và F1-Score Của Các Mô Hình', fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel('Điểm số (0 - 1)', fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(s_models, fontsize=9.5, rotation=20, ha='right')
    ax.set_ylim(0.85, 1.02)
    ax.legend(frameon=True, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "chart_03_recall_vs_f1.png")
    plt.close(fig)

    # -------------------------------------------------------------
    # CHART 4: So sánh độ trễ dự đoán
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    sorted_df = our_df.sort_values('inference_ms_per_sample', ascending=True)
    y_p = np.arange(len(sorted_df))
    bars = ax.barh(y_p, sorted_df['inference_ms_per_sample'], color='#10b981', edgecolor='#059669', height=0.55)
    ax.set_yticks(y_p)
    ax.set_yticklabels(sorted_df['model'], fontsize=10)
    ax.set_xlabel('Độ trễ suy luận mỗi mẫu (ms / sample)', fontsize=11)
    ax.set_title('Chart 4: So Sánh Độ Trễ Dự Đoán Của Các Mô Hình (Inference Latency)', fontsize=13, fontweight='bold', pad=12)
    for b in bars:
        w_val = b.get_width()
        ax.annotate(f'{w_val:.4f} ms', xy=(w_val, b.get_y() + b.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", ha='left', va='center', fontsize=9, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out / "chart_04_latency_comparison.png")
    plt.close(fig)

    # -------------------------------------------------------------
    # CHART 5: Confusion Matrix của mô hình tốt nhất
    # -------------------------------------------------------------
    best_row = our_df.loc[our_df['f1'].idxmax()]
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    cm = np.array([
        [int(best_row['tn']), int(best_row['fp'])],
        [int(best_row['fn']), int(best_row['tp'])]
    ])
    im = ax.imshow(cm, cmap=plt.cm.Blues, interpolation='nearest')
    ax.set_title(f"Chart 5: Ma Trận Nhầm Lẫn Của Mô Hình Tốt Nhất ({best_row['model']})\nF1: {best_row['f1']:.4f} | Accuracy: {best_row['accuracy']:.4f}",
                 fontsize=12, fontweight='bold', pad=12)
    classes = ['Normal (0)', 'SQLi (1)']
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes, fontsize=10)
    ax.set_yticklabels(classes, fontsize=10)
    ax.set_ylabel('Nhãn Thực Tế (True Label)', fontsize=11)
    ax.set_xlabel('Nhãn Dự Đoán (Predicted Label)', fontsize=11)
    thresh = cm.max() / 2.
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out / "chart_05_best_model_confusion_matrix.png")
    plt.close(fig)

    # -------------------------------------------------------------
    # CHART 6: Train/Validation Loss và Accuracy của TextCNN và ELECTRA
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    if textcnn_history and len(textcnn_history.get('train_loss', [])) > 0:
        epochs_cnn = range(1, len(textcnn_history['train_loss']) + 1)
        ax1.plot(epochs_cnn, textcnn_history['train_loss'], 'o-', label='TextCNN Train Loss', color='#dc2626')
        ax1.plot(epochs_cnn, textcnn_history['val_loss'], 's--', label='TextCNN Val Loss', color='#2563eb')
        ax2.plot(epochs_cnn, textcnn_history['val_accuracy'], 'o-', label='TextCNN Val Acc', color='#059669')
    if electra_history and len(electra_history.get('train_loss', [])) > 0:
        epochs_elec = range(1, len(electra_history['train_loss']) + 1)
        ax1.plot(epochs_elec, electra_history['train_loss'], '^-', label='ELECTRA Train Loss', color='#7c3aed')
        if 'val_loss' in electra_history and len(electra_history['val_loss']) > 0:
            ax1.plot(epochs_elec, electra_history['val_loss'], 'd--', label='ELECTRA Val Loss', color='#d97706')
        if 'val_accuracy' in electra_history and len(electra_history['val_accuracy']) > 0:
            ax2.plot(epochs_elec, electra_history['val_accuracy'], 's--', label='ELECTRA Val Acc', color='#0284c7')

    ax1.set_title('Hàm Mất Mát (Loss Curves)', fontsize=11, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=10)
    ax1.set_ylabel('Loss', fontsize=10)
    ax1.legend(frameon=True, fontsize=9)

    ax2.set_title('Độ Chính Xác Validation (Validation Accuracy)', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=10)
    ax2.set_ylabel('Accuracy', fontsize=10)
    ax2.legend(frameon=True, fontsize=9)

    fig.suptitle('Chart 6: Đường Cong Huấn Luyện TextCNN Và ELECTRA (Loss & Accuracy)', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out / "chart_06_learning_curves_textcnn_electra.png")
    plt.close(fig)

    # -------------------------------------------------------------
    # CHART 7: Thống kê tỷ lệ mẫu đi qua hai tầng Cascade
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    tot = routing_info.get('total_test_samples', 4592)
    benign = routing_info.get('benign_passed_direct_stage1', 2843)
    susp = routing_info.get('suspicious_forwarded_to_stage2', 1749)
    corrected = routing_info.get('stage2_corrected_samples', 0)

    # Donut
    ax1.pie([benign, susp],
            labels=[f"Duyệt trực tiếp tại Tầng 1\n(Normal: {benign:,})", f"Chuyển tiếp lên Tầng 2\n(Nghi vấn: {susp:,})"],
            autopct='%1.1f%%', colors=['#10b981', '#ef4444'], startangle=140,
            wedgeprops=dict(width=0.45, edgecolor='white', linewidth=2))
    ax1.set_title(f"Tỷ Lệ Định Tuyến Lưu Lượng (Tổng: {tot:,} requests)", fontsize=11, fontweight='bold')

    # Breakdown of Stage 2 outcomes
    confirmed_sqli = susp - corrected
    ax2.bar(['Khẳng định SQLi\n(Confirmed)', 'Sửa dự đoán thành Normal\n(FP Corrected)'],
            [confirmed_sqli, corrected], color=['#dc2626', '#059669'], width=0.45)
    ax2.set_title(f"Kết Quả Phân Loại Tại Tầng 2 ({routing_info.get('stage2_architecture', 'ELECTRA')})", fontsize=11, fontweight='bold')
    ax2.set_ylabel('Số lượng mẫu (samples)', fontsize=10)
    for p in ax2.patches:
        h = p.get_height()
        ax2.annotate(f"{h:,}", xy=(p.get_x() + p.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=10, fontweight='bold')

    fig.suptitle('Chart 7: Thống Kê Chi Tiết Lưu Lượng Đi Qua Hai Tầng Cascade', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out / "chart_07_cascade_routing_stages.png")
    plt.close(fig)
