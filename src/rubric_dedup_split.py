import re
import json
import hashlib
import urllib.parse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def normalize_payload(text: str) -> str:
    raw = str(text)
    try:
        raw = urllib.parse.unquote(raw)
    except Exception:
        pass
    return " ".join(raw.strip().lower().split())


def extract_sql_structural_cluster(text: str) -> str:
    """Map near-duplicate SQL/HTTP payloads sharing the same syntactic skeleton to one cluster_id."""
    s = normalize_payload(text)
    # Normalize inline comments content
    s = re.sub(r"/\*.*?\*/", " /*cmt*/ ", s)
    # Normalize single and double quoted literals
    s = re.sub(r"'[^']*'", "'<STR>'", s)
    s = re.sub(r'"[^"]*"', '"<STR>"', s)
    # Normalize hex values and numbers
    s = re.sub(r"\b0x[0-9a-f]+\b", "<HEX>", s)
    s = re.sub(r"\d+", "<NUM>", s)
    # Collapse spaces
    s = " ".join(s.split())
    if not s:
        s = "<EMPTY>"
    h = hashlib.md5(s.encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"CL_{h}"


def run_step2_dedup_and_cluster_split(
    input_filepath: str = "upstream/datasets/SQLiV3.tsv",
    output_dir: str = "data/rigorous_splits",
    artifacts_dir: str = "artifacts",
    seed: int = 42
) -> dict:
    in_path = Path(input_filepath)
    out_path = Path(output_dir)
    art_path = Path(artifacts_dir)
    plots_path = art_path / "plots"
    out_path.mkdir(parents=True, exist_ok=True)
    plots_path.mkdir(parents=True, exist_ok=True)

    sep = "\t" if in_path.suffix == ".tsv" else ","
    df_raw = pd.read_csv(in_path, sep=sep, engine="python")

    col_map = {}
    for col in df_raw.columns:
        if str(col).lower() in ["payload", "sentence"]:
            col_map[col] = "payload"
        elif str(col).lower() in ["label", "attacker"]:
            col_map[col] = "label"
    df_raw = df_raw.rename(columns=col_map)[["payload", "label"]].dropna().copy()
    df_raw["label"] = df_raw["label"].astype(int)

    raw_total = len(df_raw)
    raw_sqli = int((df_raw["label"] == 1).sum())
    raw_normal = int((df_raw["label"] == 0).sum())

    # 1. Exact & Normalized Deduplication + Conflicting Label Removal
    df_raw["norm_payload"] = df_raw["payload"].apply(normalize_payload)
    df_raw = df_raw[df_raw["norm_payload"].str.len() > 0].copy()

    exact_dups_count = int(df_raw["payload"].duplicated().sum())
    norm_dups_count = int(df_raw["norm_payload"].duplicated().sum())

    # Remove any normalized payload that appears with both label 0 and label 1 (contradictory noise)
    label_nunique = df_raw.groupby("norm_payload")["label"].nunique()
    conflicting_norms = set(label_nunique[label_nunique > 1].index)
    conflicting_removed = int(df_raw["norm_payload"].isin(conflicting_norms).sum())
    df_clean = df_raw[~df_raw["norm_payload"].isin(conflicting_norms)].copy()

    # Drop normalized duplicates (keep first occurrence)
    df_clean = df_clean.drop_duplicates(subset=["norm_payload"], keep="first").reset_index(drop=True)

    clean_total = len(df_clean)
    removed_total = raw_total - clean_total

    # 2. Structural Template Clustering to prevent near-duplicate leakage across splits
    df_clean["cluster_id"] = df_clean["payload"].apply(extract_sql_structural_cluster)
    df_clean["sample_id"] = [
        f"RSID_{i:05d}_{hashlib.md5(p.encode('utf-8', errors='ignore')).hexdigest()[:8]}"
        for i, p in enumerate(df_clean["norm_payload"])
    ]
    n_clusters = int(df_clean["cluster_id"].nunique())

    # 3. Stratified Group Split into 70% Train / 15% Validation / 15% Test (20-fold -> 14 / 3 / 3 folds)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold_assignments = np.zeros(len(df_clean), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df_clean, df_clean["label"], df_clean["cluster_id"])):
        fold_assignments[val_idx] = fold_idx

    # Folds 0..2 -> Test (15%), Folds 3..5 -> Validation (15%), Folds 6..19 -> Train (70%)
    test_mask = np.isin(fold_assignments, [0, 1, 2])
    val_mask = np.isin(fold_assignments, [3, 4, 5])
    train_mask = ~(test_mask | val_mask)

    cols_keep = ["sample_id", "payload", "label", "cluster_id"]
    df_train = df_clean.loc[train_mask, cols_keep].reset_index(drop=True)
    df_val = df_clean.loc[val_mask, cols_keep].reset_index(drop=True)
    df_test = df_clean.loc[test_mask, cols_keep].reset_index(drop=True)

    # 4. Strict Zero-Leakage Verification (IDs, Normalized Payloads, AND Structural Clusters!)
    tr_norm = set(df_clean.loc[train_mask, "norm_payload"])
    va_norm = set(df_clean.loc[val_mask, "norm_payload"])
    te_norm = set(df_clean.loc[test_mask, "norm_payload"])

    tr_cl = set(df_train["cluster_id"])
    va_cl = set(df_val["cluster_id"])
    te_cl = set(df_test["cluster_id"])

    leakage_checks = {
        "id_overlap_train_val": len(set(df_train["sample_id"]) & set(df_val["sample_id"])),
        "id_overlap_train_test": len(set(df_train["sample_id"]) & set(df_test["sample_id"])),
        "id_overlap_val_test": len(set(df_val["sample_id"]) & set(df_test["sample_id"])),
        "norm_payload_overlap_train_val": len(tr_norm & va_norm),
        "norm_payload_overlap_train_test": len(tr_norm & te_norm),
        "norm_payload_overlap_val_test": len(va_norm & te_norm),
        "cluster_overlap_train_val": len(tr_cl & va_cl),
        "cluster_overlap_train_test": len(tr_cl & te_cl),
        "cluster_overlap_val_test": len(va_cl & te_cl),
    }
    assert all(v == 0 for v in leakage_checks.values()), f"Leakage detected: {leakage_checks}"

    df_train.to_csv(out_path / "train.csv", index=False, encoding="utf-8")
    df_val.to_csv(out_path / "validation.csv", index=False, encoding="utf-8")
    df_test.to_csv(out_path / "test.csv", index=False, encoding="utf-8")

    def split_stats(d: pd.DataFrame) -> dict:
        n = len(d)
        pos = int((d["label"] == 1).sum())
        neg = int((d["label"] == 0).sum())
        return {
            "total": n,
            "pct_of_clean": round(n / clean_total * 100.0, 2),
            "sqli_pos": pos,
            "normal_neg": neg,
            "sqli_ratio_pct": round(pos / n * 100.0, 2),
            "unique_clusters": int(d["cluster_id"].nunique())
        }

    audit = {
        "source_dataset": "Kaggle SQLiV3 (upstream/datasets/SQLiV3.tsv)",
        "raw_stats": {
            "total": raw_total,
            "sqli_pos": raw_sqli,
            "normal_neg": raw_normal,
            "sqli_ratio_pct": round(raw_sqli / raw_total * 100.0, 2)
        },
        "deduplication": {
            "exact_duplicates_found": exact_dups_count,
            "normalized_duplicates_found": norm_dups_count,
            "conflicting_label_rows_removed": conflicting_removed,
            "total_removed": removed_total,
            "clean_unique_samples": clean_total,
            "structural_sql_clusters": n_clusters
        },
        "splits": {
            "train": split_stats(df_train),
            "validation": split_stats(df_val),
            "test": split_stats(df_test)
        },
        "zero_leakage_verification": leakage_checks
    }

    with open(art_path / "rigorous_split_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    # Plot 2: Deduplication & Cluster-Stratified Split Balance Chart (1:10:58 & 1:12:44)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=300)

    # Panel A: Raw vs Clean Deduplicated
    stages = ["Tập gốc SQLiV3\n(Trước xử lý)", "Loại bỏ trùng &\nnhãn mâu thuẫn", "Tập sạch duy nhất\n(Đưa vào gom cụm)"]
    counts = [raw_total, removed_total, clean_total]
    colors_a = ["#64748B", "#EF4444", "#0EA5E9"]
    b_a = ax1.bar(stages, counts, color=colors_a, width=0.52, edgecolor="#1E293B")
    ax1.set_title("A. Tiền xử lý khử mẫu trùng lặp & chuẩn hóa", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Số lượng mẫu (Payloads)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, raw_total * 1.16)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    for b in b_a:
        h = b.get_height()
        ax1.annotate(f"{int(h):,} mẫu", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 4),
                     textcoords="offset points", ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    # Panel B: Stratified Group Split across Train / Validation / Test
    split_names = [
        f"Train ({audit['splits']['train']['pct_of_clean']:.1f}%)\n[{audit['splits']['train']['unique_clusters']:,} cụm]",
        f"Validation ({audit['splits']['validation']['pct_of_clean']:.1f}%)\n[{audit['splits']['validation']['unique_clusters']:,} cụm]",
        f"Test ({audit['splits']['test']['pct_of_clean']:.1f}%)\n[{audit['splits']['test']['unique_clusters']:,} cụm]"
    ]
    x2 = np.arange(3)
    w2 = 0.35
    norm_vals = [audit["splits"][k]["normal_neg"] for k in ["train", "validation", "test"]]
    sqli_vals = [audit["splits"][k]["sqli_pos"] for k in ["train", "validation", "test"]]
    sqli_pcts = [audit["splits"][k]["sqli_ratio_pct"] for k in ["train", "validation", "test"]]

    b_norm = ax2.bar(x2 - w2 / 2, norm_vals, w2, label="Normal (Nhãn 0)", color="#22C55E", edgecolor="#14532D")
    b_sqli = ax2.bar(x2 + w2 / 2, sqli_vals, w2, label="SQL Injection (Nhãn 1)", color="#F97316", edgecolor="#7C2D12")

    ax2.set_title("B. Chia 3 tập theo Cụm khung SQL & Phân tầng nhãn (0% Rò rỉ)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(split_names, fontsize=9.5)
    ax2.set_ylim(0, max(norm_vals) * 1.20)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=9.5)

    for b in b_norm:
        h = b.get_height()
        ax2.annotate(f"{int(h):,}", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#14532D")
    for idx_b, b in enumerate(b_sqli):
        h = b.get_height()
        ax2.annotate(f"{int(h):,}\n({sqli_pcts[idx_b]:.1f}%)", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#7C2D12")

    fig.suptitle(
        "KIỂM TOÁN TIỀN XỬ LÝ KHỬ TRÙNG & CHIA TẬP THEO CỤM CHỐNG RÒ RỈ DỮ LIỆU (OVERLAP = 0 TUYỆT ĐỐI)",
        fontsize=12, fontweight="bold", y=0.99
    )
    plt.tight_layout()
    plot_file = plots_path / "rubric_02_dedup_cluster_splits.png"
    fig.savefig(plot_file, dpi=300)
    plt.close(fig)

    audit["plot_path"] = str(plot_file)
    return audit


if __name__ == "__main__":
    res = run_step2_dedup_and_cluster_split()
    print("STEP 2 DONE:", json.dumps({
        "raw": res["raw_stats"]["total"],
        "removed_dups": res["deduplication"]["total_removed"],
        "clean": res["deduplication"]["clean_unique_samples"],
        "clusters": res["deduplication"]["structural_sql_clusters"],
        "splits": res["splits"],
        "leakage": res["zero_leakage_verification"]
    }, ensure_ascii=False))
