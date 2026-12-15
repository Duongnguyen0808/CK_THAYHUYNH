import pandas as pd
import numpy as np
from pathlib import Path

def generate_comparison_tables(
    paper_path: str = "artifacts/paper_metrics.csv",
    our_path: str = "artifacts/our_metrics.csv",
    output_comparison_path: str = "artifacts/comparison.csv",
    output_student_path: str = "artifacts/student_models_comparison.csv"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    Path(output_comparison_path).parent.mkdir(parents=True, exist_ok=True)
    
    paper_df = pd.read_csv(paper_path)
    our_df = pd.read_csv(our_path)
    
    # 1. BẢNG 1: Đối chiếu Paper vs Ours
    name_map = [
        ('PassiveAggressive', ['passive_aggressive', 'PassiveAggressive'], 'Tái lập chính xác (Branch A)'),
        ('LinearSVC', ['linear_svc', 'LinearSVC'], 'Thực nghiệm mở rộng (Branch B)'),
        ('LogisticRegression', ['logistic_regression', 'LogisticRegression'], 'Thực nghiệm mở rộng (Branch B)'),
        ('MultinomialNB', ['naive_bayes', 'MultinomialNB'], 'Thực nghiệm mở rộng (Branch B)'),
        ('ELECTRA', ['electra', 'ELECTRA'], 'Tái lập chính xác (Branch A)'),
        ('Proposed Cascade', ['Proposed_Cascaded_NLP', 'Proposed Cascade'], 'Tái lập chính xác (Branch A)')
    ]
    
    comp_rows = []
    for paper_name, our_aliases, branch_type in name_map:
        p_sub = paper_df[paper_df['model'] == paper_name]
        o_sub = our_df[our_df['model'].isin(our_aliases)]
        
        if p_sub.empty or o_sub.empty:
            continue
            
        p_row = p_sub.iloc[0]
        o_row = o_sub.iloc[0]
        
        p_acc = float(p_row['accuracy'])
        o_acc = float(o_row['accuracy'])
        d_acc_pct = (o_acc - p_acc) * 100.0  # percentage points
        
        p_prec = float(p_row['precision'])
        o_prec = float(o_row['precision'])
        
        p_rec = float(p_row['recall'])
        o_rec = float(o_row['recall'])
        
        p_f1 = float(p_row['f1'])
        o_f1 = float(o_row['f1'])
        d_f1_pct = (o_f1 - p_f1) * 100.0  # percentage points
        
        p_lat = float(p_row['inference_ms'])
        o_lat = float(o_row['inference_ms_per_sample'])
        
        comp_rows.append({
            "Model": paper_name,
            "Paper Accuracy": round(p_acc, 4),
            "Our Accuracy": round(o_acc, 4),
            "Delta Accuracy": f"{d_acc_pct:+.2f}%",
            "Paper Precision": round(p_prec, 4),
            "Our Precision": round(o_prec, 4),
            "Paper Recall": round(p_rec, 4),
            "Our Recall": round(o_rec, 4),
            "Paper F1": round(p_f1, 4),
            "Our F1": round(o_f1, 4),
            "Delta F1": f"{d_f1_pct:+.2f}%",
            "Paper Latency": f"{p_lat:.4f} ms",
            "Our Latency": f"{o_lat:.4f} ms",
            "Classification": branch_type,
            "Paper Source": f"{p_row['source_table']}, tr.{p_row['source_page']}"
        })
        
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(output_comparison_path, index=False, encoding='utf-8')
    
    # 2. BẢNG 2: So sánh toàn diện các mô hình sinh viên đã chạy thực tế
    student_order = [
        ('naive_bayes', 'Naive Bayes'),
        ('logistic_regression', 'Logistic Regression'),
        ('linear_svc', 'LinearSVC'),
        ('passive_aggressive', 'Passive-Aggressive'),
        ('TextCNN', 'TextCNN'),
        ('BiLSTM', 'BiLSTM'),
        ('CNN-BiLSTM', 'CNN-BiLSTM'),
        ('ELECTRA', 'ELECTRA'),
        ('Proposed_Cascaded_NLP', 'Proposed Cascaded NLP')
    ]
    
    student_rows = []
    for model_id, display_name in student_order:
        sub = our_df[our_df['model'] == model_id]
        if sub.empty:
            continue
        row = sub.iloc[0]
        student_rows.append({
            "Model": display_name,
            "Accuracy": round(float(row['accuracy']), 4),
            "Precision": round(float(row['precision']), 4),
            "Recall": round(float(row['recall']), 4),
            "F1": round(float(row['f1']), 4),
            "FP": int(row['fp']),
            "FN": int(row['fn']),
            "Training Time (s)": round(float(row['training_wall_s']), 2),
            "Inference Latency (ms)": round(float(row['inference_ms_per_sample']), 4),
            "Throughput (req/s)": f"{float(row['throughput_payload_per_s']):,.0f}"
        })
        
    student_df = pd.DataFrame(student_rows)
    student_df.to_csv(output_student_path, index=False, encoding='utf-8')
    
    return comp_df, student_df

def get_three_summary_tables(
    paper_path: str = "artifacts/paper_metrics.csv",
    our_path: str = "artifacts/our_metrics.csv"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Tạo 3 bảng tóm tắt gọn gàng, chỉ hiển thị Accuracy, Precision, Recall, F1:
    - BẢNG 1: TÁI LẬP MÔ HÌNH GỐC CỦA BÀI BÁO (Passive-Aggressive, ELECTRA, Proposed Cascaded NLP)
    - BẢNG 2: CÁC MÔ HÌNH ĐỐI CHỨNG CÓ TRONG BÀI BÁO (Naive Bayes, Logistic Regression, LinearSVC)
    - BẢNG 3: MÔ HÌNH SINH VIÊN TỰ BỔ SUNG (TextCNN, BiLSTM, CNN-BiLSTM - chỉ đưa vào khi đã train thật)
    """
    paper_df = pd.read_csv(paper_path)
    our_df = pd.read_csv(our_path)
    
    # --- BẢNG 1: TÁI LẬP MÔ HÌNH GỐC CỦA BÀI BÁO ---
    t1_specs = [
        ("Passive-Aggressive", "PassiveAggressive", ["passive_aggressive", "PassiveAggressive"]),
        ("ELECTRA", "ELECTRA", ["electra", "ELECTRA"]),
        ("Proposed Cascaded NLP", "Proposed Cascade", ["Proposed_Cascaded_NLP", "Proposed Cascade"])
    ]
    t1_rows = []
    for disp_name, paper_key, our_keys in t1_specs:
        p_sub = paper_df[paper_df['model'] == paper_key]
        o_sub = our_df[our_df['model'].isin(our_keys)]
        if not p_sub.empty and not o_sub.empty:
            p_acc = float(p_sub.iloc[0]['accuracy'])
            o_acc = float(o_sub.iloc[0]['accuracy'])
            p_f1 = float(p_sub.iloc[0]['f1'])
            o_f1 = float(o_sub.iloc[0]['f1'])
            delta_f1 = (o_f1 - p_f1) * 100.0
            t1_rows.append({
                "Model": disp_name,
                "Acc Tác giả": f"{p_acc:.4f}",
                "Acc Của tôi": f"{o_acc:.4f}",
                "F1 Tác giả": f"{p_f1:.4f}",
                "F1 Của tôi": f"{o_f1:.4f}",
                "Độ lệch F1": f"{delta_f1:+.2f}%"
            })
    df_table1 = pd.DataFrame(t1_rows)
    
    # --- BẢNG 2: CÁC MÔ HÌNH ĐỐI CHỨNG CÓ TRONG BÀI BÁO ---
    t2_specs = [
        ("Naive Bayes", ["naive_bayes", "MultinomialNB"]),
        ("Logistic Regression", ["logistic_regression", "LogisticRegression"]),
        ("LinearSVC", ["linear_svc", "LinearSVC"])
    ]
    t2_rows = []
    for disp_name, our_keys in t2_specs:
        o_sub = our_df[our_df['model'].isin(our_keys)]
        if not o_sub.empty:
            row = o_sub.iloc[0]
            t2_rows.append({
                "Model": disp_name,
                "Accuracy": f"{float(row['accuracy']):.4f}",
                "Precision": f"{float(row['precision']):.4f}",
                "Recall": f"{float(row['recall']):.4f}",
                "F1-score": f"{float(row['f1']):.4f}"
            })
    df_table2 = pd.DataFrame(t2_rows)
    
    # --- BẢNG 3: MÔ HÌNH SINH VIÊN TỰ BỔ SUNG (Chỉ hiển thị khi đã huấn luyện thật) ---
    t3_specs = [
        ("TextCNN", ["TextCNN"], "models/textcnn_seed_42.pt"),
        ("BiLSTM", ["BiLSTM"], "models/bilstm_seed_42.pt"),
        ("CNN-BiLSTM", ["CNN-BiLSTM"], "models/cnn_bilstm_seed_42.pt")
    ]
    t3_rows = []
    for disp_name, our_keys, chk_path in t3_specs:
        o_sub = our_df[our_df['model'].isin(our_keys)]
        if not o_sub.empty and Path(chk_path).exists():
            row = o_sub.iloc[0]
            t3_rows.append({
                "Model": disp_name,
                "Accuracy": f"{float(row['accuracy']):.4f}",
                "Precision": f"{float(row['precision']):.4f}",
                "Recall": f"{float(row['recall']):.4f}",
                "F1-score": f"{float(row['f1']):.4f}"
            })
    df_table3 = pd.DataFrame(t3_rows)
    
    return df_table1, df_table2, df_table3

def get_four_presentation_tables(
    paper_path: str = "artifacts/paper_metrics.csv",
    our_path: str = "artifacts/our_metrics.csv"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Tạo 4 bảng trình bày mạch lạc theo đúng yêu cầu:
    1. BẢNG 1: CHỈ SỐ GỐC CỦA TÁC GIẢ TRONG BÀI BÁO (Bảng I, II, III tr.9)
    2. BẢNG 2: KẾT QUẢ TÔI TỰ CHẠY LẠI 6 MÔ HÌNH CỦA TÁC GIẢ TRÊN MÁY TÔI
    3. BẢNG 3: 3 MÔ HÌNH HỌC SÂU MỚI DO TÔI TỰ PHÁT TRIỂN THÊM
    4. BẢNG 4: SO SÁNH ĐỐI CHIẾU TRỰC TIẾP (BÀI BÁO GỐC VS TÔI CHẠY LẠI)
    """
    paper_df = pd.read_csv(paper_path)
    our_df = pd.read_csv(our_path)
    
    paper_specs = [
        ("Passive-Aggressive", "PassiveAggressive", ["passive_aggressive", "PassiveAggressive"]),
        ("ELECTRA", "ELECTRA", ["electra", "ELECTRA"]),
        ("Proposed Cascaded NLP (2 Tầng)", "Proposed Cascade", ["Proposed_Cascaded_NLP", "Proposed Cascade"]),
        ("LinearSVC", "LinearSVC", ["linear_svc", "LinearSVC"]),
        ("Logistic Regression", "LogisticRegression", ["logistic_regression", "LogisticRegression"]),
        ("Naive Bayes", "MultinomialNB", ["naive_bayes", "MultinomialNB"])
    ]
    
    # --- BẢNG 1: CHỈ SỐ GỐC CỦA TÁC GIẢ ---
    t1_rows = []
    for disp_name, paper_key, _ in paper_specs:
        p_sub = paper_df[paper_df['model'] == paper_key]
        if not p_sub.empty:
            p_row = p_sub.iloc[0]
            t1_rows.append({
                "Mô hình": disp_name,
                "Accuracy": f"{float(p_row['accuracy']):.4f}",
                "Precision": f"{float(p_row['precision']):.4f}",
                "Recall": f"{float(p_row['recall']):.4f}",
                "F1-score": f"{float(p_row['f1']):.4f}",
                "Nguồn bài báo": f"{p_row['source_table']}, tr.{p_row['source_page']}"
            })
    df_table1 = pd.DataFrame(t1_rows)
    
    # --- BẢNG 2: TÔI TỰ CHẠY LẠI 6 MÔ HÌNH TÁC GIẢ TRÊN MÁY TÔI ---
    t2_rows = []
    for disp_name, _, our_keys in paper_specs:
        o_sub = our_df[our_df['model'].isin(our_keys)]
        if not o_sub.empty:
            o_row = o_sub.iloc[0]
            t2_rows.append({
                "Mô hình": disp_name,
                "Accuracy": f"{float(o_row['accuracy']):.4f}",
                "Precision": f"{float(o_row['precision']):.4f}",
                "Recall": f"{float(o_row['recall']):.4f}",
                "F1-score": f"{float(o_row['f1']):.4f}"
            })
    df_table2 = pd.DataFrame(t2_rows)
    
    # --- BẢNG 3: 3 MÔ HÌNH HỌC SÂU MỚI DO TÔI TỰ PHÁT TRIỂN ---
    deep_specs = [
        ("TextCNN", ["TextCNN"], "models/textcnn_seed_42.pt"),
        ("BiLSTM", ["BiLSTM"], "models/bilstm_seed_42.pt"),
        ("CNN-BiLSTM", ["CNN-BiLSTM"], "models/cnn_bilstm_seed_42.pt")
    ]
    t3_rows = []
    for disp_name, our_keys, chk_path in deep_specs:
        o_sub = our_df[our_df['model'].isin(our_keys)]
        if not o_sub.empty and Path(chk_path).exists():
            o_row = o_sub.iloc[0]
            t3_rows.append({
                "Mô hình": disp_name,
                "Accuracy": f"{float(o_row['accuracy']):.4f}",
                "Precision": f"{float(o_row['precision']):.4f}",
                "Recall": f"{float(o_row['recall']):.4f}",
                "F1-score": f"{float(o_row['f1']):.4f}"
            })
    df_table3 = pd.DataFrame(t3_rows)
    
    # --- BẢNG 4: SO SÁNH ĐỐI CHIẾU TRỰC TIẾP (BÀI BÁO GỐC VS TÔI CHẠY LẠI) ---
    t4_rows = []
    for disp_name, paper_key, our_keys in paper_specs:
        p_sub = paper_df[paper_df['model'] == paper_key]
        o_sub = our_df[our_df['model'].isin(our_keys)]
        if not p_sub.empty and not o_sub.empty:
            p_acc = float(p_sub.iloc[0]['accuracy'])
            o_acc = float(o_sub.iloc[0]['accuracy'])
            p_f1 = float(p_sub.iloc[0]['f1'])
            o_f1 = float(o_sub.iloc[0]['f1'])
            delta_f1 = (o_f1 - p_f1) * 100.0
            t4_rows.append({
                "Mô hình": disp_name,
                "Acc Gốc": f"{p_acc:.4f}",
                "Acc Tôi": f"{o_acc:.4f}",
                "F1 Gốc": f"{p_f1:.4f}",
                "F1 Tôi": f"{o_f1:.4f}",
                "Lệch F1": f"{delta_f1:+.2f}%"
            })
    df_table4 = pd.DataFrame(t4_rows)
    
    return df_table1, df_table2, df_table3, df_table4

def get_reproduction_and_extension_tables(
    paper_path: str = "artifacts/paper_metrics.csv",
    our_path: str = "artifacts/our_metrics.csv"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Tạo 2 bảng so sánh theo đúng quy trình thực nghiệm:
    1. BẢNG 1: SO SÁNH CÁC MÔ HÌNH BÀI BÁO (So sánh 2 bên: Tác giả vs Của tôi)
    2. BẢNG 2: SO SÁNH 3 MÔ HÌNH HỌC SÂU MỚI (So sánh 3 mô hình học sâu của sinh viên với nhau)
    """
    paper_df = pd.read_csv(paper_path)
    our_df = pd.read_csv(our_path)
    
    # 1. BẢNG 1: TÁI LẬP 6 MÔ HÌNH BÀI BÁO (ĐỐI CHIẾU BÀI BÁO GỐC VS TÔI CHẠY LẠI TRÊN MÁY)
    t1_specs = [
        ("Passive-Aggressive", "PassiveAggressive", ["passive_aggressive", "PassiveAggressive"]),
        ("ELECTRA", "ELECTRA", ["electra", "ELECTRA"]),
        ("Proposed Cascaded NLP (2 Tầng)", "Proposed Cascade", ["Proposed_Cascaded_NLP", "Proposed Cascade"]),
        ("LinearSVC", "LinearSVC", ["linear_svc", "LinearSVC"]),
        ("Logistic Regression", "LogisticRegression", ["logistic_regression", "LogisticRegression"]),
        ("Naive Bayes", "MultinomialNB", ["naive_bayes", "MultinomialNB"])
    ]
    t1_rows = []
    for disp_name, paper_key, our_keys in t1_specs:
        p_sub = paper_df[paper_df['model'] == paper_key]
        o_sub = our_df[our_df['model'].isin(our_keys)]
        if not p_sub.empty and not o_sub.empty:
            p_acc = float(p_sub.iloc[0]['accuracy'])
            o_acc = float(o_sub.iloc[0]['accuracy'])
            p_f1 = float(p_sub.iloc[0]['f1'])
            o_f1 = float(o_sub.iloc[0]['f1'])
            delta_f1 = (o_f1 - p_f1) * 100.0
            t1_rows.append({
                "Mô hình": disp_name,
                "Acc Bài báo": f"{p_acc:.4f}",
                "Acc Tôi chạy lại": f"{o_acc:.4f}",
                "F1 Bài báo": f"{p_f1:.4f}",
                "F1 Tôi chạy lại": f"{o_f1:.4f}",
                "Chênh lệch F1": f"{delta_f1:+.2f}%"
            })
    df_table1 = pd.DataFrame(t1_rows)
    
    # 2. BẢNG 2: SO SÁNH 3 MÔ HÌNH HỌC SÂU MỚI DO TÔI TỰ BỔ SUNG
    t2_specs = [
        ("TextCNN", ["TextCNN"], "models/textcnn_seed_42.pt"),
        ("BiLSTM", ["BiLSTM"], "models/bilstm_seed_42.pt"),
        ("CNN-BiLSTM", ["CNN-BiLSTM"], "models/cnn_bilstm_seed_42.pt")
    ]
    t2_rows = []
    for disp_name, our_keys, chk_path in t2_specs:
        o_sub = our_df[our_df['model'].isin(our_keys)]
        if not o_sub.empty and Path(chk_path).exists():
            row = o_sub.iloc[0]
            t2_rows.append({
                "Mô hình": disp_name,
                "Accuracy": f"{float(row['accuracy']):.4f}",
                "Precision": f"{float(row['precision']):.4f}",
                "Recall": f"{float(row['recall']):.4f}",
                "F1-score": f"{float(row['f1']):.4f}"
            })
    df_table2 = pd.DataFrame(t2_rows)
    
    return df_table1, df_table2


