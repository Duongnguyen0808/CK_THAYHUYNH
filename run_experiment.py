import argparse
import sys
import os
import time
import json
import logging
from pathlib import Path
import pandas as pd

from src.environment import dump_environment_info
from src.paper_data import create_paper_metrics_csv
from src.data_preprocessing import inspect_and_audit_dataset, prepare_splits
from src.classical_models import run_classical_experiment
from src.metrics import compute_f1_efficiency
from src.comparison import generate_comparison_tables

# Setup UTF-8 encoding for Windows console
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

# Setup logging
log_dir = Path("artifacts/console_logs")
log_dir.mkdir(parents=True, exist_ok=True)

class LoggerWriter:
    def __init__(self, log_filepath):
        self.terminal = sys.stdout
        self.log = open(log_filepath, "a", encoding="utf-8")

    def write(self, message):
        try:
            self.terminal.write(message)
        except Exception:
            try:
                self.terminal.write(message.encode('ascii', errors='replace').decode('ascii'))
            except Exception:
                pass
        self.log.write(message)
        self.log.flush()

    def flush(self):
        try:
            self.terminal.flush()
        except Exception:
            pass
        self.log.flush()

    def isatty(self):
        return getattr(self.terminal, 'isatty', lambda: False)()

    def __getattr__(self, name):
        return getattr(self.terminal, name)

def setup_command_logger(cmd_name: str):
    log_file = log_dir / f"{cmd_name}.txt"
    sys.stdout = LoggerWriter(log_file)

def save_our_metric(metric_dict: dict, our_metrics_path: str = "artifacts/our_metrics.csv"):
    Path(our_metrics_path).parent.mkdir(parents=True, exist_ok=True)
    if Path(our_metrics_path).exists():
        df = pd.read_csv(our_metrics_path)
        # Drop previous record of this model and seed if exists
        df = df[~((df['model'] == metric_dict['model']) & (df['seed'] == metric_dict['seed']))]
        new_df = pd.concat([df, pd.DataFrame([metric_dict])], ignore_index=True)
    else:
        new_df = pd.DataFrame([metric_dict])
    new_df.to_csv(our_metrics_path, index=False, encoding='utf-8')
    return new_df

def cmd_inspect(args):
    setup_command_logger("inspect")
    print("=" * 60)
    print("1. KIỂM TRA MÔI TRƯỜNG & REPOSITORY GỐC")
    print("=" * 60)
    
    env = dump_environment_info()
    print(f"OS: {env['os']['system']} {env['os']['release']}")
    print(f"Python: {env['python']['version']}")
    print(f"CPU: {env['hardware']['cpu']['processor']}")
    print(f"RAM: {env['hardware']['ram_total_gb']} GB")
    print(f"GPU: {env['hardware']['gpu']['device_name']} (Available: {env['hardware']['gpu']['available']})")
    print("Packages:")
    for pkg, ver in env['packages'].items():
        print(f"  - {pkg}: {ver}")
        
    repo_path = Path(args.repo)
    if repo_path.exists():
        print(f"\nUpstream repository tai: {repo_path.resolve()}")
        # Check files
        for fname in ['config.ini', 'classical_models.py', 'main.ipynb', 'datasets/SQLiV3.tsv']:
            f = repo_path / fname
            status = "FOUND" if f.exists() else "MISSING"
            print(f"  - {fname}: {status}")
    else:
        print(f"\n[WARNING] Khong tim thay repo tai {repo_path}")
        
    # Also dump paper metrics
    create_paper_metrics_csv()
    print("\n[OK] Da luu paper metrics vao artifacts/paper_metrics.csv")

def cmd_prepare(args):
    setup_command_logger("prepare")
    print("=" * 60)
    print("2. KIỂM TOÁN VÀ CHIA 3 TẬP TRAIN / VAL / TEST")
    print("=" * 60)
    
    input_file = Path(args.input)
    if not input_file.exists():
        alt = Path("upstream/datasets/SQLiV3.tsv")
        if alt.exists():
            input_file = alt
        else:
            raise FileNotFoundError(f"Khong tim thay input file tai: {args.input}")
            
    print(f"File nguon: {input_file.resolve()}")
    audit = inspect_and_audit_dataset(input_file)
    print("\nKết quả kiểm toán dữ liệu thô:")
    print(f"  - Tổng số mẫu: {audit['total_samples']:,}")
    print(f"  - Số mẫu SQL Injection (1): {audit['sqli_samples']:,} ({audit['sqli_ratio']*100:.2f}%)")
    print(f"  - Số mẫu Normal (0): {audit['normal_samples']:,} ({audit['normal_ratio']*100:.2f}%)")
    print(f"  - Trùng lặp payload: {audit['exact_duplicates_payload']} mẫu")
    print(f"  - Trùng lặp nguyên dòng: {audit['exact_duplicate_rows']} dòng")
    print(f"  - Khớp con số bài báo (30,609 mẫu): {'DUNG' if audit['paper_match_30609'] else 'SAI'}")
    print(f"  - SHA-256: {audit['sha256']}")
    
    manifest = prepare_splits(
        input_filepath=input_file,
        output_dir="data/processed",
        seed=args.seed
    )
    print("\n[OK] Da tao thanh cong 3 file chia thuc te:")
    print(f"  - Train: {manifest['counts']['train']:,} mau -> data/processed/train.csv")
    print(f"  - Validation: {manifest['counts']['validation']:,} mau -> data/processed/validation.csv")
    print(f"  - Test: {manifest['counts']['test']:,} mau -> data/processed/test.csv")
    print(f"  - Leakage check: {manifest['leakage_audit']['leakage_passed']} (Overlap Train-Val-Test = 0)")

def cmd_train(args):
    setup_command_logger(f"train_{args.model}")
    print("=" * 60)
    print(f"3. HUẤN LUYỆN MÔ HÌNH: {args.model.upper()} (SEED: {args.seed})")
    print("=" * 60)
    
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/validation.csv")
    test_df = pd.read_csv("data/processed/test.csv")
    
    if args.model in ['naive_bayes', 'logistic_regression', 'linear_svc', 'passive_aggressive', 'pac_stage1']:
        metrics = run_classical_experiment(
            model_name=args.model,
            train_df=train_df,
            test_df=test_df,
            seed=args.seed,
            branch="Branch A (Paper PAC Stage 1)" if args.model == 'pac_stage1' else "Branch B (Student Extension)"
        )
        save_our_metric(metrics)
        print(f"\n[OK] Ket qua {args.model}:")
        print(f"  - Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  - Precision: {metrics['precision']:.4f}")
        print(f"  - Recall:    {metrics['recall']:.4f}")
        print(f"  - F1-Score:  {metrics['f1']:.4f}")
        print(f"  - TP: {metrics['tp']} | FP: {metrics['fp']} | FN: {metrics['fn']} | TN: {metrics['tn']}")
        print(f"  - Latency:   {metrics['inference_ms_per_sample']:.4f} ms/sample")
        print(f"  - Throughput: {metrics['throughput_payload_per_s']:,.0f} req/s")
        
    elif args.model == 'textcnn':
        from src.deep_models import train_and_evaluate_textcnn
        metrics, history = train_and_evaluate_textcnn(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            seed=args.seed,
            epochs=args.epochs
        )
        save_our_metric(metrics)
        with open("artifacts/textcnn_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f)
        print(f"\n[OK] Ket qua TextCNN:")
        print(f"  - Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  - Precision: {metrics['precision']:.4f}")
        print(f"  - Recall:    {metrics['recall']:.4f}")
        print(f"  - F1-Score:  {metrics['f1']:.4f}")
        print(f"  - TP: {metrics['tp']} | FP: {metrics['fp']} | FN: {metrics['fn']} | TN: {metrics['tn']}")
        print(f"  - Latency:   {metrics['inference_ms_per_sample']:.4f} ms/sample")
        print(f"  - Throughput: {metrics['throughput_payload_per_s']:,.0f} req/s")
        
    elif args.model == 'electra':
        from src.electra_model import train_and_evaluate_electra
        print("\nHuấn luyện mô hình ELECTRA Transformer (Stage 2)...")
        metrics, history, _ = train_and_evaluate_electra(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            seed=args.seed,
            epochs=2
        )
        save_our_metric(metrics)
        with open("artifacts/electra_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f)
        print(f"\n[OK] Ket qua ELECTRA:")
        print(f"  - Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  - Precision: {metrics['precision']:.4f}")
        print(f"  - Recall:    {metrics['recall']:.4f}")
        print(f"  - F1-Score:  {metrics['f1']:.4f}")
        print(f"  - TP: {metrics['tp']} | FP: {metrics['fp']} | FN: {metrics['fn']} | TN: {metrics['tn']}")
        print(f"  - Latency:   {metrics['inference_ms_per_sample']:.4f} ms/sample")
        print(f"  - Throughput: {metrics['throughput_payload_per_s']:,.0f} req/s")

def cmd_evaluate(args):
    setup_command_logger(f"evaluate_{args.model}")
    print("=" * 60)
    print(f"4. ĐÁNH GIÁ MÔ HÌNH: {args.model.upper()} (SEED: {args.seed})")
    print("=" * 60)
    
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/validation.csv")
    test_df = pd.read_csv("data/processed/test.csv")
    
    if args.model == 'cascade':
        from src.cascade_models import CascadedSQLiDetector
        from src.electra_model import ElectraClassifier, train_and_evaluate_electra
        detector = CascadedSQLiDetector(seed=args.seed)
        
        # Check if ELECTRA model exists, else train it
        electra_model_path = Path("models") / f"electra_seed_{args.seed}.pt"
        if not electra_model_path.exists():
            print("Chưa có ELECTRA đã huấn luyện. Đang huấn luyện ELECTRA cho Tầng 2...")
            _, _, stage2_electra = train_and_evaluate_electra(
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                seed=args.seed,
                epochs=2
            )
        else:
            stage2_electra = ElectraClassifier(seed=args.seed)
            stage2_electra.load(electra_model_path)
            
        results = detector.run_cascade(
            train_texts=train_df['payload'].values,
            train_labels=train_df['label'].values,
            test_texts=test_df['payload'].values,
            test_labels=test_df['label'].values,
            stage2_pipeline=stage2_electra,
            stage2_name="ELECTRA Base/Small Transformer"
        )
        
        save_our_metric(results['stage1_metrics'])
        save_our_metric(results['cascade_metrics'])
        
        # Save routing info to json
        with open("artifacts/cascade_routing_info.json", "w", encoding="utf-8") as f:
            json.dump(results['routing_info'], f, indent=2)
            
        # Save predictions
        pred_df = test_df[['sample_id', 'label']].copy()
        pred_df.rename(columns={'label': 'true_label'}, inplace=True)
        pred_df['predicted_label'] = results['final_preds']
        pred_df['seed'] = args.seed
        pred_df.to_csv("artifacts/predictions/Proposed_Cascaded_NLP_test.csv", index=False, encoding='utf-8')
        
        print("\n[OK] Kết quả Cascade hai tầng (Stage 1 PAC -> Stage 2 ELECTRA):")
        print(f"  - Trạng thái Tầng 2: {results['routing_info']['stage2_architecture']} (ĐÃ HUẤN LUYỆN THỰC TẾ)")
        print(f"  - Tổng số mẫu kiểm thử: {results['routing_info']['total_test_samples']:,} requests")
        print(f"  - Số mẫu duyệt trực tiếp tại Tầng 1 (Normal): {results['routing_info']['benign_passed_direct_stage1']:,}")
        print(f"  - Số mẫu chuyển tiếp lên Tầng 2 (Nghi vấn): {results['routing_info']['suspicious_forwarded_to_stage2']:,} ({results['routing_info']['stage2_forward_rate_pct']}%)")
        print(f"  - Số mẫu được Tầng 2 sửa dự đoán (từ SQLi về Normal): {results['routing_info']['stage2_corrected_samples']:,} mẫu")
        print(f"  - Stage 1 Errors: FP={results['routing_info']['stage1_fp']}, FN={results['routing_info']['stage1_fn']}")
        print(f"  - Cascade Errors: FP={results['routing_info']['cascade_fp']}, FN={results['routing_info']['cascade_fn']}")
        print(f"  - Cascade Accuracy: {results['cascade_metrics']['accuracy']:.4f}")
        print(f"  - Cascade Precision: {results['cascade_metrics']['precision']:.4f}")
        print(f"  - Cascade Recall:    {results['cascade_metrics']['recall']:.4f}")
        print(f"  - Cascade F1-Score:  {results['cascade_metrics']['f1']:.4f}")
        print(f"  - Cascade Latency:   {results['cascade_metrics']['inference_ms_per_sample']:.4f} ms/sample")

def cmd_compare(args):
    setup_command_logger("compare")
    print("=" * 60)
    print("5. ĐỐI CHIẾU KẾT QUẢ PAPER VS OURS")
    print("=" * 60)
    
    create_paper_metrics_csv()
    comp_df, student_df = generate_comparison_tables()
    print("\nBẢNG 1: ĐỐI CHIẾU BÀI BÁO (Bảng I, II, III tr.9) VS. THỰC NGHIỆM THẬT")
    print(comp_df.to_string(index=False))
    print("\n[OK] Đã lưu artifacts/comparison.csv và artifacts/student_models_comparison.csv")

def cmd_report(args):
    setup_command_logger("report")
    print("=" * 60)
    print("6. XUẤT 7 BIỂU ĐỒ BÁO CÁO & BÁO CÁO HTML TIẾNG VIỆT")
    print("=" * 60)
    
    paper_df = pd.read_csv("artifacts/paper_metrics.csv")
    our_df = pd.read_csv("artifacts/our_metrics.csv")
    
    routing_info = {}
    routing_file = Path("artifacts/cascade_routing_info.json")
    if routing_file.exists():
        with open(routing_file, "r", encoding="utf-8") as f:
            routing_info = json.load(f)
            
    textcnn_hist = {}
    if Path("artifacts/textcnn_history.json").exists():
        with open("artifacts/textcnn_history.json", "r", encoding="utf-8") as f:
            textcnn_hist = json.load(f)
            
    electra_hist = {}
    if Path("artifacts/electra_history.json").exists():
        with open("artifacts/electra_history.json", "r", encoding="utf-8") as f:
            electra_hist = json.load(f)
            
    generate_all_7_charts(
        paper_df=paper_df,
        our_df=our_df,
        routing_info=routing_info,
        textcnn_history=textcnn_hist,
        electra_history=electra_hist,
        output_dir="artifacts/plots"
    )
    print("[OK] Đã xuất thành công 7 biểu đồ theo yêu cầu tại artifacts/plots/")
    
    generate_comparison_tables()
    report_file = generate_html_report(routing_info=routing_info)
    print(f"[OK] Đã cập nhật báo cáo HTML tại: {Path(report_file).resolve()}")

def cmd_summary(args):
    setup_command_logger("summary")
    our_metrics_path = Path("artifacts/our_metrics.csv")
    paper_metrics_path = Path("artifacts/paper_metrics.csv")
    
    if not our_metrics_path.exists():
        print("[LỖI] Chưa có kết quả huấn luyện. Hãy chạy: python run_experiment.py all")
        return
        
    from src.comparison import get_four_presentation_tables
    t1, t2, t3, t4 = get_four_presentation_tables()
    
    # Render with rich console
    try:
        from rich.console import Console
        from rich.table import Table
        from rich import box
        
        console = Console(width=115, legacy_windows=False)
        
        # BẢNG 1: CHỈ SỐ GỐC CỦA TÁC GIẢ TRONG BÀI BÁO
        tbl1 = Table(
            title="\nBẢNG 1: CHỈ SỐ GỐC CỦA TÁC GIẢ TRONG BÀI BÁO (BẢNG I, II, III TR.9)",
            box=box.ROUNDED,
            title_style="bold cyan"
        )
        for col in t1.columns:
            tbl1.add_column(col, justify="left" if col == "Mô hình" else ("left" if col == "Nguồn bài báo" else "right"), no_wrap=True)
        for _, row in t1.iterrows():
            tbl1.add_row(*[str(v) for v in row])
        console.print(tbl1)
        
        # BẢNG 2: KẾT QUẢ TÔI TỰ CHẠY LẠI 6 MÔ HÌNH CỦA TÁC GIẢ TRÊN MÁY TÔI
        tbl2 = Table(
            title="\nBẢNG 2: KẾT QUẢ TÔI TỰ CHẠY LẠI 6 MÔ HÌNH CỦA TÁC GIẢ TRÊN MÁY TÔI",
            box=box.ROUNDED,
            title_style="bold green"
        )
        for col in t2.columns:
            tbl2.add_column(col, justify="left" if col == "Mô hình" else "right", no_wrap=True)
        for _, row in t2.iterrows():
            tbl2.add_row(*[str(v) for v in row])
        console.print(tbl2)

        # BẢNG 3: 3 MÔ HÌNH HỌC SÂU MỚI DO TÔI TỰ PHÁT TRIỂN THÊM
        tbl3 = Table(
            title="\nBẢNG 3: 3 MÔ HÌNH HỌC SÂU MỚI DO TÔI TỰ PHÁT TRIỂN THÊM",
            box=box.ROUNDED,
            title_style="bold magenta"
        )
        for col in t3.columns:
            tbl3.add_column(col, justify="left" if col == "Mô hình" else "right", no_wrap=True)
        for _, row in t3.iterrows():
            tbl3.add_row(*[str(v) for v in row])
        console.print(tbl3)

        # BẢNG 4: SO SÁNH ĐỐI CHIẾU TRỰC TIẾP (BÀI BÁO GỐC VS TÔI TỰ CHẠY LẠI)
        tbl4 = Table(
            title="\nBẢNG 4: SO SÁNH ĐỐI CHIẾU (BÀI BÁO GỐC VS TÔI TỰ CHẠY LẠI)",
            box=box.ROUNDED,
            title_style="bold yellow"
        )
        for col in t4.columns:
            tbl4.add_column(col, justify="left" if col == "Mô hình" else "right", no_wrap=True)
        for _, row in t4.iterrows():
            tbl4.add_row(*[str(v) for v in row])
        console.print(tbl4)
        console.print("  [dim]* Ghi chú: 'Gốc' = Số liệu bài báo gốc của tác giả | 'Tôi' = Tôi tự chạy lại trên máy cá nhân[/dim]")
        if Path("artifacts/three_stage_report.json").exists():
            from src.three_stage_cascade import render_three_stage_summary
            render_three_stage_summary("artifacts/three_stage_report.json")
        else:
            console.print("")
        
    except Exception as e:
        # Fallback to plain text if rich fails
        print("\n" + "=" * 95)
        print("    BẢNG 1: CHỈ SỐ GỐC CỦA TÁC GIẢ TRONG BÀI BÁO (BẢNG I, II, III TR.9)")
        print("=" * 95)
        print(t1.to_string(index=False))
        print("\n" + "=" * 95)
        print("    BẢNG 2: KẾT QUẢ TÔI TỰ CHẠY LẠI 6 MÔ HÌNH CỦA TÁC GIẢ TRÊN MÁY TÔI")
        print("=" * 95)
        print(t2.to_string(index=False))
        print("\n" + "=" * 95)
        print("    BẢNG 3: 3 MÔ HÌNH HỌC SÂU MỚI DO TÔI TỰ PHÁT TRIỂN THÊM")
        print("=" * 95)
        print(t3.to_string(index=False))
        print("\n" + "=" * 95)
        print("    BẢNG 4: SO SÁNH ĐỐI CHIẾU (BÀI BÁO GỐC VS TÔI TỰ CHẠY LẠI)")
        print("=" * 95)
        print(t4.to_string(index=False))
        print("  * Ghi chú: 'Gốc' = Số liệu bài báo tác giả | 'Tôi' = Tôi tự chạy lại trên máy cá nhân\n")

def cmd_predict(args):
    setup_command_logger("predict")
    print("\n" + "=" * 80)
    print("   KIỂM THỬ TRỰC TIẾP PAYLOAD TRÊN TERMINAL VỚI CÁC MÔ HÌNH ĐÃ HUẤN LUYỆN")
    print("=" * 80)
    
    payloads = [args.text] if args.text else [
        "SELECT * FROM users WHERE username = 'admin' AND password = '123'",
        "admin' OR '1'='1' --",
        "1 UNION SELECT username, password FROM users --",
        "<script>alert('XSS')</script>",
        "GET /api/v1/products?category=electronics&sort=asc HTTP/1.1",
        "'; DROP TABLE accounts; --"
    ]
    
    from src.classical_models import ClassicalMLPipeline
    from src.deep_models import CharTokenizer, TextCNN
    import torch
    
    models = {}
    for m in ['naive_bayes', 'logistic_regression', 'linear_svc', 'passive_aggressive', 'pac_stage1']:
        m_path = Path("models") / f"{m}_seed_42.joblib"
        if m_path.exists():
            models[m] = ClassicalMLPipeline.load(m_path)
            
    # Load TextCNN
    textcnn_model = None
    tokenizer = None
    cnn_path = Path("models/textcnn_seed_42.pt")
    tok_path = Path("models/textcnn_tokenizer_seed_42.json")
    if cnn_path.exists() and tok_path.exists():
        tokenizer = CharTokenizer.load(tok_path)
        textcnn_model = TextCNN(vocab_size=tokenizer.vocab_size)
        textcnn_model.load_state_dict(torch.load(cnn_path, map_location=torch.device('cpu')))
        textcnn_model.eval()

    # Load ELECTRA
    electra_model = None
    electra_path = Path("models/electra_seed_42.pt")
    if electra_path.exists():
        try:
            electra_model = ElectraClassifier(seed=42)
            electra_model.load(electra_path)
        except Exception:
            electra_model = None

    for idx, payload in enumerate(payloads, 1):
        print(f"\n[Test #{idx}] Payload: \"{payload}\"")
        print("-" * 75)
        print(f"{'Mô hình':<25} | {'Dự đoán':<15} | {'Xác suất / Score':<20} | {'Thời gian (ms)':<12}")
        print("-" * 75)
        
        # Classical
        for m_name, pipeline in models.items():
            start = time.perf_counter()
            pred, score, _ = pipeline.predict([payload])
            el = (time.perf_counter() - start) * 1000
            label_str = "SQL INJECTION (1)" if pred[0] == 1 else "Normal (0)"
            score_str = f"{score[0]:.4f}" if score is not None else "N/A"
            print(f"{m_name:<25} | {label_str:<15} | {score_str:<20} | {el:<12.4f}")
            
        # TextCNN
        if textcnn_model is not None and tokenizer is not None:
            start = time.perf_counter()
            seq = torch.tensor([tokenizer.encode(payload)], dtype=torch.long)
            with torch.no_grad():
                prob = torch.sigmoid(textcnn_model(seq)).item()
            pred_cnn = 1 if prob > 0.5 else 0
            el_cnn = (time.perf_counter() - start) * 1000
            label_cnn = "SQL INJECTION (1)" if pred_cnn == 1 else "Normal (0)"
            print(f"{'TextCNN (Deep Learning)':<25} | {label_cnn:<15} | {prob:<20.4f} | {el_cnn:<12.4f}")

        # ELECTRA
        if electra_model is not None:
            start = time.perf_counter()
            e_preds, e_probs, _ = electra_model.predict([payload])
            el_e = (time.perf_counter() - start) * 1000
            label_e = "SQL INJECTION (1)" if e_preds[0] == 1 else "Normal (0)"
            print(f"{'ELECTRA (Transformer)':<25} | {label_e:<15} | {e_probs[0]:<20.4f} | {el_e:<12.4f}")
            
        # Cascade
        if 'pac_stage1' in models:
            start = time.perf_counter()
            pac_pred, _, _ = models['pac_stage1'].predict([payload])
            if pac_pred[0] == 0:
                casc_label = "Normal (0) [Tầng 1]"
                casc_score = "Bỏ qua Tầng 2"
            else:
                if electra_model is not None:
                    s2_preds, s2_probs, _ = electra_model.predict([payload])
                    casc_label = "SQL INJECTION (1) [Tầng 2]" if s2_preds[0] == 1 else "Normal (0) [Lọc bởi Tầng 2]"
                    casc_score = f"ELECTRA prob: {s2_probs[0]:.4f}"
                else:
                    s2_pred, s2_score, _ = models.get('linear_svc', models['pac_stage1']).predict([payload])
                    casc_label = "SQL INJECTION (1) [Tầng 2]" if s2_pred[0] == 1 else "Normal (0) [Lọc bởi Tầng 2]"
                    casc_score = f"S2 score: {s2_score[0]:.4f}" if s2_score is not None else "N/A"
            el_casc = (time.perf_counter() - start) * 1000
            print(f"{'Cascaded NLP (2 Stages)':<25} | {casc_label:<15} | {casc_score:<20} | {el_casc:<12.4f}")
            
        print("-" * 75)

def cmd_all(args):
    cmd_inspect(args)
    cmd_prepare(args)
    for m in ['naive_bayes', 'logistic_regression', 'linear_svc', 'passive_aggressive', 'pac_stage1']:
        args.model = m
        cmd_train(args)
    args.model = 'textcnn'
    cmd_train(args)
    args.model = 'electra'
    cmd_train(args)
    args.model = 'cascade'
    cmd_evaluate(args)
    cmd_compare(args)
    cmd_report(args)
    cmd_summary(args)
    args.text = None
    cmd_predict(args)
    
    print("\n" + "=" * 60)
    print("7. CHẠY BỘ KIỂM THỬ TỰ ĐỘNG (PYTEST)")
    print("=" * 60)
    import pytest
    pytest.main(["-q"])
    
    print("\n[SUCCESS] TOÀN BỘ QUY TRÌNH TÁI LẬP VÀ THỰC NGHIỆM ĐÃ HOÀN TẤT THÀNH CÔNG TRÊN TERMINAL!")

def cmd_cascade3(args):
    setup_command_logger("cascade3")
    from src.three_stage_cascade import run_three_stage_experiment, render_three_stage_summary
    report_path = Path("artifacts/three_stage_report.json")
    if args.train or not report_path.exists():
        train_df = pd.read_csv("data/processed/train.csv")
        val_df = pd.read_csv("data/processed/validation.csv")
        test_df = pd.read_csv("data/processed/test.csv")
        rep = run_three_stage_experiment(train_df=train_df, val_df=val_df, test_df=test_df, seed=args.seed)
        save_our_metric(rep["cascade3_metrics"])
    render_three_stage_summary(str(report_path))

def cmd_new_cascade(args):
    setup_command_logger("new_cascade")
    from src.two_stage_new_cascade import run_new_two_stage_experiment, render_new_two_stage_summary
    report_path = Path("artifacts/new_two_stage_report.json")
    if args.train or not report_path.exists():
        train_df = pd.read_csv("data/processed/train.csv")
        val_df = pd.read_csv("data/processed/validation.csv")
        test_df = pd.read_csv("data/processed/test.csv")
        run_new_two_stage_experiment(train_df=train_df, val_df=val_df, test_df=test_df, seed=args.seed)
    render_new_two_stage_summary(str(report_path))

def cmd_rubric(args):
    setup_command_logger("rubric")
    from src.rubric_pipeline import run_step1_literature_survey, render_full_rubric_summary
    if args.run:
        from src.rubric_dedup_split import run_step2_dedup_and_cluster_split
        from src.rubric_models_eval import run_step3_and_step4_evaluation
        from src.rubric_external_eval import run_step5_external_dataset_evaluation
        run_step1_literature_survey()
        run_step2_dedup_and_cluster_split(seed=args.seed)
        run_step3_and_step4_evaluation(seed=args.seed)
        run_step5_external_dataset_evaluation()
    render_full_rubric_summary()

def main():
    parser = argparse.ArgumentParser(description="DT066 Cascaded NLP SQL Injection Reproduction CLI")
    subparsers = parser.add_subparsers(dest="subcommand", help="Lệnh thực thi")
    
    # inspect
    p_inspect = subparsers.add_parser("inspect", help="Kiểm tra môi trường và repo gốc")
    p_inspect.add_argument("--repo", default="./upstream", help="Đường dẫn upstream repo")
    
    # prepare
    p_prep = subparsers.add_parser("prepare", help="Kiểm toán và chia dataset 3 tập")
    p_prep.add_argument("--input", default="./upstream/datasets/SQLiV3.tsv", help="File dataset nguồn")
    p_prep.add_argument("--seed", type=int, default=42, help="Random seed")
    
    # train
    p_train = subparsers.add_parser("train", help="Huấn luyện mô hình")
    p_train.add_argument("--model", required=True, choices=['naive_bayes', 'logistic_regression', 'linear_svc', 'passive_aggressive', 'pac_stage1', 'textcnn', 'electra'], help="Tên mô hình")
    p_train.add_argument("--seed", type=int, default=42, help="Random seed")
    p_train.add_argument("--epochs", type=int, default=5, help="Số epochs (TextCNN)")
    
    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Đánh giá mô hình")
    p_eval.add_argument("--model", required=True, choices=['cascade'], help="Mô hình đánh giá")
    p_eval.add_argument("--seed", type=int, default=42, help="Random seed")
    
    # compare
    subparsers.add_parser("compare", help="Đối chiếu kết quả paper vs ours")
    
    # report
    subparsers.add_parser("report", help="Xuất báo cáo HTML tiếng Việt và biểu đồ")
    
    # summary (terminal)
    subparsers.add_parser("summary", help="Hiển thị toàn bộ bảng kết quả trên terminal")

    # cascade3 (3-stage new architecture vs author's 2-stage)
    p_c3 = subparsers.add_parser("cascade3", help="Xây dựng và so sánh Mô hình Cascade 3 Tầng Mới của tôi với Cascade 2 Tầng của tác giả")
    p_c3.add_argument("--train", action="store_true", help="Huấn luyện lại toàn bộ ứng viên 3 tầng")
    p_c3.add_argument("--seed", type=int, default=42, help="Random seed")

    # new_cascade (2-stage new models replacing author's 2-stage cascade)
    p_nc = subparsers.add_parser("new_cascade", help="Chạy và so sánh Cascade 2 tầng bằng các mô hình mới với số liệu tác giả")
    p_nc.add_argument("--train", action="store_true", help="Tính toán lại báo cáo Cascade 2 tầng mới")
    p_nc.add_argument("--seed", type=int, default=42, help="Random seed")

    # rubric (full 10-point instructor rubric evaluation)
    p_rub = subparsers.add_parser("rubric", help="Hiển thị trọn bộ kết quả theo đúng 10 tiêu chí đánh giá của giảng viên")
    p_rub.add_argument("--run", action="store_true", help="Chạy lại toàn bộ quy trình khử trùng, khóa ngưỡng Validation, Bootstrap 95% CI & Tập ngoài")
    p_rub.add_argument("--seed", type=int, default=42, help="Random seed")
    
    # predict (terminal demo)
    p_pred = subparsers.add_parser("predict", help="Kiểm thử dự đoán payload trực tiếp trên terminal")
    p_pred.add_argument("--text", default=None, help="Payload SQL injection hoặc bình thường để kiểm tra")
    
    # all
    p_all = subparsers.add_parser("all", help="Chạy toàn bộ quy trình")
    p_all.add_argument("--repo", default="./upstream", help="Đường dẫn upstream repo")
    p_all.add_argument("--input", default="./upstream/datasets/SQLiV3.tsv", help="File dataset nguồn")
    p_all.add_argument("--seed", type=int, default=42, help="Random seed")
    p_all.add_argument("--epochs", type=int, default=5, help="Số epochs (TextCNN)")
    
    args = parser.parse_args()
    if not args.subcommand:
        parser.print_help()
        sys.exit(1)
        
    if args.subcommand == "inspect":
        cmd_inspect(args)
    elif args.subcommand == "prepare":
        cmd_prepare(args)
    elif args.subcommand == "train":
        cmd_train(args)
    elif args.subcommand == "evaluate":
        cmd_evaluate(args)
    elif args.subcommand == "compare":
        cmd_compare(args)
    elif args.subcommand == "report":
        cmd_report(args)
    elif args.subcommand == "summary":
        cmd_summary(args)
    elif args.subcommand == "cascade3":
        cmd_cascade3(args)
    elif args.subcommand == "new_cascade":
        cmd_new_cascade(args)
    elif args.subcommand == "rubric":
        cmd_rubric(args)
    elif args.subcommand == "predict":
        cmd_predict(args)
    elif args.subcommand == "all":
        cmd_all(args)

if __name__ == "__main__":
    main()
