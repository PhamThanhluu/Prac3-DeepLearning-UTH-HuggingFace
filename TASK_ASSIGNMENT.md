# Phân công công việc chi tiết — Practice 3 (Exercise 2)

> **Tài liệu:** Chi tiết đầu vào, nhiệm vụ theo 7 bước đề, đầu ra bắt buộc, Definition of Done và phụ thuộc giữa 6 thành viên.  
> **Deadline nội bộ:** `[Nhóm điền]`  
> **Ngày báo cáo / nộp bài:** `[Nhóm điền]`

---

## Sơ đồ phụ thuộc (Dependency Flow)

```text
[1. Hoài Nam - Base Pipeline (#1)]  ──merge vào main──┐
                                                      ├──► [2. Tiến Lợi - DistilBERT (#2)]  ──┐
                                                      ├──► [3. Minh Huy - BERT-base (#3)]   ──┼──► [5. Thành Danh - TensorBoard (#5)]
                                                      └──► [4. Dương Bảo - RoBERTa-base (#4)]─┴──► [6. Thành Lưu - Đánh giá & Kết luận (#6)]
```

- **Hoài Nam (`#1`)** chốt & merge `00_base_pipeline.ipynb` trước (mốc để cả nhóm kéo `main` mới nhất).
- **Tiến Lợi (`#2`), Minh Huy (`#3`), Dương Bảo (`#4`)** có thể làm **song song** sau khi `#1` merge (hoặc ngay khi thống nhất theo `docs/PIPELINE_STANDARD.md`).
- **Thành Danh (`#5`)** và **Thành Lưu (`#6`)** cần đầy đủ `runs/` và JSON kết quả của 3 thành viên `#2, #3, #4` trước khi hoàn thiện bản tổng hợp cuối. Trong lúc chờ, có thể dựng sẵn code đọc tự động.

---

## 1. Hoài Nam *(Leader)* — Base Pipeline (`Issue #1`)

- **GitHub:** `@hoainam19042006`
- **Nhánh gợi ý:** `feat/base-pipeline`
- **Notebook:** `notebooks/00_base_pipeline.ipynb`
- **Đầu vào:** Đề bài Chapter 4 trang 25 (Exercise 2), `docs/PIPELINE_STANDARD.md`.
- **Việc phải làm (theo 7 bước đề):**
  1. Thiết lập môi trường (`transformers`, `datasets`, `evaluate`, `accelerate`), kiểm tra phiên bản, GPU T4, cố định `SEED = 42`.
  2. Tải dataset `cornell-movie-review-data/rotten_tomatoes`, thực hiện EDA: số mẫu train/val/test, phân bố nhãn (kiểm tra cân bằng), độ dài câu theo ký tự và theo token (histogram, min/median/p95/max), xem 5 mẫu ví dụ.
  3. Kiểm tra tokenizer chuẩn (`AutoTokenizer`), giải thích `input_ids`, `attention_mask`, special tokens (`[CLS]`, `[SEP]`, `[PAD]`), `truncation=True`, `max_length=128`.
  4. Minh họa hàm `preprocess_function` và `DataCollatorWithPadding` (kiểm tra batch động, shape tensor).
  5. Xây dựng và test hàm `compute_metrics` (`accuracy`, `precision`, `recall`, `f1` – binary bằng thư viện `evaluate`) + hàm chuẩn `get_training_args(...)`.
  6. Viết khung/demo cách cấu hình `Trainer` và định dạng lưu JSON kết quả + log TensorBoard chuẩn theo `docs/PIPELINE_STANDARD.md`.
  7. Review và merge PR của 5 thành viên còn lại vào `main`, kiểm tra tính nhất quán số liệu và cấu trúc repo cuối.
- **Đầu ra bắt buộc:**
  - `notebooks/00_base_pipeline.ipynb` (đã chạy trên Colab, có output EDA & hình phân bố độ dài câu).
  - `report/base_pipeline/report-hoainam.md` (theo `docs/REPORT_TEMPLATE.md`).
  - `report/base_pipeline/AI_USAGE_base_pipeline.md` (theo `docs/AI_USAGE_TEMPLATE.md`).
  - *(Nếu có)* ảnh biểu đồ EDA trong `report/base_pipeline/`.
- **Deadline:** `[Nhóm điền]`
- **Definition of Done:**
  - [ ] Cố định `SEED = 42`, in rõ phiên bản `torch`, `transformers`, `datasets`, `evaluate` và tên GPU.
  - [ ] Có thống kê train/val/test, phân bố nhãn, biểu đồ độ dài token và minh họa 1 mẫu sau tokenize.
  - [ ] Test chạy thành công `DataCollatorWithPadding`, `compute_metrics` (với dữ liệu giả) và `get_training_args`.
  - [ ] Không commit checkpoint/cache. Đã tạo PR `feat/base-pipeline → main` ghi `Closes #1`.

---

## 2. Tiến Lợi — DistilBERT & Thí nghiệm Hyperparameter (`Issue #2`)

- **GitHub:** `@TienLoi2006`
- **Nhánh gợi ý:** `feat/distilbert`
- **Notebook:** `notebooks/01_distilbert_experiments.ipynb`
- **Checkpoint:** `distilbert/distilbert-base-uncased` (`model_key = "distilbert"`)
- **Đầu vào:** `00_base_pipeline.ipynb` và `docs/PIPELINE_STANDARD.md`.
- **Việc phải làm:**
  1. Phân tích kiến trúc **DistilBERT**: số lớp encoder, hidden size, attention heads, tổng tham số, cơ chế knowledge distillation, vì sao không dùng `token_type_ids`.
  2. Áp dụng đúng `COMMON SETUP` (`SEED = 42`, `max_length = 128`, `DataCollatorWithPadding`, `compute_metrics`).
  3. Chạy đủ **4 thực nghiệm** trên Colab T4:
     - `ft_lr2e-5_bs16` *(FT baseline — dùng để so sánh chung với BERT & RoBERTa)*
     - `ft_lr5e-5_bs16` *(thí nghiệm learning rate cao hơn)*
     - `ft_lr2e-5_bs32` *(thí nghiệm batch size lớn hơn)*
     - `fe_lr5e-4_bs16` *(Feature Extraction: đóng băng `model.base_model`, chỉ train head)*
  4. Với mỗi run: ghi thời gian train, số tham số trainable/total, history theo từng epoch, đánh giá `val` và `test` (`1,066` câu), tính `inference_ms_per_sample`.
  5. Vẽ Confusion Matrix và lưu ảnh; in & phân tích 5 câu test dự đoán sai ở run baseline.
  6. Lập bảng tổng hợp so sánh 4 run (ảnh hưởng của `lr`, `batch_size`, và FE vs FT).
- **Đầu ra bắt buộc:**
  - `notebooks/01_distilbert_experiments.ipynb` (đã chạy full trên Colab T4).
  - 4 file JSON đúng schema trong `report/distilbert/`:
    - `distilbert_ft_lr2e-5_bs16_results.json`
    - `distilbert_ft_lr5e-5_bs16_results.json`
    - `distilbert_ft_lr2e-5_bs32_results.json`
    - `distilbert_fe_lr5e-4_bs16_results.json`
  - Ảnh Confusion Matrix: `report/distilbert/distilbert_<run_name>_cm.png` (ít nhất cho `ft_lr2e-5_bs16` và `fe_lr5e-4_bs16`).
  - Log TensorBoard: `runs/distilbert/<run_name>/` cho cả 4 run.
  - `report/distilbert/report-tienloi.md` và `report/distilbert/AI_USAGE_distilbert.md`.
- **Deadline:** `[Nhóm điền]`
- **Definition of Done:**
  - [ ] Đủ 4 run, đúng `run_name`, đúng `SEED = 42`, chọn best checkpoint theo `eval_f1` (không dùng test).
  - [ ] Đủ 4 JSON khớp hoàn toàn schema trong `docs/PIPELINE_STANDARD.md`.
  - [ ] Đủ log TensorBoard trong `runs/distilbert/`.
  - [ ] Có phân tích rõ FE vs FT và ảnh hưởng của `lr`/`batch_size`. Không push checkpoint model.
  - [ ] PR `feat/distilbert → main` ghi `Closes #2`.

---

## 3. Minh Huy — BERT-base (`Issue #3`)

- **GitHub:** `@huynm8926-arch`
- **Nhánh gợi ý:** `feat/bert`
- **Notebook:** `notebooks/02_bert_base.ipynb`
- **Checkpoint:** `google-bert/bert-base-uncased` (`model_key = "bert"`)
- **Đầu vào:** `00_base_pipeline.ipynb` và `docs/PIPELINE_STANDARD.md`.
- **Việc phải làm:**
  1. Phân tích kiến trúc **BERT-base**: số lớp, hidden size, heads, tổng tham số, WordPiece tokenizer, `token_type_ids`, cơ chế `[CLS]` + pooler.
  2. Áp dụng đúng `COMMON SETUP` (`SEED = 42`, `max_length = 128`, `DataCollatorWithPadding`, `compute_metrics`).
  3. Chạy đủ **2 thực nghiệm** trên Colab T4:
     - `ft_lr2e-5_bs16` *(FT baseline — dùng để so sánh chung)*
     - `fe_lr5e-4_bs16` *(Feature Extraction: đóng băng `model.base_model`, chỉ train head)*
  4. Ghi nhận thời gian train, tham số trainable/total, history theo epoch, kết quả `val` và `test` (1,066 câu), `inference_ms_per_sample`.
  5. Vẽ Confusion Matrix và lưu ảnh cho cả 2 run; in và phân tích ít nhất 5 câu test dự đoán sai tiêu biểu.
  6. So sánh FE vs FT trên BERT-base.
- **Đầu ra bắt buộc:**
  - `notebooks/02_bert_base.ipynb` (đã chạy full trên Colab T4).
  - 2 file JSON đúng schema: `report/bert/bert_ft_lr2e-5_bs16_results.json`, `report/bert/bert_fe_lr5e-4_bs16_results.json`.
  - Ảnh Confusion Matrix: `report/bert/bert_ft_lr2e-5_bs16_cm.png`, `report/bert/bert_fe_lr5e-4_bs16_cm.png`.
  - Log TensorBoard: `runs/bert/ft_lr2e-5_bs16/` và `runs/bert/fe_lr5e-4_bs16/`.
  - `report/bert/report-minhhuy.md` và `report/bert/AI_USAGE_bert.md`.
- **Deadline:** `[Nhóm điền]`
- **Definition of Done:**
  - [ ] Đủ 2 run, đúng `run_name`, đúng `SEED = 42`, chọn best checkpoint theo `eval_f1`.
  - [ ] Đủ 2 JSON khớp schema, đủ ảnh CM, đủ log `runs/bert/`.
  - [ ] Có phân tích kiến trúc, FE vs FT và lỗi sai tiêu biểu. Không push checkpoint model.
  - [ ] PR `feat/bert → main` ghi `Closes #3`.

---

## 4. Dương Bảo — RoBERTa-base (`Issue #4`)

- **GitHub:** `@duonggiabao296-wq`
- **Nhánh gợi ý:** `feat/roberta`
- **Notebook:** `notebooks/03_roberta_base.ipynb`
- **Checkpoint:** `FacebookAI/roberta-base` (`model_key = "roberta"`)
- **Đầu vào:** `00_base_pipeline.ipynb` và `docs/PIPELINE_STANDARD.md`.
- **Việc phải làm:**
  1. Phân tích kiến trúc **RoBERTa-base**: những cải tiến so với BERT (bỏ NSP, dynamic masking, dữ liệu pretrain lớn hơn, Byte-level BPE tokenizer, `<s>` / `</s>` thay vì `[CLS]` / `[SEP]`).
  2. Áp dụng đúng `COMMON SETUP` (`SEED = 42`, `max_length = 128`, `DataCollatorWithPadding`, `compute_metrics`).
  3. Chạy đủ **2 thực nghiệm** trên Colab T4:
     - `ft_lr2e-5_bs16` *(FT baseline — dùng để so sánh chung)*
     - `fe_lr5e-4_bs16` *(Feature Extraction: đóng băng `model.base_model`, chỉ train head)*
  4. Ghi nhận thời gian train, tham số trainable/total, history theo epoch, kết quả `val` và `test` (1,066 câu), `inference_ms_per_sample`.
  5. Vẽ Confusion Matrix và lưu ảnh cho cả 2 run; in và phân tích ít nhất 5 câu test dự đoán sai tiêu biểu.
  6. So sánh FE vs FT trên RoBERTa-base.
- **Đầu ra bắt buộc:**
  - `notebooks/03_roberta_base.ipynb` (đã chạy full trên Colab T4).
  - 2 file JSON đúng schema: `report/roberta/roberta_ft_lr2e-5_bs16_results.json`, `report/roberta/roberta_fe_lr5e-4_bs16_results.json`.
  - Ảnh Confusion Matrix: `report/roberta/roberta_ft_lr2e-5_bs16_cm.png`, `report/roberta/roberta_fe_lr5e-4_bs16_cm.png`.
  - Log TensorBoard: `runs/roberta/ft_lr2e-5_bs16/` và `runs/roberta/fe_lr5e-4_bs16/`.
  - `report/roberta/report-duongbao.md` và `report/roberta/AI_USAGE_roberta.md`.
- **Deadline:** `[Nhóm điền]`
- **Definition of Done:**
  - [ ] Đủ 2 run, đúng `run_name`, đúng `SEED = 42`, chọn best checkpoint theo `eval_f1`.
  - [ ] Đủ 2 JSON khớp schema, đủ ảnh CM, đủ log `runs/roberta/`.
  - [ ] Có phân tích kiến trúc, FE vs FT và lỗi sai tiêu biểu. Không push checkpoint model.
  - [ ] PR `feat/roberta → main` ghi `Closes #4`.

---

## 5. Thành Danh — TensorBoard & Phân tích hội tụ (`Issue #5`)

- **GitHub:** *(chưa có — bổ sung sau)*
- **Nhánh gợi ý:** `feat/tensorboard`
- **Notebook:** `notebooks/04_tensorboard.ipynb`
- **Đầu vào:** Thư mục `runs/distilbert/`, `runs/bert/`, `runs/roberta/` sau khi `#2, #3, #4` hoàn tất (hoặc merge vào `main`).
- **Việc phải làm:**
  1. Kiểm tra cấu trúc và tính toàn vẹn của toàn bộ event files (`events.out.tfevents.*`) trong `runs/`.
  2. Khởi chạy TensorBoard tương tác (`%load_ext tensorboard`, `%tensorboard --logdir runs`) và chụp ảnh minh họa nếu cần.
  3. Dùng `tensorboard.backend.event_processing.event_accumulator.EventAccumulator` trích xuất các scalar tags:
     - `train/loss`
     - `eval/loss`
     - `eval/accuracy`
     - `eval/f1`
     - `train/learning_rate`
     - `train/grad_norm`
  4. Vẽ biểu đồ Matplotlib so sánh trực quan giữa 3 model (và giữa các run DistilBERT: `lr`, `bs`, FE vs FT).
  5. Phân tích tốc độ hội tụ, hiện tượng overfitting (khoảng cách train loss vs eval loss qua từng epoch), độ ổn định gradient và hiệu quả của `load_best_model_at_end=True`.
- **Đầu ra bắt buộc:**
  - `notebooks/04_tensorboard.ipynb` (đã chạy trên đủ log của 3 model).
  - Các biểu đồ tĩnh xuất vào `report/tensorboard/` (PNG).
  - `report/tensorboard/report-thanhdanh.md` và `report/tensorboard/AI_USAGE_tensorboard.md`.
- **Deadline:** `[Nhóm điền]`
- **Definition of Done:**
  - [ ] Đọc tự động từ `runs/`, xử lý cảnh báo rõ ràng nếu thiếu run.
  - [ ] Có đủ biểu đồ Train/Val Loss, Val Acc/F1, Learning Rate, `grad_norm`.
  - [ ] Có nhận xét chuyên sâu về hội tụ & overfitting dựa trên số liệu thật (không suy đoán).
  - [ ] PR `feat/tensorboard → main` ghi `Closes #5`.

---

## 6. Thành Lưu — Đánh giá tổng hợp & Kết luận (`Issue #6`)

- **GitHub:** `@PhamThanhluu`
- **Nhánh gợi ý:** `feat/evaluation-conclusion`
- **Notebook:** `notebooks/05_evaluation_conclusion.ipynb`
- **Đầu vào:** Các file JSON `report/<model_key>/<model_key>_*_results.json` (bắt buộc có `ft_lr2e-5_bs16` của cả 3 model; nạp thêm `fe_lr5e-4_bs16` và các thí nghiệm hyperparameter của DistilBERT nếu có).
- **Việc phải làm:**
  1. Đọc tự động JSON theo hợp đồng dữ liệu, kiểm tra đủ trường và cùng điều kiện (`seed=42`, `max_length=128`, cùng tập Test 1,066 câu).
  2. Lập bảng tổng hợp so sánh 3 model (FT baseline & FE) trên tập Test: `Accuracy`, `Precision`, `Recall`, `F1`, `Test Loss`, `Best Epoch`, `Params (Total/Trainable)`, `Train Time (s)`, `Inference (ms/sample)`.
  3. Vẽ các biểu đồ so sánh:
     - Cột so sánh `Accuracy` / `F1` giữa 3 model (FE vs FT).
     - Trade-off giữa `F1` và số tham số / thời gian huấn luyện / tốc độ inference.
     - Lưới 3 Confusion Matrix (FT baseline) cạnh nhau để so sánh lỗi FP/FN.
  4. Tổng hợp phân tích lỗi sai (Error Analysis): tổng số lỗi giảm từ FE → FT, mô hình nào ít nhầm `NEGATIVE ↔ POSITIVE` hơn, thảo luận nguyên nhân (câu phủ định kép, châm biếm, câu ngắn mơ hồ).
  5. Viết **Kết luận chung**: chọn mô hình khuyến nghị cho (a) độ chính xác cao nhất, (b) cân bằng tốc độ–hiệu năng; nêu hạn chế thực nghiệm và hướng cải tiến.
- **Đầu ra bắt buộc:**
  - `notebooks/05_evaluation_conclusion.ipynb` (đã chạy trên đủ JSON thật của 3 model).
  - Bảng CSV & ảnh biểu đồ lưu trong `report/evaluation/`.
  - `report/evaluation/report-thanhluu.md` và `report/evaluation/AI_USAGE_evaluation.md`.
- **Deadline:** `[Nhóm điền]`
- **Definition of Done:**
  - [ ] Mọi số liệu đều được đọc trực tiếp từ JSON thật (không hardcode, không tự bịa số).
  - [ ] Có đủ bảng tổng hợp CSV, biểu đồ so sánh, trade-off, 3 CM và Error Analysis.
  - [ ] Kết luận rõ ràng, có căn cứ số liệu, nêu rõ hạn chế (VD: chưa k-fold, chưa grid search toàn diện).
  - [ ] PR `feat/evaluation-conclusion → main` ghi `Closes #6`.
