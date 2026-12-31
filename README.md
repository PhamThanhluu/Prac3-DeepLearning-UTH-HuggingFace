# Practice 3 – Fine-tuning a Pretrained Model for Binary Text Classification (Hugging Face)

> **Môn học:** Deep Learning – Chapter 4: Fine-tune Models and Training Algorithms (Trang 25, Exercise 2)  
> **Trường:** Đại học Giao thông Vận tải TP.HCM (UTH)  
> **Dataset:** `cornell-movie-review-data/rotten_tomatoes` (2 lớp: `NEGATIVE` / `POSITIVE`)  
> **Kiến trúc so sánh:** DistilBERT, BERT-base, RoBERTa-base  
> **Phạm vi:** **Chỉ làm Exercise 2** (không gộp Exercise 1)  
> **Môi trường huấn luyện chuẩn:** Google Colab (GPU T4)

---

## 1. Đề bài gốc (Chapter 4 – Trang 25, Exercise 2)

> **Exercise2: Finetuning a Pretrained Model for Binary Text Classification**
>
> In this exercise, you will:
> 1. Install the necessary Hugging Face libraries (`transformers`, `datasets`, `evaluate`).
> 2. Load a simple dataset for binary text classification.
> 3. Load a pretrained model and its tokenizer.
> 4. Preprocess the dataset to be suitable for the model.
> 5. Define training arguments.
> 6. Create a `Trainer` object and finetune the model.
> 7. Evaluate the finetuned model.

---

## 2. Mục tiêu bài thực hành

1. Thiết lập môi trường Hugging Face (`transformers`, `datasets`, `evaluate`, `accelerate`) trên Google Colab T4 và cố định `SEED = 42` để kết quả tái lập và công bằng giữa các thành viên.
2. Nạp và khám phá dữ liệu phân loại cảm xúc nhị phân `cornell-movie-review-data/rotten_tomatoes` (`8,530` train / `1,066` validation / `1,066` test).
3. Phân biệt và thực nghiệm **Feature Extraction (FE)** (đóng băng `base_model`, chỉ train classification head) vs. **Fine-tuning (FT)** (huấn luyện toàn bộ mô hình với learning rate nhỏ).
4. Huấn luyện và so sánh **3 kiến trúc Pretrained Transformer** (`distilbert/distilbert-base-uncased`, `google-bert/bert-base-uncased`, `FacebookAI/roberta-base`) cùng bộ thực nghiệm hyperparameter.
5. Theo dõi quá trình huấn luyện bằng **TensorBoard** (`train/loss`, `eval/loss`, `eval/accuracy`, `eval/f1`, `train/learning_rate`, `train/grad_norm`).
6. Đánh giá trên tập **Test (1,066 câu)** bằng `Accuracy`, `Precision`, `Recall`, `F1-score`, `Confusion Matrix`, thời gian train, số tham số, tốc độ inference (`ms/sample`), phân tích lỗi sai tiêu biểu và viết Kết luận.

---

## 3. Cấu trúc thư mục

```text
Prac3-DeepLearning-UTH-HuggingFace/
├── .gitignore
├── README.md
├── TASK_ASSIGNMENT.md                     # Phân công chi tiết, DoD, phụ thuộc & đầu ra từng người
├── requirements.txt
├── docs/
│   ├── PIPELINE_STANDARD.md               # Chuẩn chung (seed, hyperparams, COMMON SETUP, hợp đồng JSON)
│   ├── GIT_WORKFLOW.md                    # Quy trình nhánh, commit, PR, xử lý conflict
│   ├── COLAB_GUIDE.md                     # Hướng dẫn chạy trên Google Colab T4 & lấy file kết quả
│   ├── REPORT_TEMPLATE.md                 # Mẫu báo cáo cá nhân (.md)
│   └── AI_USAGE_TEMPLATE.md               # Mẫu khai báo sử dụng AI
├── notebooks/
│   ├── 00_base_pipeline.ipynb             # Hoài Nam (Leader): Base pipeline & chuẩn chung
│   ├── 01_distilbert_experiments.ipynb    # Tiến Lợi: DistilBERT + thí nghiệm hyperparameter
│   ├── 02_bert_base.ipynb                 # Minh Huy: BERT-base (FE vs FT)
│   ├── 03_roberta_base.ipynb              # Dương Bảo: RoBERTa-base (FE vs FT)
│   ├── 04_tensorboard.ipynb               # Thành Danh: Gom log & phân tích TensorBoard
│   └── 05_evaluation_conclusion.ipynb     # Thành Lưu: So sánh 3 mô hình & Kết luận
├── report/                                # Lưu JSON kết quả, ảnh Confusion Matrix, báo cáo .md
│   └── .gitkeep
└── runs/                                  # Lưu TensorBoard event logs theo runs/<model_key>/<run_name>/
    └── .gitkeep
```

---

## 4. Phân công công việc nhóm (6 thành viên)

| STT | Thành viên | GitHub | Phần phụ trách | Notebook | Nhánh gợi ý | Issue |
| :-: | :--- | :--- | :--- | :--- | :--- | :-: |
| **1** | **Hoài Nam** *(Leader)* | `@hoainam19042006` | Base pipeline: môi trường, EDA dataset, tokenize/collator, `compute_metrics`, hàm `get_training_args`, chuẩn JSON + TensorBoard; review & merge PR | `00_base_pipeline.ipynb` | `feat/base-pipeline` | `#1` |
| **2** | **Tiến Lợi** | `@TienLoi2006` | DistilBERT (`distilbert/distilbert-base-uncased`): phân tích kiến trúc, FE vs FT, thí nghiệm hyperparameter (FT lr2e-5 bs16 = baseline; FT lr5e-5 bs16; FT lr2e-5 bs32; FE lr5e-4) | `01_distilbert_experiments.ipynb` | `feat/distilbert` | `#2` |
| **3** | **Minh Huy** | `@huynm8926-arch` | BERT-base (`google-bert/bert-base-uncased`): phân tích kiến trúc, FE vs FT, đánh giá Test + Confusion Matrix + lỗi sai tiêu biểu | `02_bert_base.ipynb` | `feat/bert` | `#3` |
| **4** | **Dương Bảo** | `@duonggiabao296-wq` | RoBERTa-base (`FacebookAI/roberta-base`): phân tích kiến trúc, FE vs FT, đánh giá Test + Confusion Matrix + lỗi sai tiêu biểu | `03_roberta_base.ipynb` | `feat/roberta` | `#4` |
| **5** | **Thành Danh** | *(chưa có)* | TensorBoard: gom `runs/` 3 model, vẽ Train/Val Loss, Val Acc/F1, LR, `grad_norm`; phân tích hội tụ/overfitting | `04_tensorboard.ipynb` | `feat/tensorboard` | `#5` |
| **6** | **Thành Lưu** | `@PhamThanhluu` | Đánh giá & kết luận: bảng/biểu đồ so sánh 3 model (FT baseline) trên Test 1,066 câu (`Acc/P/R/F1`, thời gian train, số tham số, tốc độ inference); error analysis; kết luận | `05_evaluation_conclusion.ipynb` | `feat/evaluation-conclusion` | `#6` |

---

## 5. Quy trình làm việc nhanh với Git

> **Lưu ý:** Nhánh `main` chỉ chứa khung chuẩn ban đầu. **Mỗi thành viên tự tạo nhánh `feat/...` riêng** từ `main`, không commit/push trực tiếp lên `main`.

```bash
# 1. Clone repo về máy
git clone https://github.com/PhamThanhluu/Prac3-DeepLearning-UTH-HuggingFace.git
cd Prac3-DeepLearning-UTH-HuggingFace

# 2. Cập nhật main mới nhất và tạo nhánh riêng theo bảng phân công
git checkout main
git pull origin main
git checkout -b feat/<ten-phan-viec>   # VD: feat/distilbert

# 3. Thực hiện trên notebook & báo cáo của mình, sau đó commit & push
git add .
git commit -m "feat(<phan>): <mo ta ngan>"
git push -u origin feat/<ten-phan-viec>

# 4. Mở Pull Request trên GitHub: base = main <- compare = feat/<ten-phan-viec>
#    Ghi "Closes #<so-issue>" trong mô tả PR để Leader review và merge.
```

---

## 6. Hướng dẫn bắt đầu nhanh trên Google Colab

1. Mở notebook phần việc của mình trên Google Colab.
2. Chọn **Runtime → Change runtime type → T4 GPU**.
3. Cài thư viện: `!pip install -q transformers datasets evaluate accelerate scikit-learn tensorboard matplotlib pandas`.
4. Tuân thủ đúng **chuẩn chung & hợp đồng dữ liệu JSON/TensorBoard** trong [`docs/PIPELINE_STANDARD.md`](docs/PIPELINE_STANDARD.md).
5. Không commit checkpoint/model (`results/`, `*.safetensors`, `*.bin`, `finetuned_*/`). Chỉ commit notebook, JSON, ảnh biểu đồ, báo cáo `.md`, và log TensorBoard trong `runs/`.

---

## 7. Tài liệu tham khảo nội bộ

- [TASK_ASSIGNMENT.md](TASK_ASSIGNMENT.md) — Phân công chi tiết, checklist Definition of Done & phụ thuộc.
- [docs/PIPELINE_STANDARD.md](docs/PIPELINE_STANDARD.md) — Chuẩn chung `SEED`, hyperparameter, đoạn code `COMMON SETUP` và schema JSON.
- [docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md) — Quy tắc Git, commit message, PR template và xử lý conflict.
- [docs/COLAB_GUIDE.md](docs/COLAB_GUIDE.md) — Hướng dẫn chạy trên Colab T4 và lấy `report/`, `runs/` về máy.
- [docs/REPORT_TEMPLATE.md](docs/REPORT_TEMPLATE.md) — Mẫu báo cáo cá nhân `.md`.
- [docs/AI_USAGE_TEMPLATE.md](docs/AI_USAGE_TEMPLATE.md) — Mẫu khai báo sử dụng AI.
