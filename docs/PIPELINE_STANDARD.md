# Chuẩn Pipeline & Hợp đồng dữ liệu (`PIPELINE_STANDARD.md`)

Tài liệu này đảm bảo cả **6 thành viên** thực hiện trên **cùng một chuẩn công bằng**, giúp kết quả của Tiến Lợi (`#2`), Minh Huy (`#3`), Dương Bảo (`#4`) ghép thẳng được vào TensorBoard của Thành Danh (`#5`) và bảng so sánh của Thành Lưu (`#6`).

---

## 1. Cấu hình cố định chung

| Thành phần | Giá trị chuẩn | Ghi chú |
| :--- | :--- | :--- |
| **Dataset** | `cornell-movie-review-data/rotten_tomatoes` | `8,530` train / `1,066` val / `1,066` test |
| **Nhãn** | `0: "NEGATIVE"`, `1: "POSITIVE"` | Khai báo rõ `id2label` / `label2id` |
| **Random Seed** | `SEED = 42` | Set cho `random`, `numpy`, `torch`, `cuda`, `TrainingArguments` |
| **Max length** | `MAX_LENGTH = 128` | `truncation=True` + dynamic padding bằng `DataCollatorWithPadding` |
| **FT Baseline** | `lr=2e-5`, `train_bs=16`, `eval_bs=32`, `epochs=3`, `weight_decay=0.01` | Dùng để so sánh công bằng 3 model |
| **Feature Extraction (FE)** | Đóng băng `model.base_model` (`requires_grad=False`), chỉ train head; `lr=5e-4`, các tham số còn lại giữ như baseline | Run name: `fe_lr5e-4_bs16` |
| **Evaluation & Save** | `eval_strategy="epoch"`, `save_strategy="epoch"`, `load_best_model_at_end=True`, `metric_for_best_model="f1"`, `save_total_limit=1` | Tuyệt đối không chọn best model theo tập `test` |
| **Mixed Precision** | `fp16=torch.cuda.is_available()` | Tăng tốc trên Colab GPU T4 |
| **Logging** | `report_to="tensorboard"`, `logging_dir="runs/<model_key>/<run_name>"`, `logging_steps=50` | Tránh ghi đè log giữa các run |
| **Metrics** | `evaluate` (`accuracy`, `precision`, `recall`, `f1` – binary) | Confusion Matrix tính bằng `sklearn.metrics.confusion_matrix` |

---

## 2. Quy ước đặt tên `model_key`, `run_name` và đường dẫn

- **`model_key`** (viết thường): `distilbert` | `bert` | `roberta`
- **`checkpoint`** (Hugging Face Hub ID):
  - `distilbert`: `distilbert/distilbert-base-uncased`
  - `bert`: `google-bert/bert-base-uncased`
  - `roberta`: `FacebookAI/roberta-base`
- **`run_name`**:
  - DistilBERT (`#2`): `ft_lr2e-5_bs16`, `ft_lr5e-5_bs16`, `ft_lr2e-5_bs32`, `fe_lr5e-4_bs16`
  - BERT-base (`#3`): `ft_lr2e-5_bs16`, `fe_lr5e-4_bs16`
  - RoBERTa-base (`#4`): `ft_lr2e-5_bs16`, `fe_lr5e-4_bs16`
- **Đường dẫn đầu ra bắt buộc:**
  - JSON kết quả: `report/<model_key>/<model_key>_<run_name>_results.json`
  - Ảnh Confusion Matrix: `report/<model_key>/<model_key>_<run_name>_cm.png`
  - TensorBoard logs: `runs/<model_key>/<run_name>/`

> **Lưu ý cho Thành Lưu (`#6`):** 3 file bắt buộc để so sánh công bằng là:
> - `report/distilbert/distilbert_ft_lr2e-5_bs16_results.json`
> - `report/bert/bert_ft_lr2e-5_bs16_results.json`
> - `report/roberta/roberta_ft_lr2e-5_bs16_results.json`

---

## 3. Hợp đồng dữ liệu JSON (`*_results.json`)

Mỗi run **bắt buộc** xuất đúng các key sau (kiểu dữ liệu JSON chuẩn, không dùng `NaN` hay numpy scalar):

```json
{
  "model_key": "distilbert",
  "checkpoint": "distilbert/distilbert-base-uncased",
  "run_name": "ft_lr2e-5_bs16",
  "mode": "ft",
  "hyperparams": {
    "lr": 2e-5,
    "batch_size": 16,
    "epochs": 3,
    "weight_decay": 0.01,
    "max_length": 128,
    "seed": 42
  },
  "params_total": 66955010,
  "params_trainable": 66955010,
  "train_time_sec": 0.0,
  "best_epoch": 0,
  "history": [
    {
      "epoch": 1.0,
      "train_loss": 0.0,
      "eval_loss": 0.0,
      "eval_accuracy": 0.0,
      "eval_f1": 0.0
    }
  ],
  "val": {
    "accuracy": 0.0,
    "precision": 0.0,
    "recall": 0.0,
    "f1": 0.0
  },
  "test": {
    "accuracy": 0.0,
    "precision": 0.0,
    "recall": 0.0,
    "f1": 0.0,
    "loss": 0.0
  },
  "confusion_matrix": [[0, 0], [0, 0]],
  "inference_ms_per_sample": 0.0,
  "env": {
    "gpu": "Tesla T4",
    "transformers": "4.x.x",
    "torch": "2.x.x"
  }
}
```

- **Quy ước `confusion_matrix`:** `[[tn, fp], [fn, tp]]` với nhãn `0 = NEGATIVE`, `1 = POSITIVE` (`confusion_matrix(y_true, y_pred, labels=[0, 1])`).
- **Thang đo `accuracy`, `precision`, `recall`, `f1`:** số thực trong khoảng **`[0.0, 1.0]`**. (Khi hiển thị bảng báo cáo có thể nhân `100` để ra `%`.)
- **Giá trị `mode`:** `"fe"` hoặc `"ft"`.

---

## 4. Đoạn code mẫu `COMMON SETUP`

Dán đoạn này vào đầu các notebook `01`–`03` để đảm bảo đồng bộ hoàn toàn với `00_base_pipeline.ipynb`:

```python
import os
import random
import numpy as np
import torch
import transformers
import evaluate
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    TrainingArguments,
    set_seed,
)

# 1. Hằng số chuẩn chung
SEED = 42
DATASET_NAME = "cornell-movie-review-data/rotten_tomatoes"
MAX_LENGTH = 128
ID2LABEL = {0: "NEGATIVE", 1: "POSITIVE"}
LABEL2ID = {"NEGATIVE": 0, "POSITIVE": 1}

def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)

seed_everything(SEED)

# 2. Load dataset & metrics
raw_datasets = load_dataset(DATASET_NAME)
acc_metric = evaluate.load("accuracy")
prec_metric = evaluate.load("precision")
rec_metric = evaluate.load("recall")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": acc_metric.compute(predictions=preds, references=labels)["accuracy"],
        "precision": prec_metric.compute(predictions=preds, references=labels, average="binary")["precision"],
        "recall": rec_metric.compute(predictions=preds, references=labels, average="binary")["recall"],
        "f1": f1_metric.compute(predictions=preds, references=labels, average="binary")["f1"],
    }

# 3. Tokenize + DataCollator
def prepare_tokenized_datasets(checkpoint: str, max_length: int = MAX_LENGTH):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    def tokenize_fn(examples):
        return tokenizer(examples["text"], truncation=True, max_length=max_length)
    tokenized = raw_datasets.map(tokenize_fn, batched=True)
    if "text" in tokenized["train"].column_names:
        tokenized = tokenized.remove_columns(["text"])
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    return tokenizer, tokenized, collator

# 4. TrainingArguments chuẩn (tương thích cả transformers 4.46+ và 5.x)
import inspect

def get_training_args(
    model_key: str,
    run_name: str,
    lr: float = 2e-5,
    batch_size: int = 16,
    epochs: int = 3,
    weight_decay: float = 0.01,
    seed: int = SEED,
):
    log_dir = f"runs/{model_key}/{run_name}"
    os.environ["TENSORBOARD_LOGGING_DIR"] = log_dir
    kwargs = dict(
        output_dir=f"results/{model_key}/{run_name}",
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=32,
        num_train_epochs=epochs,
        weight_decay=weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        report_to="tensorboard",
        logging_steps=50,
        seed=seed,
    )
    if "logging_dir" in inspect.signature(TrainingArguments.__init__).parameters:
        kwargs["logging_dir"] = log_dir
    return TrainingArguments(**kwargs)
```

> **Lưu ý về phiên bản `transformers`:** Từ bản `4.46+`, tham số đánh giá là `eval_strategy` (không dùng `evaluation_strategy`), và trong `Trainer(...)` dùng `processing_class=tokenizer` (không dùng `tokenizer=tokenizer`). Từ bản `5.x`, `logging_dir` được cấu hình qua biến môi trường `TENSORBOARD_LOGGING_DIR` (đoạn hàm `get_training_args` ở trên tự động hỗ trợ cả hai).
