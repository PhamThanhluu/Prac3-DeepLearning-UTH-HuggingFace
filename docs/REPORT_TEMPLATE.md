# Báo cáo Cá nhân — `<Tên Phần / Mô Hình>` (`Issue #<Số>`)

- **Dự án:** `Prac3-DeepLearning-UTH-HuggingFace`
- **Sinh viên thực hiện:** `<Họ và tên>` (`@<github-username>`)
- **Nhánh Git:** `feat/<ten-phan-viec>`
- **Notebook:** `notebooks/<ten-file>.ipynb`
- **Môi trường chạy thật:** `<VD: Google Colab Tesla T4 / Python 3.x / PyTorch 2.x / Transformers 4.x>`

---

## 1. Mục tiêu & phạm vi phần việc

- Mô tả ngắn nhiệm vụ được giao và các tiêu chuẩn đã tuân thủ (`SEED=42`, `MAX_LENGTH=128`, `rotten_tomatoes`, `compute_metrics`).

## 2. Kiến trúc mô hình / Phương pháp

- *(Với #2, #3, #4)*: Tóm tắt kiến trúc (số lớp, hidden size, heads, tokenizer, special tokens, tổng tham số, cách freeze ở FE).
- *(Với #1, #5, #6)*: Tóm tắt quy trình xử lý, tag TensorBoard hoặc cách tổng hợp đánh giá.

## 3. Cấu hình thực nghiệm

| Run Name | Mode | LR | Batch Size | Epochs | Weight Decay | Max Length | Seed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `<vd: ft_lr2e-5_bs16>` | `ft` | `2e-5` | `16` | `3` | `0.01` | `128` | `42` |

## 4. Kết quả thực nghiệm *(chỉ ghi số liệu chạy thật)*

| Run Name | Params Trainable / Total | Train Time (s) | Best Epoch | Val Acc | Val F1 | Test Acc | Test P | Test R | Test F1 | Test Loss | Infer (ms/sample) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `<run>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |

- Đính kèm hình ảnh biểu đồ / Confusion Matrix từ thư mục `report/<phần>/`.

## 5. Phân tích & Nhận xét

- So sánh FE vs FT / ảnh hưởng hyperparameter / phân tích hội tụ & overfitting.
- Phân tích ít nhất 5 câu test dự đoán sai tiêu biểu (nếu thuộc #2, #3, #4, #6).

## 6. Danh sách sản phẩm bàn giao

- [ ] Notebook: `notebooks/<ten-file>.ipynb`
- [ ] JSON kết quả: `report/<model_key>/..._results.json`
- [ ] Ảnh biểu đồ / CM: `report/<model_key>/...`
- [ ] Log TensorBoard: `runs/<model_key>/...`
- [ ] File khai báo AI: `report/<phần>/AI_USAGE_<phần>.md`
